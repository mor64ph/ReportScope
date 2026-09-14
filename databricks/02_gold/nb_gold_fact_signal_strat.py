# Databricks notebook source
# MAGIC %md
# MAGIC # Gold — `FACT_SIGNAL_STRAT`
# MAGIC
# MAGIC The same measures as `FACT_SIGNAL`, computed inside each age band x sex
# MAGIC stratum.
# MAGIC
# MAGIC ## Why this table exists
# MAGIC
# MAGIC A pooled ratio can reverse inside every subgroup it is pooled from. If a
# MAGIC drug is prescribed mostly to the elderly and the reaction is mostly reported
# MAGIC in the elderly, the pooled ROR carries that overlap whether or not the drug
# MAGIC has anything to do with the reaction. Without a stratified table there is no
# MAGIC way to tell the two apart, so the pooled figure has to be trusted on faith.
# MAGIC With one, `FACT_SIGNAL` and `FACT_SIGNAL_STRAT` can be compared directly and
# MAGIC the disagreements are the interesting rows.
# MAGIC
# MAGIC Each stratum gets its own `N`, its own marginals and its own `d`. Reusing the
# MAGIC pooled `N` would leave every stratum's cell `d` describing a population the
# MAGIC stratum's cell `a` was never drawn from.
# MAGIC
# MAGIC Emits `global_temp.TEMP_VIEW_FACT_SIGNAL_STRAT`. Measure columns may be NULL
# MAGIC for the reason set out in `nb_gold_fact_signal` and in `README.md`.

# COMMAND ----------

dbutils.widgets.text("silver_catalog", "", "Silver catalog")
dbutils.widgets.text("silver_schema", "", "Silver schema")
dbutils.widgets.text("gold_catalog", "", "Gold catalog")
dbutils.widgets.text("gold_schema", "", "Gold schema")
dbutils.widgets.text("snapshot_date", "", "Snapshot date (yyyy-MM-dd, blank = today)")
dbutils.widgets.text("min_a", "3", "Minimum co-reports within a stratum")
dbutils.widgets.text("drug_characterization", "1", "1=Suspect, 2=Concomitant, 3=Interacting")

# COMMAND ----------

import math

from pyspark.sql import functions as F

SILVER = f"`{dbutils.widgets.get('silver_catalog').strip()}`.`{dbutils.widgets.get('silver_schema').strip()}`"
GOLD = f"`{dbutils.widgets.get('gold_catalog').strip()}`.`{dbutils.widgets.get('gold_schema').strip()}`"
SNAPSHOT = dbutils.widgets.get("snapshot_date").strip()
MIN_A = int(dbutils.widgets.get("min_a").strip())
CHARACTERIZATION = int(dbutils.widgets.get("drug_characterization").strip())

for name in ("silver_catalog", "silver_schema", "gold_catalog", "gold_schema"):
    if not dbutils.widgets.get(name).strip():
        raise ValueError(f"widget {name} is required")

snapshot_col = F.to_date(F.lit(SNAPSHOT)) if SNAPSHOT else F.current_date()
STRATA = ["AGE_BAND", "SEX"]

# COMMAND ----------

report = spark.table(f"{SILVER}.AGT_FAERS_REPORT").select("PRIMARYID", "AGE_BAND", "SEX")

work = (
    spark.table(f"{SILVER}.AGT_FAERS_DRUG_REAC")
    .where(F.col("DRUG_CHARACTERIZATION") == CHARACTERIZATION)
    .select("PRIMARYID", "DRUG_NAME", "REACTION_PT", "MODIFIED_DATETIME")
    .join(report, on="PRIMARYID", how="inner")
)

# COMMAND ----------

# UNKNOWN is carried as its own stratum rather than dropped. Roughly a third of
# FAERS reports have no usable age, and dropping them would silently restrict
# every stratified estimate to the reports complete enough to have an age --
# which is itself a reporting-quality variable, not a random sample.
strata_totals = (
    work.groupBy(*STRATA)
    .agg(F.countDistinct("PRIMARYID").alias("N_TOTAL"))
)

drug_total = work.groupBy(*STRATA, "DRUG_NAME").agg(
    F.countDistinct("PRIMARYID").alias("AB")
)
reaction_total = work.groupBy(*STRATA, "REACTION_PT").agg(
    F.countDistinct("PRIMARYID").alias("AC")
)
pairs = work.groupBy(*STRATA, "DRUG_NAME", "REACTION_PT").agg(
    F.countDistinct("PRIMARYID").alias("A"),
    F.max("MODIFIED_DATETIME").alias("MODIFIED_DATETIME"),
)

cells = (
    pairs
    .join(drug_total, on=STRATA + ["DRUG_NAME"], how="inner")
    .join(reaction_total, on=STRATA + ["REACTION_PT"], how="inner")
    .join(strata_totals, on=STRATA, how="inner")
    .where(F.col("A") >= MIN_A)
    .withColumn("B", (F.col("AB") - F.col("A")).cast("bigint"))
    .withColumn("C", (F.col("AC") - F.col("A")).cast("bigint"))
    .withColumn(
        "D",
        (F.col("N_TOTAL") - F.col("A") - F.col("B") - F.col("C")).cast("bigint"),
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Measures
# MAGIC
# MAGIC Identical to `nb_gold_fact_signal`. The two notebooks must be changed
# MAGIC together: a formula that differs between the pooled and the stratified fact
# MAGIC would make every Simpson's-paradox check meaningless, because a disagreement
# MAGIC would no longer distinguish confounding from an arithmetic difference.

# COMMAND ----------

a = F.col("A").cast("double")
b = F.col("B").cast("double")
c = F.col("C").cast("double")
d = F.col("D").cast("double")
ab = F.col("AB").cast("double")
ac = F.col("AC").cast("double")
n = F.col("N_TOTAL").cast("double")
LN2 = F.lit(math.log(2.0))

ror = (a * d) / (b * c)
se = F.sqrt(F.lit(1.0) / a + F.lit(1.0) / b + F.lit(1.0) / c + F.lit(1.0) / d)
ror_lower = F.exp(F.log(ror) - F.lit(1.96) * se)
ror_upper = F.exp(F.log(ror) + F.lit(1.96) * se)
prr = (a / ab) / (c / (c + d))
chi2 = F.pow(a * d - b * c, F.lit(2.0)) * n / (ab * (c + d) * ac * (b + d))
ic = F.log2((a * n) / (ab * ac))
var_ic = (F.lit(1.0) - a / ab) / (a * LN2) + (F.lit(1.0) - ac / n) / (ac * LN2)
ic025 = ic - F.lit(1.96) * F.sqrt(F.greatest(var_ic, F.lit(0.0)))

degenerate = (b <= 0) | (c <= 0) | (d <= 0)


def measured(expression):
    return F.when(degenerate, F.lit(None).cast("double")).otherwise(F.round(expression, 4))


tier = (
    F.when(F.col("A") < 3, F.lit("NONE"))
    .when(F.col("IC025").isNull(), F.lit("NONE"))
    .when(F.col("IC025") > 2.0, F.lit("STRONG"))
    .when(F.col("IC025") > 1.0, F.lit("MODERATE"))
    .when(F.col("IC025") > 0.0, F.lit("WEAK"))
    .otherwise(F.lit("NONE"))
)

scored = (
    cells
    .withColumn("ROR", measured(ror))
    .withColumn("ROR_LOWER", measured(ror_lower))
    .withColumn("ROR_UPPER", measured(ror_upper))
    .withColumn("PRR", measured(prr))
    .withColumn("CHI2", measured(chi2))
    .withColumn("IC", F.round(ic, 4))
    .withColumn("IC025", F.round(ic025, 4))
    .withColumn("TIER", tier)
    .withColumn("DIAGNOSED", ~degenerate & F.col("A").isNotNull() & (F.col("A") > 0))
    .withColumn("SNAPSHOT_DATE", snapshot_col)
)

# COMMAND ----------

dim_drug = spark.table(f"{GOLD}.DIM_DRUG").select("DRUG_LHID", "DRUG_NAME")
dim_reaction = spark.table(f"{GOLD}.DIM_REACTION").select("REACTION_LHID", "REACTION_PT")

fact = (
    scored
    .join(F.broadcast(dim_drug), on="DRUG_NAME", how="left")
    .join(F.broadcast(dim_reaction), on="REACTION_PT", how="left")
    .select(
        F.coalesce(F.col("DRUG_LHID"), F.lit(-1)).cast("bigint").alias("DRUG_LHID"),
        F.coalesce(F.col("REACTION_LHID"), F.lit(-1)).cast("bigint").alias("REACTION_LHID"),
        F.col("AGE_BAND"), F.col("SEX"),
        F.col("A"), F.col("B"), F.col("C"), F.col("D"), F.col("N_TOTAL"),
        F.col("ROR"), F.col("ROR_LOWER"), F.col("ROR_UPPER"),
        F.col("PRR"), F.col("CHI2"), F.col("IC"), F.col("IC025"),
        F.col("TIER"), F.col("DIAGNOSED"),
        F.col("SNAPSHOT_DATE"), F.col("MODIFIED_DATETIME"),
    )
)

# COMMAND ----------

fact.createOrReplaceGlobalTempView("TEMP_VIEW_FACT_SIGNAL_STRAT")

view = spark.table("global_temp.TEMP_VIEW_FACT_SIGNAL_STRAT")
rows = view.count()
print(f"[fact_signal_strat] {rows:,} stratified pairs (min_a={MIN_A})")
for row in strata_totals.orderBy("AGE_BAND", "SEX").collect():
    print(f"[fact_signal_strat]   {row['AGE_BAND']:>7} / {row['SEX']:<7} "
          f"N={row['N_TOTAL']:,}")

orphans = view.where((F.col("DRUG_LHID") == -1) | (F.col("REACTION_LHID") == -1)).count()
if orphans:
    raise RuntimeError(f"{orphans} stratified fact rows failed to resolve a dimension key")

dbutils.notebook.exit(f"TEMP_VIEW_FACT_SIGNAL_STRAT rows={rows}")
