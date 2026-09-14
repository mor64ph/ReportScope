# Databricks notebook source
# MAGIC %md
# MAGIC # Gold — `FACT_SIGNAL`
# MAGIC
# MAGIC Disproportionality measures at drug x reaction grain. The formulae are the
# MAGIC ones already validated in `src/score.py`; `tests/test_statistics.py` pins
# MAGIC them to hand-computed values, including the statins x rhabdomyolysis anchor
# MAGIC of ROR 12.96.
# MAGIC
# MAGIC Emits `global_temp.TEMP_VIEW_FACT_SIGNAL`.
# MAGIC
# MAGIC ## Measure columns may be NULL — this is a declared SOP deviation
# MAGIC
# MAGIC `ROR`, `ROR_LOWER`, `ROR_UPPER`, `PRR`, `CHI2`, `IC` and `IC025` are left
# MAGIC NULL where the 2x2 table is degenerate. The SOP's numeric default of 0 is
# MAGIC not available to them: `IC025 = 0` is the signal threshold itself, and
# MAGIC `ROR = 0` cannot arise from `(a*d)/(b*c)` at all, so writing either one
# MAGIC converts "not measured" into "measured as zero". `DIAGNOSED` records which
# MAGIC rows were actually assessed. The exception is declared to
# MAGIC `nb_gold_load_exec` by name and documented in `README.md`.

# COMMAND ----------

dbutils.widgets.text("silver_catalog", "", "Silver catalog")
dbutils.widgets.text("silver_schema", "", "Silver schema")
dbutils.widgets.text("gold_catalog", "", "Gold catalog")
dbutils.widgets.text("gold_schema", "", "Gold schema")
dbutils.widgets.text("snapshot_date", "", "Snapshot date (yyyy-MM-dd, blank = today)")
dbutils.widgets.text("min_a", "3", "Minimum co-reports for a row to be emitted")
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## The working universe
# MAGIC
# MAGIC Filtering to suspect drugs is what stops a concomitant medicine from being
# MAGIC scored as the cause: a FAERS report lists up to forty co-medications, and an
# MAGIC unfiltered count attributes metformin's and aspirin's reactions to whatever
# MAGIC else the patient was taking.
# MAGIC
# MAGIC All four cells and `N` come from this same filtered set. A suspect-only
# MAGIC numerator over an all-drug denominator still produces a number called ROR,
# MAGIC but it is no longer the ratio it claims to be.

# COMMAND ----------

work = (
    spark.table(f"{SILVER}.AGT_FAERS_DRUG_REAC")
    .where(F.col("DRUG_CHARACTERIZATION") == CHARACTERIZATION)
    .select("PRIMARYID", "DRUG_NAME", "REACTION_PT", "MODIFIED_DATETIME")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Report-level counting
# MAGIC
# MAGIC Every count is `countDistinct(PRIMARYID)`. The unit of analysis is the
# MAGIC report, never the flattened row. A report with 40 drugs and 47 reactions
# MAGIC expands to 1,880 rows in Silver; counting rows would put 47 into the drug's
# MAGIC marginal instead of 1, inflating cell `b` by each report's reaction count
# MAGIC and deflating every ROR by a factor that varies per drug. Nothing about the
# MAGIC output would look wrong.

# COMMAND ----------

N = work.select("PRIMARYID").distinct().count()
if N == 0:
    raise RuntimeError("no reports in the working set; check the characterization filter")

drug_total = work.groupBy("DRUG_NAME").agg(
    F.countDistinct("PRIMARYID").alias("AB")
)
reaction_total = work.groupBy("REACTION_PT").agg(
    F.countDistinct("PRIMARYID").alias("AC")
)

pairs = work.groupBy("DRUG_NAME", "REACTION_PT").agg(
    F.countDistinct("PRIMARYID").alias("A"),
    F.max("MODIFIED_DATETIME").alias("MODIFIED_DATETIME"),
)

# The marginals above are computed over the whole universe, before min_a is
# applied. Filtering rows afterwards therefore cannot change any surviving row's
# statistics — it only decides which of them are stored.
cells = (
    pairs
    .join(drug_total, on="DRUG_NAME", how="inner")
    .join(reaction_total, on="REACTION_PT", how="inner")
    .where(F.col("A") >= MIN_A)
    .withColumn("N_TOTAL", F.lit(N).cast("bigint"))
    .withColumn("B", (F.col("AB") - F.col("A")).cast("bigint"))
    .withColumn("C", (F.col("AC") - F.col("A")).cast("bigint"))
    .withColumn("D", (F.lit(N) - F.col("A") - F.col("B") - F.col("C")).cast("bigint"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Measures
# MAGIC
# MAGIC ```
# MAGIC ROR      = (a*d) / (b*c)
# MAGIC SE       = sqrt(1/a + 1/b + 1/c + 1/d)
# MAGIC CI       = exp(ln(ROR) +/- 1.96*SE)
# MAGIC PRR      = (a/(a+b)) / (c/(c+d))
# MAGIC chi2     = (ad-bc)^2 * N / ((a+b)(c+d)(a+c)(b+d))
# MAGIC IC       = log2( (a*N) / ((a+b)*(a+c)) )
# MAGIC var_IC   = (1 - a/(a+b))/(a*ln2) + (1 - (a+c)/N)/((a+c)*ln2)
# MAGIC IC025    = IC - 1.96*sqrt(var_IC)
# MAGIC ```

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

# An empty margin does not make a ratio small, it makes it undefined. The ratio
# measures are withheld; IC and IC025 survive because they need only a, a+b, a+c
# and N, all of which are positive whenever a is.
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

# COMMAND ----------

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
    # DIAGNOSED is the difference between "we looked and found nothing" and "we
    # never looked". A consumer that treats a NULL measure as a low one is wrong
    # in one of those cases and right in neither.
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
        F.col("A"), F.col("B"), F.col("C"), F.col("D"), F.col("N_TOTAL"),
        F.col("ROR"), F.col("ROR_LOWER"), F.col("ROR_UPPER"),
        F.col("PRR"), F.col("CHI2"), F.col("IC"), F.col("IC025"),
        F.col("TIER"), F.col("DIAGNOSED"),
        F.col("SNAPSHOT_DATE"), F.col("MODIFIED_DATETIME"),
    )
)

# COMMAND ----------

fact.createOrReplaceGlobalTempView("TEMP_VIEW_FACT_SIGNAL")

view = spark.table("global_temp.TEMP_VIEW_FACT_SIGNAL")
rows = view.count()
orphans = view.where((F.col("DRUG_LHID") == -1) | (F.col("REACTION_LHID") == -1)).count()
by_tier = {r["TIER"]: r["count"] for r in view.groupBy("TIER").count().collect()}
undiagnosed = view.where(~F.col("DIAGNOSED")).count()

print(f"[fact_signal] reports in universe : {N:,}")
print(f"[fact_signal] scored pairs        : {rows:,} (min_a={MIN_A})")
print(f"[fact_signal] tiers               : {by_tier}")
print(f"[fact_signal] unmeasurable rows   : {undiagnosed:,} (DIAGNOSED=false, measures NULL)")

# An orphan key means the dimension and the fact disagree about what a drug is
# called, which would quietly drop rows from every report built on the star.
if orphans:
    raise RuntimeError(f"{orphans} fact rows failed to resolve a dimension key")

dbutils.notebook.exit(f"TEMP_VIEW_FACT_SIGNAL rows={rows}")
