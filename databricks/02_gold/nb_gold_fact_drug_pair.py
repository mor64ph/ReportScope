# Databricks notebook source
# MAGIC %md
# MAGIC # Gold — `FACT_DRUG_PAIR`
# MAGIC
# MAGIC Record-level drug co-occurrence for interaction analysis. This is the gap the
# MAGIC openFDA aggregate path cannot close at all: the API can say how many reports
# MAGIC mention two drugs, but only record-level data can say which reports, and a
# MAGIC co-occurrence count without the underlying records cannot be stratified,
# MAGIC de-duplicated or restricted to suspect drugs.
# MAGIC
# MAGIC ## Two baselines, both stored
# MAGIC
# MAGIC A multiplicative-only implementation of this measure already exists in
# MAGIC `src/interactions.py` and it failed all twelve curated pairs in
# MAGIC `config/interaction_pairs.json`:
# MAGIC
# MAGIC ```
# MAGIC warfarin + NSAID        x GI HAEMORRHAGE        n=1,565   omega025 -1.19
# MAGIC opioid + benzodiazepine x RESPIRATORY DEPRESSION n=513    omega025 -2.94
# MAGIC ACE inhibitor + NSAID   x ACUTE KIDNEY INJURY   n=1,454   omega025 -1.78
# MAGIC ```
# MAGIC
# MAGIC The multiplicative baseline becomes unreachable when both drugs already
# MAGIC associate strongly with the reaction on their own. For warfarin + NSAID it
# MAGIC demands that 9.78% of co-reports mention GI bleeding; the observed 4.56% is
# MAGIC far above background and clinically real, and still scores negative. What did
# MAGIC clear the bar was confounding — the same pair reached +3.71 on SEPSIS, which
# MAGIC is hospitalised patients rather than any interaction. The measure inverts.
# MAGIC
# MAGIC So `OMEGA` and `OMEGA025` are computed against the **additive** baseline,
# MAGIC which asks whether combined risk exceeds the sum of the parts rather than the
# MAGIC product. `EXPECTED_MULTIPLICATIVE` is stored beside it so the old measure
# MAGIC stays reconstructible from this table without another run:
# MAGIC `omega_mult = log2((N_TRIPLE + 0.5) / (EXPECTED_MULTIPLICATIVE + 0.5))`.
# MAGIC
# MAGIC **This table is not exported to the application.** The additive baseline has
# MAGIC not yet been validated against those twelve pairs. Until it passes them, this
# MAGIC is a research table.
# MAGIC
# MAGIC Emits `global_temp.TEMP_VIEW_FACT_DRUG_PAIR`.

# COMMAND ----------

dbutils.widgets.text("silver_catalog", "", "Silver catalog")
dbutils.widgets.text("silver_schema", "", "Silver schema")
dbutils.widgets.text("gold_catalog", "", "Gold catalog")
dbutils.widgets.text("gold_schema", "", "Gold schema")
dbutils.widgets.text("snapshot_date", "", "Snapshot date (yyyy-MM-dd, blank = today)")
dbutils.widgets.text("min_triple", "5", "Minimum reports naming both drugs and the reaction")
dbutils.widgets.text("max_suspect_drugs", "10", "Reports with more suspect drugs are excluded")
dbutils.widgets.text("drug_characterization", "1", "1=Suspect, 2=Concomitant, 3=Interacting")

# COMMAND ----------

from pyspark.sql import functions as F

SILVER = f"`{dbutils.widgets.get('silver_catalog').strip()}`.`{dbutils.widgets.get('silver_schema').strip()}`"
GOLD = f"`{dbutils.widgets.get('gold_catalog').strip()}`.`{dbutils.widgets.get('gold_schema').strip()}`"
SNAPSHOT = dbutils.widgets.get("snapshot_date").strip()
MIN_TRIPLE = int(dbutils.widgets.get("min_triple").strip())
MAX_SUSPECT = int(dbutils.widgets.get("max_suspect_drugs").strip())
CHARACTERIZATION = int(dbutils.widgets.get("drug_characterization").strip())

for name in ("silver_catalog", "silver_schema", "gold_catalog", "gold_schema"):
    if not dbutils.widgets.get(name).strip():
        raise ValueError(f"widget {name} is required")

snapshot_col = F.to_date(F.lit(SNAPSHOT)) if SNAPSHOT else F.current_date()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Working universe
# MAGIC
# MAGIC Pairs grow quadratically with a report's drug count: a 10-drug report yields
# MAGIC 45 pairs, a 40-drug report yields 780. Left uncapped, the polypharmacy tail
# MAGIC supplies most of the pair rows in the table while representing a tiny
# MAGIC fraction of the patients, and it supplies them for co-prescription reasons
# MAGIC rather than pharmacological ones. The cap is applied to the whole universe,
# MAGIC not just to pair generation, so every marginal in the formulae below is
# MAGIC counted over the same set of reports.

# COMMAND ----------

silver = (
    spark.table(f"{SILVER}.AGT_FAERS_DRUG_REAC")
    .where(F.col("DRUG_CHARACTERIZATION") == CHARACTERIZATION)
    .where(F.col("N_SUSPECT_DRUGS") <= MAX_SUSPECT)
)

report_drugs = silver.select("PRIMARYID", "DRUG_NAME").distinct()
report_reactions = silver.select("PRIMARYID", "REACTION_PT").distinct()
modified = silver.agg(F.max("MODIFIED_DATETIME")).collect()[0][0]

N = report_drugs.select("PRIMARYID").distinct().count()
if N == 0:
    raise RuntimeError("no reports survive the suspect and polypharmacy filters")

drug_total = report_drugs.groupBy("DRUG_NAME").agg(
    F.countDistinct("PRIMARYID").alias("N_DRUG")
)
reaction_total = report_reactions.groupBy("REACTION_PT").agg(
    F.countDistinct("PRIMARYID").alias("N_REACTION")
)
drug_reaction_total = (
    silver.groupBy("DRUG_NAME", "REACTION_PT")
    .agg(F.countDistinct("PRIMARYID").alias("N_DRUG_REACTION"))
)

# COMMAND ----------

# DRUG_A < DRUG_B makes each unordered pair appear once. Without it every pair is
# stored twice under swapped keys and any count over the table doubles.
left = report_drugs.select(
    F.col("PRIMARYID"), F.col("DRUG_NAME").alias("DRUG_A")
)
right = report_drugs.select(
    F.col("PRIMARYID"), F.col("DRUG_NAME").alias("DRUG_B")
)

pair_reports = left.join(right, on="PRIMARYID", how="inner").where(
    F.col("DRUG_A") < F.col("DRUG_B")
)

pair_total = (
    pair_reports.groupBy("DRUG_A", "DRUG_B")
    .agg(F.countDistinct("PRIMARYID").alias("N_BOTH"))
    # A triple can never exceed the pair count that contains it, so discarding
    # pairs below the triple floor here cannot drop a qualifying row. It removes
    # most of the pair space before the reaction join multiplies it.
    .where(F.col("N_BOTH") >= MIN_TRIPLE)
)

triples = (
    pair_reports
    .join(pair_total.select("DRUG_A", "DRUG_B"), on=["DRUG_A", "DRUG_B"], how="left_semi")
    .join(report_reactions, on="PRIMARYID", how="inner")
    .groupBy("DRUG_A", "DRUG_B", "REACTION_PT")
    .agg(F.countDistinct("PRIMARYID").alias("N_TRIPLE"))
    .where(F.col("N_TRIPLE") >= MIN_TRIPLE)
)

# COMMAND ----------

joined = (
    triples
    .join(pair_total, on=["DRUG_A", "DRUG_B"], how="inner")
    .join(drug_total.withColumnRenamed("DRUG_NAME", "DRUG_A")
          .withColumnRenamed("N_DRUG", "N_A"), on="DRUG_A", how="inner")
    .join(drug_total.withColumnRenamed("DRUG_NAME", "DRUG_B")
          .withColumnRenamed("N_DRUG", "N_B"), on="DRUG_B", how="inner")
    .join(reaction_total, on="REACTION_PT", how="inner")
    .join(
        drug_reaction_total
        .withColumnRenamed("DRUG_NAME", "DRUG_A")
        .withColumnRenamed("N_DRUG_REACTION", "N_A_REACTION"),
        on=["DRUG_A", "REACTION_PT"], how="inner",
    )
    .join(
        drug_reaction_total
        .withColumnRenamed("DRUG_NAME", "DRUG_B")
        .withColumnRenamed("N_DRUG_REACTION", "N_B_REACTION"),
        on=["DRUG_B", "REACTION_PT"], how="inner",
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Baselines
# MAGIC
# MAGIC ```
# MAGIC p_a = n_ar / n_a          share of A's reports naming the reaction
# MAGIC p_b = n_br / n_b          the same for B
# MAGIC p_0 = n_r  / N            background share
# MAGIC
# MAGIC multiplicative  E = n_both * (p_a * p_b) / p_0
# MAGIC additive        E = n_both * (p_a + p_b - p_0)
# MAGIC ```
# MAGIC
# MAGIC The multiplicative form is the one in `src/interactions.py`, rearranged:
# MAGIC `(n_11 * n_1r * n_br) / (n_a * n_b * n_r) * N` is the same quantity.
# MAGIC
# MAGIC The additive form subtracts the background once so it is not counted twice,
# MAGIC which is the excess-risk formulation. On the warfarin + NSAID figures it
# MAGIC predicts roughly 4.4% against an observed 4.56%, where the multiplicative
# MAGIC form predicted 9.78% — the difference between recovering the interaction and
# MAGIC scoring it as protective.

# COMMAND ----------

n_both = F.col("N_BOTH").cast("double")
n_triple = F.col("N_TRIPLE").cast("double")
p_a = F.col("N_A_REACTION").cast("double") / F.col("N_A").cast("double")
p_b = F.col("N_B_REACTION").cast("double") / F.col("N_B").cast("double")
p_0 = F.col("N_REACTION").cast("double") / F.lit(float(N))

expected_mult = n_both * (p_a * p_b) / p_0

# Clamped to the background rate at the bottom and to the pair count at the top.
# A negative expectation is not a weaker prediction, it is an impossible one, and
# it would make the log ratio below arbitrarily large in the wrong direction.
expected_add = F.least(
    F.greatest(n_both * (p_a + p_b - p_0), n_both * p_0),
    n_both,
)


def omega_of(expected):
    return F.log2((n_triple + F.lit(0.5)) / (expected + F.lit(0.5)))


# Noren (2008) shrinkage. The penalty is deliberately severe at small n: an
# unshrunk ratio would declare an interaction for nearly every commonly
# co-prescribed pair, because interaction cells are sparse almost by definition.
penalty = (
    F.lit(3.3) * F.pow(n_triple + F.lit(0.5), F.lit(-0.5))
    + F.lit(2.0) * F.pow(n_triple + F.lit(0.5), F.lit(-1.5))
)

omega = omega_of(expected_add)
omega025 = omega - penalty

unmeasurable = (
    (F.col("N_A") <= 0) | (F.col("N_B") <= 0) | (F.col("N_REACTION") <= 0)
    | (expected_add <= 0)
)

# COMMAND ----------

dim_drug = spark.table(f"{GOLD}.DIM_DRUG").select("DRUG_LHID", "DRUG_NAME")
dim_reaction = spark.table(f"{GOLD}.DIM_REACTION").select("REACTION_LHID", "REACTION_PT")

fact = (
    joined
    .withColumn("EXPECTED_ADDITIVE", expected_add.cast("decimal(32,3)"))
    .withColumn("EXPECTED_MULTIPLICATIVE", expected_mult.cast("decimal(32,3)"))
    .withColumn(
        "OMEGA",
        F.when(unmeasurable, F.lit(None).cast("double")).otherwise(F.round(omega, 4)),
    )
    .withColumn(
        "OMEGA025",
        F.when(unmeasurable, F.lit(None).cast("double")).otherwise(F.round(omega025, 4)),
    )
    .withColumn("N_A_ONLY", (F.col("N_A_REACTION") - F.col("N_TRIPLE")).cast("bigint"))
    .withColumn("N_B_ONLY", (F.col("N_B_REACTION") - F.col("N_TRIPLE")).cast("bigint"))
    .join(
        F.broadcast(dim_drug.withColumnRenamed("DRUG_NAME", "DRUG_A")
                    .withColumnRenamed("DRUG_LHID", "DRUG_A_LHID")),
        on="DRUG_A", how="left",
    )
    .join(
        F.broadcast(dim_drug.withColumnRenamed("DRUG_NAME", "DRUG_B")
                    .withColumnRenamed("DRUG_LHID", "DRUG_B_LHID")),
        on="DRUG_B", how="left",
    )
    .join(F.broadcast(dim_reaction), on="REACTION_PT", how="left")
    .select(
        F.coalesce(F.col("DRUG_A_LHID"), F.lit(-1)).cast("bigint").alias("DRUG_A_LHID"),
        F.coalesce(F.col("DRUG_B_LHID"), F.lit(-1)).cast("bigint").alias("DRUG_B_LHID"),
        F.coalesce(F.col("REACTION_LHID"), F.lit(-1)).cast("bigint").alias("REACTION_LHID"),
        F.col("N_BOTH").cast("bigint").alias("N_BOTH"),
        F.col("N_TRIPLE").cast("bigint").alias("N_TRIPLE"),
        F.col("N_A_ONLY"), F.col("N_B_ONLY"),
        F.col("EXPECTED_ADDITIVE"), F.col("EXPECTED_MULTIPLICATIVE"),
        F.col("OMEGA"), F.col("OMEGA025"),
        F.lit("ADDITIVE").alias("OMEGA_BASELINE"),
        snapshot_col.alias("SNAPSHOT_DATE"),
        F.lit(modified).cast("timestamp").alias("MODIFIED_DATETIME"),
    )
)

# COMMAND ----------

fact.createOrReplaceGlobalTempView("TEMP_VIEW_FACT_DRUG_PAIR")

view = spark.table("global_temp.TEMP_VIEW_FACT_DRUG_PAIR")
rows = view.count()
positive = view.where(F.col("OMEGA025") > 0).count()
print(f"[fact_drug_pair] reports in universe : {N:,} (max {MAX_SUSPECT} suspect drugs)")
print(f"[fact_drug_pair] triples stored      : {rows:,} (min_triple={MIN_TRIPLE})")
print(f"[fact_drug_pair] omega025 > 0        : {positive:,} "
      f"({100.0 * positive / max(rows, 1):.1f}%) — additive baseline, not yet validated")

dbutils.notebook.exit(f"TEMP_VIEW_FACT_DRUG_PAIR rows={rows}")
