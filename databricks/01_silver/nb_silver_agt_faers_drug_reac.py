# Databricks notebook source
# MAGIC %md
# MAGIC # Silver — `AGT_FAERS_DRUG_REAC`
# MAGIC
# MAGIC Grain: de-duplicated report x drug x reaction, carrying the drug
# MAGIC characterization so a concomitant medicine is never counted as a suspect one.
# MAGIC
# MAGIC ## Why this is a Silver table and not folded into Gold
# MAGIC
# MAGIC The SOP builds Silver only where the result is reused. This one feeds
# MAGIC `FACT_SIGNAL`, `FACT_SIGNAL_STRAT`, `FACT_DRUG_PAIR`, `DIM_DRUG` and
# MAGIC `DIM_REACTION` — five Gold tables. It also owns the drug-name resolution
# MAGIC rule, and a dimension built on one resolution rule with facts built on
# MAGIC another would join to nothing without failing.
# MAGIC
# MAGIC Emits `global_temp.TEMP_VIEW_AGT_FAERS_DRUG_REAC`.

# COMMAND ----------

dbutils.widgets.text("source_catalog", "", "Bronze catalog")
dbutils.widgets.text("source_schema", "", "Bronze schema")

# COMMAND ----------

from pyspark.sql import Window
from pyspark.sql import functions as F

SRC_CATALOG = dbutils.widgets.get("source_catalog").strip()
SRC_SCHEMA = dbutils.widgets.get("source_schema").strip()

for name, value in (("source_catalog", SRC_CATALOG), ("source_schema", SRC_SCHEMA)):
    if not value:
        raise ValueError(f"widget {name} is required")

BRONZE = f"`{SRC_CATALOG}`.`{SRC_SCHEMA}`"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Survivor set
# MAGIC
# MAGIC The SOP allows Silver to read Bronze only, so the case-version survivor rule
# MAGIC is applied here from `BRONZE_FAERS_DEMO` rather than read back from
# MAGIC `AGT_FAERS_REPORT`. The two notebooks must therefore be changed together:
# MAGIC if the rules diverge, the report universe of `FACT_SIGNAL` stops matching
# MAGIC the one the stratified fact reconciles against, and nothing fails loudly.

# COMMAND ----------

demo = spark.table(f"{BRONZE}.BRONZE_FAERS_DEMO")

survivor = Window.partitionBy("CASEID").orderBy(
    F.col("CASEVERSION").desc_nulls_last(),
    F.col("FDA_DT").desc_nulls_last(),
    F.col("QUARTER").desc_nulls_last(),
    F.col("PRIMARYID").desc_nulls_last(),
)

surviving_ids = (
    demo
    .where(F.col("PRIMARYID").isNotNull() & F.col("CASEID").isNotNull())
    .withColumn("_RN", F.row_number().over(survivor))
    .where(F.col("_RN") == 1)
    .select(
        F.col("PRIMARYID").cast("bigint").alias("PRIMARYID"),
        F.col("CASEID").cast("bigint").alias("CASEID"),
        F.col("QUARTER").alias("SOURCE_QUARTER"),
        F.col("MODIFIED_DATETIME").alias("DEMO_MODIFIED_DATETIME"),
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Drugs
# MAGIC
# MAGIC `ROLE_COD` in the ASCII files is a two-letter code; the numeric
# MAGIC `drugcharacterization` the application already speaks is the openFDA
# MAGIC rendering of the same field. Both PS (primary suspect) and SS (secondary
# MAGIC suspect) map to 1, which is why a suspect filter on the ASCII data must not
# MAGIC be written as `ROLE_COD = 'PS'` — that silently discards every secondary
# MAGIC suspect. 4 is the undocumented value that appears in the API feed and is
# MAGIC used here for anything outside the documented three.

# COMMAND ----------

role = F.upper(F.trim(F.col("ROLE_COD")))
characterization = (
    F.when(role.isin("PS", "SS"), F.lit(1))
    .when(role == "C", F.lit(2))
    .when(role == "I", F.lit(3))
    .otherwise(F.lit(4))
)

# PROD_AI is the active ingredient and is the only field that resolves a brand to
# the molecule behind it. It is blank on a sizeable minority of rows, where the
# verbatim DRUGNAME is all there is.
#
# Known limitation, deliberately not handled: PROD_AI renders a combination
# product as backslash-separated ingredients ("AMLODIPINE BESYLATE\VALSARTAN").
# Splitting them would change the grain and double-count the co-formulated
# reports, so the combination is kept as one drug entity.
drug_name = F.upper(F.trim(
    F.coalesce(
        F.when(F.trim(F.col("PROD_AI")) != "", F.col("PROD_AI")),
        F.when(F.trim(F.col("DRUGNAME")) != "", F.col("DRUGNAME")),
    )
))

drugs = (
    spark.table(f"{BRONZE}.BRONZE_FAERS_DRUG")
    .select(
        F.col("PRIMARYID").cast("bigint").alias("PRIMARYID"),
        F.col("DRUG_SEQ").cast("int").alias("DRUG_SEQ"),
        role.alias("ROLE_COD"),
        characterization.alias("DRUG_CHARACTERIZATION"),
        drug_name.alias("DRUG_NAME"),
        F.col("MODIFIED_DATETIME").alias("DRUG_MODIFIED_DATETIME"),
    )
    .where(F.col("DRUG_NAME").isNotNull() & (F.col("DRUG_NAME") != ""))
    .join(surviving_ids.select("PRIMARYID"), on="PRIMARYID", how="inner")
)

# The same ingredient is often listed several times in one report under different
# brand spellings or dose forms. Left in, each repetition counts again toward the
# report's own drug count and toward every pair that report contributes.
drugs = (
    drugs
    .groupBy("PRIMARYID", "DRUG_NAME")
    .agg(
        F.min("DRUG_CHARACTERIZATION").alias("DRUG_CHARACTERIZATION"),
        F.min("DRUG_SEQ").alias("DRUG_SEQ"),
        F.max("DRUG_MODIFIED_DATETIME").alias("DRUG_MODIFIED_DATETIME"),
    )
)

# COMMAND ----------

reactions = (
    spark.table(f"{BRONZE}.BRONZE_FAERS_REAC")
    .select(
        F.col("PRIMARYID").cast("bigint").alias("PRIMARYID"),
        F.upper(F.trim(F.col("PT"))).alias("REACTION_PT"),
        F.col("MODIFIED_DATETIME").alias("REAC_MODIFIED_DATETIME"),
    )
    .where(F.col("REACTION_PT").isNotNull() & (F.col("REACTION_PT") != ""))
    .join(surviving_ids.select("PRIMARYID"), on="PRIMARYID", how="inner")
    .dropDuplicates(["PRIMARYID", "REACTION_PT"])
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Report weights
# MAGIC
# MAGIC A report naming 40 drugs and 47 reactions expands to 1,880 rows here. That
# MAGIC is the correct grain, but it means one patient carries 1,880 times the row
# MAGIC weight of a single-drug report. Every downstream consumer must aggregate on
# MAGIC `countDistinct(PRIMARYID)` rather than on rows; these two columns exist so a
# MAGIC consumer that needs to weight or exclude the polypharmacy tail can do so
# MAGIC without recomputing the report shape.

# COMMAND ----------

per_report = (
    drugs
    .groupBy("PRIMARYID")
    .agg(
        F.countDistinct("DRUG_NAME").alias("N_DRUGS"),
        F.countDistinct(
            F.when(F.col("DRUG_CHARACTERIZATION") == 1, F.col("DRUG_NAME"))
        ).alias("N_SUSPECT_DRUGS"),
    )
    .join(
        reactions.groupBy("PRIMARYID").agg(
            F.countDistinct("REACTION_PT").alias("N_REACTIONS")
        ),
        on="PRIMARYID",
        how="inner",
    )
)

# COMMAND ----------

# Every column name across the four inputs is distinct apart from the join key,
# so the joins collapse cleanly and nothing below needs a qualifier.
drug_reac = (
    drugs
    .join(reactions, on="PRIMARYID", how="inner")
    .join(per_report, on="PRIMARYID", how="inner")
    .join(surviving_ids, on="PRIMARYID", how="inner")
    .select(
        F.col("PRIMARYID"),
        F.col("CASEID"),
        F.col("DRUG_SEQ").cast("int").alias("DRUG_SEQ"),
        F.col("DRUG_NAME"),
        F.col("DRUG_CHARACTERIZATION").cast("int").alias("DRUG_CHARACTERIZATION"),
        F.col("REACTION_PT"),
        F.col("N_DRUGS").cast("int").alias("N_DRUGS"),
        F.col("N_SUSPECT_DRUGS").cast("int").alias("N_SUSPECT_DRUGS"),
        F.col("N_REACTIONS").cast("int").alias("N_REACTIONS"),
        F.col("SOURCE_QUARTER"),
        F.greatest(
            F.col("DEMO_MODIFIED_DATETIME"),
            F.col("DRUG_MODIFIED_DATETIME"),
            F.col("REAC_MODIFIED_DATETIME"),
        ).alias("MODIFIED_DATETIME"),
    )
)

# COMMAND ----------

drug_reac.createOrReplaceGlobalTempView("TEMP_VIEW_AGT_FAERS_DRUG_REAC")

view = spark.table("global_temp.TEMP_VIEW_AGT_FAERS_DRUG_REAC")
rows = view.count()
suspect_rows = view.where(F.col("DRUG_CHARACTERIZATION") == 1).count()
reports = view.select("PRIMARYID").distinct().count()

print(f"[silver] drug x reaction rows : {rows:,}")
print(f"[silver] suspect-only rows    : {suspect_rows:,} "
      f"({100.0 * suspect_rows / max(rows, 1):.1f}%)")
print(f"[silver] reports represented  : {reports:,} "
      f"({rows / max(reports, 1):.1f} rows per report)")

dbutils.notebook.exit(f"TEMP_VIEW_AGT_FAERS_DRUG_REAC rows={rows}")
