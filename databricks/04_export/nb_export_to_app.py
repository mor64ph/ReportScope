# Databricks notebook source
# MAGIC %md
# MAGIC # Export — Gold to the application's `scored_pairs.parquet`
# MAGIC
# MAGIC This notebook is the seam between the pipeline and the Flask application. It
# MAGIC writes the exact schema `src/app.py` reads, in the exact column order, with
# MAGIC the exact dtypes. Nothing downstream of here validates the shape, so any
# MAGIC change made here has to be made in the app at the same time.
# MAGIC
# MAGIC | Column | Type | Source |
# MAGIC |---|---|---|
# MAGIC | `drug` | str | `DIM_DRUG.DRUG_NAME` |
# MAGIC | `reaction_pt` | str | `DIM_REACTION.REACTION_PT` |
# MAGIC | `a` `b` `c` `d` `N` | int64 | `FACT_SIGNAL` |
# MAGIC | `ROR` `ROR_lower` `ROR_upper` `PRR` `chi2` `IC` `IC025` | float64, nullable | `FACT_SIGNAL` |
# MAGIC | `signal` | bool | derived |
# MAGIC | `tier` | str, lowercase | `FACT_SIGNAL.TIER` |
# MAGIC | `dme` | bool | `DIM_REACTION.IS_DME` |
# MAGIC | `diagnosed` | bool | `FACT_SIGNAL.DIAGNOSED` |
# MAGIC
# MAGIC ## Two things that are not interchangeable with the openFDA path
# MAGIC
# MAGIC 1. `drug` here is the FAERS active-ingredient name in upper case
# MAGIC    (`SEMAGLUTIDE`), not the class key the API path emits (`glp1`). The two
# MAGIC    tables must not be concatenated; a drug appearing under both spellings
# MAGIC    would be scored twice against the same reports.
# MAGIC 2. `diagnosed` here means the 2x2 was measurable. On the API path it meant
# MAGIC    the indication-confounding check had been run. Both answer "was this row
# MAGIC    actually assessed", which is what the application renders, but they are
# MAGIC    not the same assessment.

# COMMAND ----------

dbutils.widgets.text("gold_catalog", "", "Gold catalog")
dbutils.widgets.text("gold_schema", "", "Gold schema")
dbutils.widgets.text("output_path", "", "Destination for scored_pairs.parquet")
dbutils.widgets.text("min_a", "3", "Minimum co-reports to export")
dbutils.widgets.text("max_rows", "500000", "Refuse to export more rows than this")
dbutils.widgets.dropdown("include_none_tier", "true", ["true", "false"], "Export tier=none rows")

# COMMAND ----------

import os

from pyspark.sql import functions as F

GOLD = f"`{dbutils.widgets.get('gold_catalog').strip()}`.`{dbutils.widgets.get('gold_schema').strip()}`"
OUTPUT_PATH = dbutils.widgets.get("output_path").strip()
MIN_A = int(dbutils.widgets.get("min_a").strip())
MAX_ROWS = int(dbutils.widgets.get("max_rows").strip())
INCLUDE_NONE = dbutils.widgets.get("include_none_tier").strip().lower() == "true"

for name in ("gold_catalog", "gold_schema", "output_path"):
    if not dbutils.widgets.get(name).strip():
        raise ValueError(f"widget {name} is required")

# COMMAND ----------

fact = spark.table(f"{GOLD}.FACT_SIGNAL")
dim_drug = spark.table(f"{GOLD}.DIM_DRUG").select("DRUG_LHID", "DRUG_NAME")
dim_reaction = spark.table(f"{GOLD}.DIM_REACTION").select(
    "REACTION_LHID", "REACTION_PT", "IS_DME"
)

# The application's screening gate, reproduced rather than stored: a >= 3 and the
# lower confidence bound above 1. It fires on most measured pairs at this N and
# is kept only because the app displays it; `tier` is the column that separates.
signal = (
    (F.col("A") >= 3)
    & F.col("ROR_LOWER").isNotNull()
    & (F.col("ROR_LOWER") > F.lit(1.0))
)

export = (
    fact
    .where(F.col("A") >= MIN_A)
    .join(F.broadcast(dim_drug), on="DRUG_LHID", how="inner")
    .join(F.broadcast(dim_reaction), on="REACTION_LHID", how="inner")
    .select(
        F.col("DRUG_NAME").alias("drug"),
        F.col("REACTION_PT").alias("reaction_pt"),
        F.col("A").alias("a"),
        F.col("B").alias("b"),
        F.col("C").alias("c"),
        F.col("D").alias("d"),
        F.col("N_TOTAL").alias("N"),
        F.col("ROR"),
        F.col("ROR_LOWER").alias("ROR_lower"),
        F.col("ROR_UPPER").alias("ROR_upper"),
        F.col("PRR"),
        F.col("CHI2").alias("chi2"),
        F.col("IC"),
        F.col("IC025"),
        signal.alias("signal"),
        F.lower(F.col("TIER")).alias("tier"),
        F.col("IS_DME").alias("dme"),
        F.col("DIAGNOSED").alias("diagnosed"),
    )
)

if not INCLUDE_NONE:
    export = export.where(F.col("tier") != "none")

export = export.orderBy(F.col("IC025").desc_nulls_last())

# COMMAND ----------

rows = export.count()
if rows == 0:
    raise RuntimeError("nothing to export; check min_a and the Gold load")
# The application loads this file whole into memory with pandas. Failing loudly
# beats shipping a file that makes the app unusable on first request.
if rows > MAX_ROWS:
    raise RuntimeError(
        f"{rows:,} rows exceeds max_rows={MAX_ROWS:,}; raise min_a, set "
        f"include_none_tier=false, or raise max_rows deliberately"
    )

# COMMAND ----------

# The app calls pandas.read_parquet on a single file. A Spark write produces a
# directory of part files plus _SUCCESS, which is a different artefact with the
# same name, so the frame is materialised on the driver and written once.
pdf = export.toPandas()

for column in ("a", "b", "c", "d", "N"):
    pdf[column] = pdf[column].astype("int64")
for column in ("signal", "dme", "diagnosed"):
    pdf[column] = pdf[column].fillna(False).astype(bool)
for column in ("ROR", "ROR_lower", "ROR_upper", "PRR", "chi2", "IC", "IC025"):
    pdf[column] = pdf[column].astype("float64")

local_path = "/local_disk0/tmp/scored_pairs.parquet"
os.makedirs(os.path.dirname(local_path), exist_ok=True)
pdf.to_parquet(local_path, index=False)

dbutils.fs.cp(f"file:{local_path}", OUTPUT_PATH)
os.remove(local_path)

# COMMAND ----------

measured = int(pdf["diagnosed"].sum())
tiers = pdf["tier"].value_counts().to_dict()
print(f"[export] {len(pdf):,} rows to {OUTPUT_PATH}")
print(f"[export] tiers: {tiers}")
print(f"[export] measured rows: {measured:,}; "
      f"unmeasured (NULL statistics, diagnosed=false): {len(pdf) - measured:,}")

dbutils.notebook.exit(f"scored_pairs rows={len(pdf)}")
