# Databricks notebook source
# MAGIC %md
# MAGIC # Gold — `DIM_DRUG`
# MAGIC
# MAGIC One row per resolved drug entity, keyed by `DRUG_LHID`. Class and
# MAGIC therapeutic area come from the existing `config/targets.json`, which is the
# MAGIC same mapping the openFDA path uses; anything it does not cover is
# MAGIC `NOT DEFINED` rather than guessed.
# MAGIC
# MAGIC Emits `global_temp.TEMP_VIEW_DIM_DRUG`.

# COMMAND ----------

dbutils.widgets.text("silver_catalog", "", "Silver catalog")
dbutils.widgets.text("silver_schema", "", "Silver schema")
dbutils.widgets.text("config_path", "", "Path to config/targets.json readable by Spark")
dbutils.widgets.text("min_alias_length", "6", "Shortest alias allowed to match as a substring")

# COMMAND ----------

import json

from pyspark.sql import Window
from pyspark.sql import functions as F

SILVER_CATALOG = dbutils.widgets.get("silver_catalog").strip()
SILVER_SCHEMA = dbutils.widgets.get("silver_schema").strip()
CONFIG_PATH = dbutils.widgets.get("config_path").strip()
MIN_ALIAS_LEN = int(dbutils.widgets.get("min_alias_length").strip())

for name, value in (("silver_catalog", SILVER_CATALOG), ("silver_schema", SILVER_SCHEMA),
                    ("config_path", CONFIG_PATH)):
    if not value:
        raise ValueError(f"widget {name} is required")

SILVER = f"`{SILVER_CATALOG}`.`{SILVER_SCHEMA}`"
NOT_DEFINED = "NOT DEFINED"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Surrogate key
# MAGIC
# MAGIC `DRUG_LHID` is a deterministic digest of the drug name, not a sequence.
# MAGIC A sequence assigned by `row_number()` renumbers every time a new drug
# MAGIC appears in a quarter, which would repoint existing `FACT_SIGNAL` rows at
# MAGIC different drugs with no error anywhere. A digest gives the same key for the
# MAGIC same name on every run and in every environment.
# MAGIC
# MAGIC 60 bits of SHA-256 keeps the value positive and collision-free at this
# MAGIC cardinality; the build asserts that rather than assuming it.

# COMMAND ----------


def lhid(column):
    return F.conv(F.substring(F.sha2(column, 256), 1, 15), 16, 10).cast("bigint")


# COMMAND ----------

# Read through Spark so the path can be a Volume, DBFS or object store URI
# without this notebook assuming a driver-local mount.
config_text = "\n".join(row.value for row in spark.read.text(CONFIG_PATH).collect())
targets = json.loads(config_text)

area_keys = sorted(targets.get("areas", {}).keys())
withdrawn = {w.strip().upper() for w in targets.get("withdrawn", []) if w and w.strip()}

alias_rows = []
ambiguous = set()
seen = {}
for class_key in sorted(targets.get("classes", {})):
    meta = targets["classes"][class_key] or {}
    area = (meta.get("area") or "").strip().upper() or NOT_DEFINED
    for molecule in sorted((meta.get("molecules") or {})):
        aliases = set(meta["molecules"][molecule] or []) | {molecule}
        for alias in aliases:
            key = alias.strip().upper()
            if not key:
                continue
            if key in seen and seen[key] != (class_key.upper(), area):
                # A molecule listed under two classes (beta blockers sit in both
                # the cardiac and the antihypertensive area). First class wins so
                # the mapping stays a function; the count is printed so a growing
                # number is noticed rather than absorbed.
                ambiguous.add(key)
                continue
            seen[key] = (class_key.upper(), area)
            alias_rows.append((key, class_key.upper(), area, molecule.strip().upper(), len(key)))

print(f"[dim_drug] {len(alias_rows)} aliases over {len(targets.get('classes', {}))} classes "
      f"and {len(area_keys)} therapeutic areas")
print(f"[dim_drug] {len(ambiguous)} aliases claimed by more than one class")

alias_df = F.broadcast(
    spark.createDataFrame(
        alias_rows,
        "ALIAS string, DRUG_CLASS string, THERAPEUTIC_AREA string, "
        "MOLECULE string, ALIAS_LEN int",
    )
)

# COMMAND ----------

names = (
    spark.table(f"{SILVER}.AGT_FAERS_DRUG_REAC")
    .groupBy("DRUG_NAME")
    .agg(F.max("MODIFIED_DATETIME").alias("MODIFIED_DATETIME"))
)

exact = (
    names.join(alias_df, names["DRUG_NAME"] == alias_df["ALIAS"], "left")
    .select("DRUG_NAME", "MODIFIED_DATETIME", "DRUG_CLASS", "THERAPEUTIC_AREA")
)

matched = exact.where(F.col("DRUG_CLASS").isNotNull())
unmatched = exact.where(F.col("DRUG_CLASS").isNull()).select("DRUG_NAME", "MODIFIED_DATETIME")

# FAERS names carry salts, strengths and brand wrappers ("OZEMPIC (SEMAGLUTIDE)",
# "SEMAGLUTIDE SODIUM"), so an exact match alone resolves only a fraction. The
# longest containing alias wins, which keeps "INSULIN GLARGINE" off the plain
# "INSULIN" mapping. Short aliases are excluded because a three-letter fragment
# matches unrelated molecules far more often than it matches its own.
long_alias = alias_df.where(F.col("ALIAS_LEN") >= MIN_ALIAS_LEN)

contained = (
    unmatched.join(
        long_alias,
        F.instr(unmatched["DRUG_NAME"], long_alias["ALIAS"]) > 0,
        "inner",
    )
    .withColumn(
        "_RN",
        F.row_number().over(
            Window.partitionBy("DRUG_NAME").orderBy(
                F.col("ALIAS_LEN").desc(), F.col("ALIAS").asc()
            )
        ),
    )
    .where(F.col("_RN") == 1)
    .select("DRUG_NAME", "MODIFIED_DATETIME", "DRUG_CLASS", "THERAPEUTIC_AREA")
)

still_unmatched = (
    unmatched.join(contained.select("DRUG_NAME"), on="DRUG_NAME", how="left_anti")
    .select(
        "DRUG_NAME",
        "MODIFIED_DATETIME",
        F.lit(None).cast("string").alias("DRUG_CLASS"),
        F.lit(None).cast("string").alias("THERAPEUTIC_AREA"),
    )
)

resolved = matched.unionByName(contained).unionByName(still_unmatched)

# COMMAND ----------

withdrawn_col = F.lit(False)
if withdrawn:
    withdrawn_col = F.col("DRUG_NAME").isin(sorted(withdrawn))

dim = resolved.select(
    lhid(F.col("DRUG_NAME")).alias("DRUG_LHID"),
    F.col("DRUG_NAME"),
    F.coalesce(F.col("DRUG_CLASS"), F.lit(NOT_DEFINED)).alias("DRUG_CLASS"),
    F.coalesce(F.col("THERAPEUTIC_AREA"), F.lit(NOT_DEFINED)).alias("THERAPEUTIC_AREA"),
    withdrawn_col.alias("IS_WITHDRAWN"),
    F.col("MODIFIED_DATETIME"),
)

# Facts that fail to resolve a drug point here instead of carrying a NULL key,
# which is what lets the no-NULL rule hold on every dimension reference.
unknown_member = spark.createDataFrame(
    [(-1, NOT_DEFINED, NOT_DEFINED, NOT_DEFINED, False)],
    "DRUG_LHID bigint, DRUG_NAME string, DRUG_CLASS string, "
    "THERAPEUTIC_AREA string, IS_WITHDRAWN boolean",
).withColumn("MODIFIED_DATETIME", F.current_timestamp())

dim = dim.unionByName(unknown_member)

# COMMAND ----------

dim.createOrReplaceGlobalTempView("TEMP_VIEW_DIM_DRUG")

view = spark.table("global_temp.TEMP_VIEW_DIM_DRUG")
rows, keys = view.count(), view.select("DRUG_LHID").distinct().count()
if rows != keys:
    raise RuntimeError(f"DRUG_LHID collision: {rows} rows but {keys} distinct keys")

classified = view.where(F.col("DRUG_CLASS") != NOT_DEFINED).count()
print(f"[dim_drug] {rows:,} drugs, {classified:,} mapped to a class "
      f"({100.0 * classified / max(rows, 1):.1f}%)")

dbutils.notebook.exit(f"TEMP_VIEW_DIM_DRUG rows={rows}")
