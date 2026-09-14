# Databricks notebook source
# MAGIC %md
# MAGIC # Gold — `DIM_REACTION`
# MAGIC
# MAGIC One row per MedDRA preferred term seen in the data, flagged against the
# MAGIC existing `config/dme.txt` list of designated medical events.
# MAGIC
# MAGIC Emits `global_temp.TEMP_VIEW_DIM_REACTION`.

# COMMAND ----------

dbutils.widgets.text("silver_catalog", "", "Silver catalog")
dbutils.widgets.text("silver_schema", "", "Silver schema")
dbutils.widgets.text("dme_path", "", "Path to config/dme.txt readable by Spark")
dbutils.widgets.text("soc_path", "", "Optional MedDRA PT-to-SOC mapping (pt$soc)")

# COMMAND ----------

from pyspark.sql import functions as F

SILVER_CATALOG = dbutils.widgets.get("silver_catalog").strip()
SILVER_SCHEMA = dbutils.widgets.get("silver_schema").strip()
DME_PATH = dbutils.widgets.get("dme_path").strip()
SOC_PATH = dbutils.widgets.get("soc_path").strip()

for name, value in (("silver_catalog", SILVER_CATALOG), ("silver_schema", SILVER_SCHEMA),
                    ("dme_path", DME_PATH)):
    if not value:
        raise ValueError(f"widget {name} is required")

SILVER = f"`{SILVER_CATALOG}`.`{SILVER_SCHEMA}`"
NOT_DEFINED = "NOT DEFINED"


def lhid(column):
    return F.conv(F.substring(F.sha2(column, 256), 1, 15), 16, 10).cast("bigint")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Designated medical events
# MAGIC
# MAGIC `IS_DME` exists because ranking reactions by how often they are reported
# MAGIC buries the severe rare ones: a frequency-ranked candidate list missed
# MAGIC fluoroquinolone x tendon rupture and lamotrigine x Stevens-Johnson outright,
# MAGIC both boxed warnings. The flag lets a consumer surface those rows regardless
# MAGIC of where they rank.

# COMMAND ----------

dme_terms = sorted({
    row.value.strip().upper()
    for row in spark.read.text(DME_PATH).collect()
    if row.value and row.value.strip() and not row.value.lstrip().startswith("#")
})
print(f"[dim_reaction] {len(dme_terms)} designated medical events loaded")

dme_df = F.broadcast(
    spark.createDataFrame([(t,) for t in dme_terms], "DME_PT string")
)

# COMMAND ----------

# MedDRA's System Organ Class hierarchy is licensed and cannot ship with this
# repository, so SOC_GROUP is NOT DEFINED unless an authorised mapping file is
# supplied. An invented grouping would look identical to a real one downstream.
if SOC_PATH:
    soc_df = F.broadcast(
        spark.read.option("sep", "$").option("header", True).option("inferSchema", False)
        .csv(SOC_PATH)
        .select(
            F.upper(F.trim(F.col("pt"))).alias("SOC_PT"),
            F.upper(F.trim(F.col("soc"))).alias("SOC_GROUP_SRC"),
        )
        .dropDuplicates(["SOC_PT"])
    )
else:
    soc_df = F.broadcast(spark.createDataFrame([], "SOC_PT string, SOC_GROUP_SRC string"))
    print("[dim_reaction] no soc_path supplied; SOC_GROUP will be NOT DEFINED")

# COMMAND ----------

terms = (
    spark.table(f"{SILVER}.AGT_FAERS_DRUG_REAC")
    .groupBy("REACTION_PT")
    .agg(F.max("MODIFIED_DATETIME").alias("MODIFIED_DATETIME"))
)

dim = (
    terms
    .join(dme_df, terms["REACTION_PT"] == dme_df["DME_PT"], "left")
    .join(soc_df, terms["REACTION_PT"] == soc_df["SOC_PT"], "left")
    .select(
        lhid(F.col("REACTION_PT")).alias("REACTION_LHID"),
        F.col("REACTION_PT"),
        F.col("DME_PT").isNotNull().alias("IS_DME"),
        F.coalesce(F.col("SOC_GROUP_SRC"), F.lit(NOT_DEFINED)).alias("SOC_GROUP"),
        F.col("MODIFIED_DATETIME"),
    )
)

unknown_member = spark.createDataFrame(
    [(-1, NOT_DEFINED, False, NOT_DEFINED)],
    "REACTION_LHID bigint, REACTION_PT string, IS_DME boolean, SOC_GROUP string",
).withColumn("MODIFIED_DATETIME", F.current_timestamp())

dim = dim.unionByName(unknown_member)

# COMMAND ----------

dim.createOrReplaceGlobalTempView("TEMP_VIEW_DIM_REACTION")

view = spark.table("global_temp.TEMP_VIEW_DIM_REACTION")
rows, keys = view.count(), view.select("REACTION_LHID").distinct().count()
if rows != keys:
    raise RuntimeError(f"REACTION_LHID collision: {rows} rows but {keys} distinct keys")

matched_dme = view.where(F.col("IS_DME")).count()
print(f"[dim_reaction] {rows:,} preferred terms, {matched_dme} flagged as DME")

# A DME list that matches almost nothing means the term spellings have drifted
# from MedDRA, which would silently switch off the rare-severe-event sweep.
if dme_terms and matched_dme < len(dme_terms) // 2:
    print(f"[dim_reaction] WARNING: only {matched_dme} of {len(dme_terms)} DME terms "
          f"matched a reaction in the data; check config/dme.txt spellings")

dbutils.notebook.exit(f"TEMP_VIEW_DIM_REACTION rows={rows}")
