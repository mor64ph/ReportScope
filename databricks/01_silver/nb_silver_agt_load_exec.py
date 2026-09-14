# Databricks notebook source
# MAGIC %md
# MAGIC # Silver exec — generic Global Temp View to Delta loader
# MAGIC
# MAGIC The SOP splits every Silver build in two: a transform notebook that ends by
# MAGIC registering `global_temp.TEMP_VIEW_<NAME>`, and this notebook, which is the
# MAGIC only thing that writes a physical table. One loader means one place where
# MAGIC write mode, partitioning and merge keys are decided.
# MAGIC
# MAGIC Global temp views live in the Spark application, not the notebook session, so
# MAGIC the transform task and this task must run on the **same job cluster**.

# COMMAND ----------

dbutils.widgets.text("temp_view", "", "Global temp view name (without global_temp.)")
dbutils.widgets.text("target_catalog", "", "Target catalog")
dbutils.widgets.text("target_schema", "", "Target schema")
dbutils.widgets.text("target_table", "", "Target table name")
dbutils.widgets.dropdown("write_mode", "overwrite", ["overwrite", "merge"], "Write mode")
dbutils.widgets.text("merge_keys", "", "Comma-separated merge keys (write_mode=merge)")
dbutils.widgets.text("partition_by", "", "Comma-separated partition columns")

# COMMAND ----------

from pyspark.sql import functions as F

TEMP_VIEW = dbutils.widgets.get("temp_view").strip()
CATALOG = dbutils.widgets.get("target_catalog").strip()
SCHEMA = dbutils.widgets.get("target_schema").strip()
TABLE = dbutils.widgets.get("target_table").strip()
MODE = dbutils.widgets.get("write_mode").strip().lower()
MERGE_KEYS = [k.strip() for k in dbutils.widgets.get("merge_keys").split(",") if k.strip()]
PARTITIONS = [p.strip() for p in dbutils.widgets.get("partition_by").split(",") if p.strip()]

for name, value in (("temp_view", TEMP_VIEW), ("target_catalog", CATALOG),
                    ("target_schema", SCHEMA), ("target_table", TABLE)):
    if not value:
        raise ValueError(f"widget {name} is required")
if MODE == "merge" and not MERGE_KEYS:
    raise ValueError("write_mode=merge requires merge_keys")

FQN = f"`{CATALOG}`.`{SCHEMA}`.`{TABLE}`"

# COMMAND ----------

source = spark.table(f"global_temp.{TEMP_VIEW}")

if "MODIFIED_DATETIME" not in source.columns:
    raise ValueError(f"{TEMP_VIEW} has no MODIFIED_DATETIME; incremental loads need it")

spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{CATALOG}`.`{SCHEMA}`")

# COMMAND ----------

if MODE == "overwrite" or not spark.catalog.tableExists(FQN):
    writer = source.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
    if PARTITIONS:
        writer = writer.partitionBy(*PARTITIONS)
    writer.saveAsTable(FQN)
else:
    from delta.tables import DeltaTable

    condition = " AND ".join(f"t.`{k}` <=> s.`{k}`" for k in MERGE_KEYS)
    (
        DeltaTable.forName(spark, FQN).alias("t")
        .merge(source.alias("s"), condition)
        # The incremental guard: a re-run that carries an older or equal
        # MODIFIED_DATETIME must not overwrite a fresher row.
        .whenMatchedUpdateAll(condition="s.MODIFIED_DATETIME > t.MODIFIED_DATETIME")
        .whenNotMatchedInsertAll()
        .execute()
    )

# COMMAND ----------

written = spark.table(FQN)
rows = written.count()
latest = written.agg(F.max("MODIFIED_DATETIME")).collect()[0][0]
print(f"[silver-exec] {FQN}: {rows:,} rows, latest MODIFIED_DATETIME {latest}")

dbutils.notebook.exit(f"{TABLE} rows={rows}")
