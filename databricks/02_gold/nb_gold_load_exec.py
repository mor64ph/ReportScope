# Databricks notebook source
# MAGIC %md
# MAGIC # Gold exec — generic Global Temp View to Delta loader
# MAGIC
# MAGIC Writes any `TEMP_VIEW_<NAME>` registered by a Gold transform notebook, and
# MAGIC enforces the SOP's no-NULL rule at the moment of the write.
# MAGIC
# MAGIC ## The no-NULL rule is enforced here, and so is its exception
# MAGIC
# MAGIC The SOP requires Gold to carry no NULLs. That is correct for descriptive
# MAGIC columns and wrong for statistical measures, where zero is a real reading:
# MAGIC `IC025 = 0` is exactly the signal threshold, and `ROR = 0` is arithmetically
# MAGIC impossible, so defaulting either one fabricates a measurement.
# MAGIC
# MAGIC Rather than silently allowing NULLs in some Gold tables, a transform notebook
# MAGIC must **name** the columns it is claiming the exception for, via
# MAGIC `null_permitted_columns`. Every other column is checked and the load fails if
# MAGIC any NULL is found. The exception is therefore declared, listed in the job
# MAGIC definition, and visible in a run log — see `README.md`, "Documented SOP
# MAGIC deviation".

# COMMAND ----------

dbutils.widgets.text("temp_view", "", "Global temp view name (without global_temp.)")
dbutils.widgets.text("target_catalog", "", "Target catalog")
dbutils.widgets.text("target_schema", "", "Target schema")
dbutils.widgets.text("target_table", "", "Target table name")
dbutils.widgets.dropdown("table_type", "dim", ["dim", "fact"], "Gold table type")
dbutils.widgets.dropdown("write_mode", "overwrite", ["overwrite", "merge"], "Write mode")
dbutils.widgets.text("merge_keys", "", "Comma-separated merge keys (write_mode=merge)")
dbutils.widgets.text("partition_by", "", "Comma-separated partition columns")
dbutils.widgets.text("null_permitted_columns", "", "Columns exempted from the no-NULL rule")

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import BooleanType, DateType, NumericType, StringType, TimestampType

TEMP_VIEW = dbutils.widgets.get("temp_view").strip()
CATALOG = dbutils.widgets.get("target_catalog").strip()
SCHEMA = dbutils.widgets.get("target_schema").strip()
TABLE = dbutils.widgets.get("target_table").strip()
TABLE_TYPE = dbutils.widgets.get("table_type").strip().lower()
MODE = dbutils.widgets.get("write_mode").strip().lower()
MERGE_KEYS = [k.strip() for k in dbutils.widgets.get("merge_keys").split(",") if k.strip()]
PARTITIONS = [p.strip() for p in dbutils.widgets.get("partition_by").split(",") if p.strip()]
NULL_OK = {
    c.strip().upper()
    for c in dbutils.widgets.get("null_permitted_columns").split(",")
    if c.strip()
}

for name, value in (("temp_view", TEMP_VIEW), ("target_catalog", CATALOG),
                    ("target_schema", SCHEMA), ("target_table", TABLE)):
    if not value:
        raise ValueError(f"widget {name} is required")
if MODE == "merge" and not MERGE_KEYS:
    raise ValueError("write_mode=merge requires merge_keys")
if TABLE_TYPE == "dim" and NULL_OK:
    raise ValueError("dimensions carry no measures and get no NULL exception")

FQN = f"`{CATALOG}`.`{SCHEMA}`.`{TABLE}`"

# COMMAND ----------

source = spark.table(f"global_temp.{TEMP_VIEW}")

if "MODIFIED_DATETIME" not in source.columns:
    raise ValueError(f"{TEMP_VIEW} has no MODIFIED_DATETIME; incremental loads need it")

unknown = NULL_OK - {c.upper() for c in source.columns}
if unknown:
    raise ValueError(f"null_permitted_columns names columns not in {TEMP_VIEW}: {sorted(unknown)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Defaults for the columns the rule does apply to

# COMMAND ----------

STRING_DEFAULT = "NOT DEFINED"
NUMERIC_DEFAULT = 0
DATE_DEFAULT = "1900-01-01"

filled = source
for field in source.schema.fields:
    if field.name.upper() in NULL_OK or field.name == "MODIFIED_DATETIME":
        continue
    if isinstance(field.dataType, StringType):
        default = F.lit(STRING_DEFAULT)
    elif isinstance(field.dataType, NumericType):
        default = F.lit(NUMERIC_DEFAULT).cast(field.dataType)
    elif isinstance(field.dataType, (DateType, TimestampType)):
        default = F.lit(DATE_DEFAULT).cast(field.dataType)
    elif isinstance(field.dataType, BooleanType):
        default = F.lit(False)
    else:
        continue
    filled = filled.withColumn(field.name, F.coalesce(F.col(field.name), default))

# COMMAND ----------

# The default-fill above cannot reach a complex type, and MODIFIED_DATETIME must
# never be defaulted because a fabricated timestamp breaks the incremental
# watermark. Anything still NULL outside the declared exception stops the load.
checked = [c for c in filled.columns if c.upper() not in NULL_OK]
if checked:
    counts = filled.agg(*[
        F.sum(F.col(c).isNull().cast("int")).alias(c) for c in checked
    ]).collect()[0].asDict()
    offenders = {c: int(n) for c, n in counts.items() if n}
    if offenders:
        raise ValueError(
            f"{TEMP_VIEW}: NULLs in columns not covered by the declared exception: "
            f"{offenders}"
        )

if NULL_OK:
    measured = filled.agg(*[
        F.sum(F.col(c).isNull().cast("int")).alias(c)
        for c in filled.columns if c.upper() in NULL_OK
    ]).collect()[0].asDict()
    print(f"[gold-exec] declared NULL exception in effect for {sorted(NULL_OK)}")
    print(f"[gold-exec] unmeasured values per exempted column: "
          f"{ {c: int(n) for c, n in measured.items()} }")

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{CATALOG}`.`{SCHEMA}`")

if MODE == "overwrite" or not spark.catalog.tableExists(FQN):
    writer = filled.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
    if PARTITIONS:
        writer = writer.partitionBy(*PARTITIONS)
    writer.saveAsTable(FQN)
else:
    from delta.tables import DeltaTable

    condition = " AND ".join(f"t.`{k}` <=> s.`{k}`" for k in MERGE_KEYS)
    (
        DeltaTable.forName(spark, FQN).alias("t")
        .merge(filled.alias("s"), condition)
        .whenMatchedUpdateAll(condition="s.MODIFIED_DATETIME > t.MODIFIED_DATETIME")
        .whenNotMatchedInsertAll()
        .execute()
    )

# COMMAND ----------

written = spark.table(FQN)
rows = written.count()
latest = written.agg(F.max("MODIFIED_DATETIME")).collect()[0][0]
print(f"[gold-exec] {FQN}: {rows:,} rows, latest MODIFIED_DATETIME {latest}")

dbutils.notebook.exit(f"{TABLE} rows={rows}")
