# Databricks notebook source
# MAGIC %md
# MAGIC # Bronze — FAERS quarterly ASCII ingest
# MAGIC
# MAGIC Downloads one FDA FAERS quarterly ZIP, extracts the seven `$`-delimited ASCII
# MAGIC files, and lands each as a Delta table partitioned by `QUARTER`.
# MAGIC
# MAGIC Bronze is a faithful landing of the source. No deduplication, no filtering,
# MAGIC no business rules. Everything that interprets the data happens in Silver.
# MAGIC
# MAGIC | Table | Grain |
# MAGIC |---|---|
# MAGIC | `BRONZE_FAERS_DEMO` | one row per report version |
# MAGIC | `BRONZE_FAERS_DRUG` | report x drug sequence |
# MAGIC | `BRONZE_FAERS_REAC` | report x reaction PT |
# MAGIC | `BRONZE_FAERS_OUTC` | report x outcome code |
# MAGIC | `BRONZE_FAERS_INDI` | report x drug sequence x indication |
# MAGIC | `BRONZE_FAERS_THER` | report x drug sequence x therapy dates |
# MAGIC | `BRONZE_FAERS_RPSR` | report x report-source code |

# COMMAND ----------

dbutils.widgets.text("quarter", "2026q2", "FAERS quarter (yyyyqN)")
dbutils.widgets.text("target_catalog", "", "Target catalog")
dbutils.widgets.text("target_schema", "", "Target schema")
dbutils.widgets.dropdown("overwrite", "true", ["true", "false"], "Replace existing partition")
dbutils.widgets.text("staging_root", "", "Staging root for extracted ASCII files")
dbutils.widgets.text(
    "source_url_template",
    "https://fis.fda.gov/content/Exports/faers_ascii_{quarter}.zip",
    "Source URL template",
)

# COMMAND ----------

import os
import re
import shutil
import urllib.request
import zipfile
from datetime import datetime, timezone

from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, LongType, StringType, StructField, StructType

QUARTER = dbutils.widgets.get("quarter").strip().lower()
CATALOG = dbutils.widgets.get("target_catalog").strip()
SCHEMA = dbutils.widgets.get("target_schema").strip()
OVERWRITE = dbutils.widgets.get("overwrite").strip().lower() == "true"
STAGING_ROOT = dbutils.widgets.get("staging_root").strip().rstrip("/")
URL_TEMPLATE = dbutils.widgets.get("source_url_template").strip()

if not re.fullmatch(r"\d{4}q[1-4]", QUARTER):
    raise ValueError(f"quarter must look like 2026q2, got {QUARTER!r}")
for name, value in (("target_catalog", CATALOG), ("target_schema", SCHEMA),
                    ("staging_root", STAGING_ROOT)):
    if not value:
        raise ValueError(f"widget {name} is required")

SOURCE_URL = URL_TEMPLATE.format(quarter=QUARTER)
STAGING_DIR = f"{STAGING_ROOT}/{QUARTER}"
INGESTED_AT = datetime.now(timezone.utc)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Explicit schemas
# MAGIC
# MAGIC Every column is declared. FAERS adds and renames columns between quarters
# MAGIC (`GNDR_COD` became `SEX` in 2014Q3; `AUTH_NUM` and `LIT_REF` appeared in the
# MAGIC same release), so inference would silently change a column's type from one
# MAGIC quarter to the next and the change would only surface as a wrong number.

# COMMAND ----------

# Fields the FDA documents as NUM are landed as STRING on purpose. AGE and WT ship
# free text in practice; casting here would turn an unparseable value into NULL
# with nothing recording that it happened. Silver casts them and counts the losses.
DEMO_SCHEMA = StructType([
    StructField("PRIMARYID", LongType()),
    StructField("CASEID", LongType()),
    StructField("CASEVERSION", IntegerType()),
    StructField("I_F_COD", StringType()),
    StructField("EVENT_DT", StringType()),
    StructField("MFR_DT", StringType()),
    StructField("INIT_FDA_DT", StringType()),
    StructField("FDA_DT", StringType()),
    StructField("REPT_COD", StringType()),
    StructField("AUTH_NUM", StringType()),
    StructField("MFR_NUM", StringType()),
    StructField("MFR_SNDR", StringType()),
    StructField("LIT_REF", StringType()),
    StructField("AGE", StringType()),
    StructField("AGE_COD", StringType()),
    StructField("AGE_GRP", StringType()),
    StructField("SEX", StringType()),
    StructField("E_SUB", StringType()),
    StructField("WT", StringType()),
    StructField("WT_COD", StringType()),
    StructField("REPT_DT", StringType()),
    StructField("TO_MFR", StringType()),
    StructField("OCCP_COD", StringType()),
    StructField("REPORTER_COUNTRY", StringType()),
    StructField("OCCR_COUNTRY", StringType()),
])

DRUG_SCHEMA = StructType([
    StructField("PRIMARYID", LongType()),
    StructField("CASEID", LongType()),
    StructField("DRUG_SEQ", IntegerType()),
    StructField("ROLE_COD", StringType()),
    StructField("DRUGNAME", StringType()),
    StructField("PROD_AI", StringType()),
    StructField("VAL_VBM", StringType()),
    StructField("ROUTE", StringType()),
    StructField("DOSE_VBM", StringType()),
    StructField("CUM_DOSE_CHR", StringType()),
    StructField("CUM_DOSE_UNIT", StringType()),
    StructField("DECHAL", StringType()),
    StructField("RECHAL", StringType()),
    StructField("LOT_NUM", StringType()),
    StructField("EXP_DT", StringType()),
    StructField("NDA_NUM", StringType()),
    StructField("DOSE_AMT", StringType()),
    StructField("DOSE_UNIT", StringType()),
    StructField("DOSE_FORM", StringType()),
    StructField("DOSE_FREQ", StringType()),
])

REAC_SCHEMA = StructType([
    StructField("PRIMARYID", LongType()),
    StructField("CASEID", LongType()),
    StructField("PT", StringType()),
    StructField("DRUG_REC_ACT", StringType()),
])

OUTC_SCHEMA = StructType([
    StructField("PRIMARYID", LongType()),
    StructField("CASEID", LongType()),
    StructField("OUTC_COD", StringType()),
])

INDI_SCHEMA = StructType([
    StructField("PRIMARYID", LongType()),
    StructField("CASEID", LongType()),
    StructField("INDI_DRUG_SEQ", IntegerType()),
    StructField("INDI_PT", StringType()),
])

THER_SCHEMA = StructType([
    StructField("PRIMARYID", LongType()),
    StructField("CASEID", LongType()),
    StructField("DSG_DRUG_SEQ", IntegerType()),
    StructField("START_DT", StringType()),
    StructField("END_DT", StringType()),
    StructField("DUR", StringType()),
    StructField("DUR_COD", StringType()),
])

RPSR_SCHEMA = StructType([
    StructField("PRIMARYID", LongType()),
    StructField("CASEID", LongType()),
    StructField("RPSR_COD", StringType()),
])

FAERS_FILES = {
    "DEMO": DEMO_SCHEMA,
    "DRUG": DRUG_SCHEMA,
    "REAC": REAC_SCHEMA,
    "OUTC": OUTC_SCHEMA,
    "INDI": INDI_SCHEMA,
    "THER": THER_SCHEMA,
    "RPSR": RPSR_SCHEMA,
}

# Columns whose absence means the file cannot be used at all, as opposed to a
# column that a given quarter simply does not carry.
REQUIRED = {
    "DEMO": ["PRIMARYID", "CASEID", "CASEVERSION"],
    "DRUG": ["PRIMARYID", "DRUG_SEQ", "ROLE_COD"],
    "REAC": ["PRIMARYID", "PT"],
    "OUTC": ["PRIMARYID", "OUTC_COD"],
    "INDI": ["PRIMARYID", "INDI_PT"],
    "THER": ["PRIMARYID"],
    "RPSR": ["PRIMARYID"],
}

# COMMAND ----------

# MAGIC %md
# MAGIC ## Download and stage

# COMMAND ----------


def download_and_extract(url, quarter):
    """Fetch the quarterly ZIP to driver-local disk and unpack it."""
    work = f"/local_disk0/tmp/faers/{quarter}"
    zip_path = f"{work}.zip"
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work, exist_ok=True)

    print(f"[bronze] GET {url}")
    with urllib.request.urlopen(url, timeout=900) as response:
        if response.status != 200:
            raise RuntimeError(f"{url} returned HTTP {response.status}")
        with open(zip_path, "wb") as handle:
            shutil.copyfileobj(response, handle, length=1 << 22)

    size_mb = os.path.getsize(zip_path) / (1 << 20)
    print(f"[bronze] {size_mb:,.1f} MB downloaded, extracting")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(work)
    os.remove(zip_path)
    return work


def locate(work_dir, table):
    """
    Find e.g. DEMO26Q2.TXT anywhere under the extracted tree.

    The containing folder is not stable across quarters: it is usually `ASCII`,
    but the FDA has shipped `ascii` and at least one quarter misspelled as `ASII`.
    Matching on the file name instead of the folder survives all three.
    """
    pattern = re.compile(rf"^{table}\d{{2}}Q\d\.txt$", re.IGNORECASE)
    hits = []
    for root, _dirs, files in os.walk(work_dir):
        for name in files:
            if pattern.match(name):
                hits.append(os.path.join(root, name))
    if not hits:
        raise FileNotFoundError(f"no {table} file under {work_dir}")
    if len(hits) > 1:
        raise RuntimeError(f"ambiguous {table} files: {hits}")
    return hits[0]


def stage(work_dir, staging_dir):
    """Copy the ASCII files to distributed storage so executors can read them."""
    dbutils.fs.rm(staging_dir, recurse=True)
    dbutils.fs.mkdirs(staging_dir)
    staged = {}
    for table in FAERS_FILES:
        local = locate(work_dir, table)
        target = f"{staging_dir}/{table}.txt"
        dbutils.fs.cp(f"file:{local}", target)
        staged[table] = target
    return staged


# COMMAND ----------

# MAGIC %md
# MAGIC ## Read
# MAGIC
# MAGIC The declared schema is applied **by column name**, not by position. Spark's
# MAGIC `schema=` option on a headed CSV maps positionally and skips the header, so a
# MAGIC quarter that inserts a column part-way along the row would shift every value
# MAGIC after it into the wrong field without raising anything. Reading the header as
# MAGIC strings and then projecting named columns makes a layout change either a
# MAGIC logged NULL column or a hard failure.

# COMMAND ----------


def read_faers(path, table, schema):
    raw = (
        spark.read
        .option("sep", "$")
        .option("header", True)
        .option("inferSchema", False)
        .option("encoding", "ISO-8859-1")
        # A NUL disables these rather than reassigning them. FAERS is unquoted,
        # so the default `"` lets one stray double quote in a free-text field
        # swallow every line after it. The default escape is a backslash, and
        # PROD_AI uses backslash as its own ingredient separator
        # ("AMLODIPINE BESYLATE\VALSARTAN") -- left on, it consumes the character
        # after it and silently renames the drug.
        .option("quote", "\u0000")
        .option("escape", "\u0000")
        .option("mode", "PERMISSIVE")
        .csv(path)
    )

    present = {c.strip().upper(): c for c in raw.columns}
    missing = [f.name for f in schema.fields if f.name not in present]
    blocking = [c for c in REQUIRED[table] if c in missing]
    if blocking:
        raise RuntimeError(f"{table}: required columns absent from this quarter: {blocking}")
    if missing:
        print(f"[bronze] {table}: columns absent this quarter, landed as NULL: {missing}")

    unexpected = sorted(set(present) - {f.name for f in schema.fields})
    if unexpected:
        print(f"[bronze] {table}: columns not in the declared schema, dropped: {unexpected}")

    projection = []
    for field in schema.fields:
        source = present.get(field.name)
        if source is None:
            projection.append(F.lit(None).cast(field.dataType).alias(field.name))
        else:
            projection.append(F.col(f"`{source}`").cast(field.dataType).alias(field.name))
    return raw.select(*projection)


def add_audit(df, source_file):
    """
    FAERS publishes a full quarterly snapshot with no row-level change stamp, so
    the ingest instant is the only honest MODIFIED_DATETIME. Downstream
    GREATEST() therefore tracks when we learned a fact, not when it changed.
    """
    return (
        df
        .withColumn("SOURCE_FILE", F.lit(source_file))
        .withColumn("QUARTER", F.lit(QUARTER))
        .withColumn("INGESTED_AT", F.lit(INGESTED_AT).cast("timestamp"))
        .withColumn("MODIFIED_DATETIME", F.lit(INGESTED_AT).cast("timestamp"))
    )


# COMMAND ----------

# MAGIC %md
# MAGIC ## Write

# COMMAND ----------


def partition_loaded(fqn, quarter):
    if not spark.catalog.tableExists(fqn):
        return False
    return spark.table(fqn).where(F.col("QUARTER") == quarter).limit(1).count() > 0


def write_bronze(df, fqn, quarter):
    """
    Re-running a quarter replaces that quarter's partition. `replaceWhere` makes
    the overwrite atomic and scoped, so a rerun cannot append a second copy and
    cannot destroy the other quarters.
    """
    writer = df.write.format("delta").mode("overwrite").partitionBy("QUARTER")
    if spark.catalog.tableExists(fqn):
        writer = writer.option("replaceWhere", f"QUARTER = '{quarter}'")
    else:
        writer = writer.option("overwriteSchema", "true")
    writer.saveAsTable(fqn)


# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{CATALOG}`.`{SCHEMA}`")

pending = []
for table in FAERS_FILES:
    fqn = f"`{CATALOG}`.`{SCHEMA}`.BRONZE_FAERS_{table}"
    if partition_loaded(fqn, QUARTER) and not OVERWRITE:
        print(f"[bronze] {table}: {QUARTER} already loaded and overwrite=false, skipping")
        continue
    pending.append(table)

if not pending:
    dbutils.notebook.exit(f"{QUARTER} already loaded; nothing to do")

# COMMAND ----------

work_dir = download_and_extract(SOURCE_URL, QUARTER)
staged_paths = stage(work_dir, STAGING_DIR)
shutil.rmtree(work_dir, ignore_errors=True)

# COMMAND ----------

row_counts = {}
for table in pending:
    fqn = f"`{CATALOG}`.`{SCHEMA}`.BRONZE_FAERS_{table}"
    df = add_audit(read_faers(staged_paths[table], table, FAERS_FILES[table]),
                   f"{table}.txt")
    write_bronze(df, fqn, QUARTER)
    row_counts[table] = spark.table(fqn).where(F.col("QUARTER") == QUARTER).count()
    print(f"[bronze] BRONZE_FAERS_{table}: {row_counts[table]:,} rows for {QUARTER}")

# COMMAND ----------

# A quarter with no DEMO rows means the download or the parse failed silently.
# Failing here is cheaper than discovering it as a missing stratum in Gold.
if row_counts.get("DEMO", 0) == 0:
    raise RuntimeError(f"BRONZE_FAERS_DEMO has no rows for {QUARTER}")

dbutils.notebook.exit(
    "|".join(f"{table}={count}" for table, count in sorted(row_counts.items()))
)
