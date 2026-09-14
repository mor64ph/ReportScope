# Databricks notebook source
# MAGIC %md
# MAGIC # Silver — `AGT_FAERS_REPORT`
# MAGIC
# MAGIC One row per de-duplicated FAERS report, with age, sex, country and reporter
# MAGIC type normalised.
# MAGIC
# MAGIC ## Why this is a Silver table and not folded into Gold
# MAGIC
# MAGIC The SOP builds Silver only where the result is reused across several Gold
# MAGIC tables. The de-duplicated report set is consumed by `FACT_SIGNAL`,
# MAGIC `FACT_SIGNAL_STRAT` and `FACT_DRUG_PAIR`, and its age/sex columns are the
# MAGIC stratification keys of `FACT_SIGNAL_STRAT`. Rebuilding the survivor rule in
# MAGIC three Gold notebooks would let the report universe drift between two facts
# MAGIC that are meant to reconcile — the pooled and the stratified counts must add
# MAGIC up, and they only do if both start from the same rows.
# MAGIC
# MAGIC Emits `global_temp.TEMP_VIEW_AGT_FAERS_REPORT`. The physical table is written
# MAGIC by `nb_silver_agt_load_exec`.

# COMMAND ----------

dbutils.widgets.text("source_catalog", "", "Bronze catalog")
dbutils.widgets.text("source_schema", "", "Bronze schema")
dbutils.widgets.text("max_plausible_age", "120", "Ages above this are treated as unknown")

# COMMAND ----------

from pyspark.sql import Window
from pyspark.sql import functions as F

SRC_CATALOG = dbutils.widgets.get("source_catalog").strip()
SRC_SCHEMA = dbutils.widgets.get("source_schema").strip()
MAX_AGE = float(dbutils.widgets.get("max_plausible_age").strip())

for name, value in (("source_catalog", SRC_CATALOG), ("source_schema", SRC_SCHEMA)):
    if not value:
        raise ValueError(f"widget {name} is required")

BRONZE = f"`{SRC_CATALOG}`.`{SRC_SCHEMA}`"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Deduplication
# MAGIC
# MAGIC A FAERS case is versioned. One `CASEID` carries a `PRIMARYID` per version,
# MAGIC and every version is shipped again in every quarterly file that touches it,
# MAGIC so a multi-quarter load contains the same case many times over. Counting
# MAGIC those as separate reports inflates cell `a` for exactly the drugs that
# MAGIC attract follow-up reporting, which is the drugs under active scrutiny.
# MAGIC
# MAGIC Survivor rule: highest `CASEVERSION` per `CASEID`; ties broken on the latest
# MAGIC `FDA_DT`, then the latest quarter, then the highest `PRIMARYID`. Version
# MAGIC leads date because a later quarter can re-ship an older version of a case.
# MAGIC
# MAGIC There is deliberately no quarter parameter. The window has to see every
# MAGIC loaded quarter: scoped to one, it would re-admit a case that a later
# MAGIC quarter superseded, and the table would carry two versions of it.

# COMMAND ----------

demo = spark.table(f"{BRONZE}.BRONZE_FAERS_DEMO")
outc = spark.table(f"{BRONZE}.BRONZE_FAERS_OUTC")

survivor = Window.partitionBy("CASEID").orderBy(
    F.col("CASEVERSION").desc_nulls_last(),
    F.col("FDA_DT").desc_nulls_last(),
    F.col("QUARTER").desc_nulls_last(),
    F.col("PRIMARYID").desc_nulls_last(),
)

deduped = (
    demo
    .where(F.col("PRIMARYID").isNotNull() & F.col("CASEID").isNotNull())
    .withColumn("_RN", F.row_number().over(survivor))
    .where(F.col("_RN") == 1)
    .drop("_RN")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Normalisation

# COMMAND ----------

# FAERS dates are yyyymmdd, but partial dates (yyyy, yyyymm) are legal and common.
# A partial date parsed as a full one lands on 1 January and manufactures a
# precision the source never had, so only complete dates are converted.
def faers_date(column):
    digits = F.regexp_replace(F.col(column), r"[^0-9]", "")
    return F.when(F.length(digits) == 8, F.to_date(digits, "yyyyMMdd")).otherwise(F.lit(None))


# AGE_COD is the unit of the AGE field. FAERS states years when the code is
# absent, which is the overwhelmingly common case.
AGE_DIVISOR = {"DEC": 0.1, "YR": 1.0, "MON": 12.0, "WK": 52.0, "DY": 365.0, "HR": 8760.0}

age_numeric = F.col("AGE").cast("double")
age_unit = F.upper(F.trim(F.col("AGE_COD")))

age_expr = F.lit(None).cast("double")
for code, divisor in AGE_DIVISOR.items():
    age_expr = F.when(age_unit == code, age_numeric / F.lit(divisor)).otherwise(age_expr)
age_expr = F.when(age_unit.isNull() | (age_unit == ""), age_numeric).otherwise(age_expr)

# FAERS carries ages of 20,000 years and similar keying errors. Left in, they land
# in the 75+ band and quietly bias every stratified estimate for that stratum.
age_years = F.when((age_expr >= 0) & (age_expr <= F.lit(MAX_AGE)), age_expr)

age_band = (
    F.when(age_years.isNull(), F.lit("UNKNOWN"))
    .when(age_years < 18, F.lit("0-17"))
    .when(age_years < 45, F.lit("18-44"))
    .when(age_years < 65, F.lit("45-64"))
    .when(age_years < 75, F.lit("65-74"))
    .otherwise(F.lit("75+"))
)

sex_raw = F.upper(F.trim(F.col("SEX")))
sex = (
    F.when(sex_raw == "M", F.lit("M"))
    .when(sex_raw == "F", F.lit("F"))
    .otherwise(F.lit("UNKNOWN"))
)

# Reporter type is a bias control, not decoration: LW is the lawyer-sourced
# channel, and litigation-shaped reporting is the documented way a withdrawn
# drug's headline reaction gets out-scored by an unrelated one.
OCCP = {
    "MD": "PHYSICIAN",
    "PH": "PHARMACIST",
    "OT": "OTHER HEALTH PROFESSIONAL",
    "LW": "LAWYER",
    "CN": "CONSUMER",
}
occp_raw = F.upper(F.trim(F.col("OCCP_COD")))
reporter_type = F.lit("UNKNOWN")
for code, label in OCCP.items():
    reporter_type = F.when(occp_raw == code, F.lit(label)).otherwise(reporter_type)

weight_kg = (
    F.when(F.upper(F.trim(F.col("WT_COD"))) == "LBS", F.col("WT").cast("double") * 0.45359237)
    .when(F.upper(F.trim(F.col("WT_COD"))) == "GMS", F.col("WT").cast("double") / 1000.0)
    .otherwise(F.col("WT").cast("double"))
)

# COMMAND ----------

# Outcome codes are report-level, so they collapse onto the report grain here
# rather than being re-derived by every consumer.
SERIOUS_CODES = ["DE", "LT", "HO", "DS", "CA", "RI"]

outcomes = (
    outc
    .groupBy("PRIMARYID")
    .agg(
        F.max(F.when(F.upper(F.trim(F.col("OUTC_COD"))) == "DE", True).otherwise(False)).alias("DEATH_FLAG"),
        F.max(F.when(F.upper(F.trim(F.col("OUTC_COD"))).isin(SERIOUS_CODES), True).otherwise(False)).alias("SERIOUS_FLAG"),
        F.countDistinct("OUTC_COD").alias("N_OUTCOMES"),
        F.max("MODIFIED_DATETIME").alias("OUTC_MODIFIED_DATETIME"),
    )
)

# COMMAND ----------

report = (
    deduped
    .join(outcomes, on="PRIMARYID", how="left")
    .select(
        F.col("PRIMARYID").cast("bigint").alias("PRIMARYID"),
        F.col("CASEID").cast("bigint").alias("CASEID"),
        F.col("CASEVERSION").cast("int").alias("CASEVERSION"),
        F.upper(F.trim(F.col("I_F_COD"))).alias("INITIAL_OR_FOLLOWUP"),
        faers_date("FDA_DT").alias("FDA_DT"),
        faers_date("EVENT_DT").alias("EVENT_DT"),
        faers_date("INIT_FDA_DT").alias("INIT_FDA_DT"),
        F.upper(F.trim(F.col("REPT_COD"))).alias("REPORT_TYPE"),
        age_years.cast("decimal(32,3)").alias("AGE_YEARS"),
        age_band.alias("AGE_BAND"),
        sex.alias("SEX"),
        F.upper(F.trim(F.col("OCCR_COUNTRY"))).alias("OCCURRENCE_COUNTRY"),
        F.upper(F.trim(F.col("REPORTER_COUNTRY"))).alias("REPORTER_COUNTRY"),
        occp_raw.alias("OCCP_COD"),
        reporter_type.alias("REPORTER_TYPE"),
        weight_kg.cast("decimal(32,3)").alias("WEIGHT_KG"),
        F.coalesce(F.col("DEATH_FLAG"), F.lit(False)).alias("DEATH_FLAG"),
        F.coalesce(F.col("SERIOUS_FLAG"), F.lit(False)).alias("SERIOUS_FLAG"),
        F.coalesce(F.col("N_OUTCOMES"), F.lit(0)).cast("int").alias("N_OUTCOMES"),
        F.col("QUARTER").alias("SOURCE_QUARTER"),
        F.greatest(
            F.col("MODIFIED_DATETIME"),
            F.coalesce(F.col("OUTC_MODIFIED_DATETIME"), F.col("MODIFIED_DATETIME")),
        ).alias("MODIFIED_DATETIME"),
    )
)

# COMMAND ----------

report.createOrReplaceGlobalTempView("TEMP_VIEW_AGT_FAERS_REPORT")

raw_rows = demo.count()
kept_rows = spark.table("global_temp.TEMP_VIEW_AGT_FAERS_REPORT").count()
age_known = spark.table("global_temp.TEMP_VIEW_AGT_FAERS_REPORT").where(
    F.col("AGE_BAND") != "UNKNOWN"
).count()

print(f"[silver] report versions in Bronze : {raw_rows:,}")
print(f"[silver] de-duplicated reports     : {kept_rows:,} "
      f"({100.0 * (raw_rows - kept_rows) / max(raw_rows, 1):.1f}% removed as superseded)")
print(f"[silver] usable age                : {age_known:,} "
      f"({100.0 * age_known / max(kept_rows, 1):.1f}%)")

dbutils.notebook.exit(f"TEMP_VIEW_AGT_FAERS_REPORT rows={kept_rows}")
