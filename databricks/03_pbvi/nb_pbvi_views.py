# Databricks notebook source
# MAGIC %md
# MAGIC # PBVI — Power BI consumption views
# MAGIC
# MAGIC Views only. No physical tables, no transformation beyond renaming: anything
# MAGIC that changes a number belongs in Gold, where it is tested, not in the layer
# MAGIC a report reads.
# MAGIC
# MAGIC The fact views expose `Drug Key` and `Reaction Key` rather than the drug and
# MAGIC reaction names. Flattening the dimension attributes into the fact view would
# MAGIC be convenient once and wrong afterwards: the model would lose its star shape,
# MAGIC a filter on drug class would no longer propagate, and the fact would grow a
# MAGIC second copy of every attribute to keep in step. Power BI relates the views on
# MAGIC those keys.

# COMMAND ----------

dbutils.widgets.text("gold_catalog", "", "Gold catalog")
dbutils.widgets.text("gold_schema", "", "Gold schema")
dbutils.widgets.text("pbvi_catalog", "", "PBVI catalog")
dbutils.widgets.text("pbvi_schema", "", "PBVI schema")

# COMMAND ----------

GOLD_CATALOG = dbutils.widgets.get("gold_catalog").strip()
GOLD_SCHEMA = dbutils.widgets.get("gold_schema").strip()
PBVI_CATALOG = dbutils.widgets.get("pbvi_catalog").strip()
PBVI_SCHEMA = dbutils.widgets.get("pbvi_schema").strip()

for name, value in (("gold_catalog", GOLD_CATALOG), ("gold_schema", GOLD_SCHEMA),
                    ("pbvi_catalog", PBVI_CATALOG), ("pbvi_schema", PBVI_SCHEMA)):
    if not value:
        raise ValueError(f"widget {name} is required")

GOLD = f"`{GOLD_CATALOG}`.`{GOLD_SCHEMA}`"
PBVI = f"`{PBVI_CATALOG}`.`{PBVI_SCHEMA}`"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{PBVI_CATALOG}`.`{PBVI_SCHEMA}`")

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW {PBVI}.vw_dim_drug AS
SELECT
    DRUG_LHID          AS `Drug Key`,
    DRUG_NAME          AS `Drug Name`,
    DRUG_CLASS         AS `Drug Class`,
    THERAPEUTIC_AREA   AS `Therapeutic Area`,
    IS_WITHDRAWN       AS `Is Withdrawn`,
    MODIFIED_DATETIME  AS `Modified Datetime`
FROM {GOLD}.DIM_DRUG
""")

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW {PBVI}.vw_dim_reaction AS
SELECT
    REACTION_LHID      AS `Reaction Key`,
    REACTION_PT        AS `Reaction Preferred Term`,
    IS_DME             AS `Is Designated Medical Event`,
    SOC_GROUP          AS `System Organ Class`,
    MODIFIED_DATETIME  AS `Modified Datetime`
FROM {GOLD}.DIM_REACTION
""")

# COMMAND ----------

# `Diagnosed` travels with the measures on purpose. A NULL measure rendered as a
# blank cell in a report is indistinguishable from a zero the reader skimmed
# past, and the two mean opposite things here.
spark.sql(f"""
CREATE OR REPLACE VIEW {PBVI}.vw_fact_signal AS
SELECT
    DRUG_LHID          AS `Drug Key`,
    REACTION_LHID      AS `Reaction Key`,
    A                  AS `Reports With Drug And Reaction`,
    B                  AS `Reports With Drug Only`,
    C                  AS `Reports With Reaction Only`,
    D                  AS `Reports With Neither`,
    N_TOTAL            AS `Total Reports`,
    ROR                AS `Reporting Odds Ratio`,
    ROR_LOWER          AS `Reporting Odds Ratio Lower`,
    ROR_UPPER          AS `Reporting Odds Ratio Upper`,
    PRR                AS `Proportional Reporting Ratio`,
    CHI2               AS `Chi Squared`,
    IC                 AS `Information Component`,
    IC025              AS `Information Component Lower`,
    TIER               AS `Signal Tier`,
    DIAGNOSED          AS `Diagnosed`,
    SNAPSHOT_DATE      AS `Snapshot Date`,
    MODIFIED_DATETIME  AS `Modified Datetime`
FROM {GOLD}.FACT_SIGNAL
""")

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW {PBVI}.vw_fact_signal_strat AS
SELECT
    DRUG_LHID          AS `Drug Key`,
    REACTION_LHID      AS `Reaction Key`,
    AGE_BAND           AS `Age Band`,
    SEX                AS `Sex`,
    A                  AS `Reports With Drug And Reaction`,
    B                  AS `Reports With Drug Only`,
    C                  AS `Reports With Reaction Only`,
    D                  AS `Reports With Neither`,
    N_TOTAL            AS `Stratum Reports`,
    ROR                AS `Reporting Odds Ratio`,
    ROR_LOWER          AS `Reporting Odds Ratio Lower`,
    ROR_UPPER          AS `Reporting Odds Ratio Upper`,
    PRR                AS `Proportional Reporting Ratio`,
    CHI2               AS `Chi Squared`,
    IC                 AS `Information Component`,
    IC025              AS `Information Component Lower`,
    TIER               AS `Signal Tier`,
    DIAGNOSED          AS `Diagnosed`,
    SNAPSHOT_DATE      AS `Snapshot Date`,
    MODIFIED_DATETIME  AS `Modified Datetime`
FROM {GOLD}.FACT_SIGNAL_STRAT
""")

# COMMAND ----------

created = [
    "vw_dim_drug",
    "vw_dim_reaction",
    "vw_fact_signal",
    "vw_fact_signal_strat",
]
for view in created:
    print(f"[pbvi] {PBVI}.{view}: {spark.table(f'{PBVI}.{view}').count():,} rows")

dbutils.notebook.exit("|".join(created))
