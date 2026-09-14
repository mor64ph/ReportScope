# reportscope — FAERS quarterly medallion pipeline

A Databricks medallion pipeline over the **FDA FAERS quarterly ASCII files**,
producing the Gold tables the pharmacovigilance web application reads.

This exists alongside the working openFDA REST pipeline in `src/`, which scores
33,852 pairs across 361 drugs. That path is aggregate-only: the API answers "how
many reports", never "which reports". Four things follow from that, and all four
are the reason this pipeline exists.

| Gap the API cannot close | Closed by | How |
|---|---|---|
| **Record-level drug co-occurrence** — interaction analysis needs the reports naming both drugs, not just the count | `02_gold/nb_gold_fact_drug_pair` | Self-join of suspect drugs within each report; both an additive and a multiplicative independence baseline |
| **Age and sex stratification** — a pooled ratio can reverse inside every subgroup it pools, and Simpson's paradox is currently unguarded | `01_silver/nb_silver_agt_faers_report` + `02_gold/nb_gold_fact_signal_strat` | Age normalised to years from `AGE_COD`, banded; every measure recomputed inside age band x sex with its own `N` and its own marginals |
| **Deduplication** — one FAERS case ships once per version, and again in every quarter that touches it | `01_silver/nb_silver_agt_faers_report` | Highest `CASEVERSION` per `CASEID`, ties broken on latest `FDA_DT` then latest quarter |
| **`drugcharacterization` filtering** — a report lists up to 40 co-medications and the API matches on any of them, so metformin's reactions get attributed to whatever else the patient took | `01_silver/nb_silver_agt_faers_drug_reac` + every Gold fact | `ROLE_COD` mapped to the numeric characterization, facts filtered to suspect (1) |

---

## Architecture

```
Applications              FDA quarterly ZIPs, fis.fda.gov
      |
Bronze      BRONZE_FAERS_DEMO / _DRUG / _REAC / _OUTC / _INDI / _THER / _RPSR
      |     partitioned by QUARTER, explicit schemas, no business rules
Silver      AGT_FAERS_REPORT            one row per de-duplicated report
      |     AGT_FAERS_DRUG_REAC         report x drug x reaction
Gold        DIM_DRUG  DIM_REACTION
      |     FACT_SIGNAL  FACT_SIGNAL_STRAT  FACT_DRUG_PAIR
PBVI        vw_dim_drug  vw_dim_reaction  vw_fact_signal  vw_fact_signal_strat
      |     views only
Power BI

Export      FACT_SIGNAL + dims -> data/results/scored_pairs.parquet -> Flask app
```

Dependency rules, per the org SOP: Silver reads Bronze only, Gold reads Bronze
and Silver, PBVI reads Gold only. The export notebook is not a layer; it is a
publishing step that reads Gold.

### Why there are two Silver tables

The SOP builds Silver only where the output is reused across several Gold
tables. Both qualify:

- `AGT_FAERS_REPORT` — consumed by `FACT_SIGNAL_STRAT`, and its survivor rule
  defines the report universe that `FACT_SIGNAL` and `FACT_SIGNAL_STRAT` must
  reconcile against. Pooled and stratified counts only add up if both start from
  the same rows.
- `AGT_FAERS_DRUG_REAC` — consumed by all three facts and both dimensions. It
  also owns drug-name resolution, and a dimension built on one resolution rule
  with facts built on another would join to nothing without failing.

`nb_silver_agt_faers_drug_reac` re-derives the case-version survivor rule from
Bronze rather than reading `AGT_FAERS_REPORT`, because the SOP forbids Silver
reading Silver. **The two notebooks must be changed together.** If the rules
diverge, the report universes diverge and nothing fails loudly.

### Files

```
databricks/
  00_bronze/nb_bronze_faers_ingest.py         download, extract, land 7 tables
  01_silver/nb_silver_agt_faers_report.py     dedup + normalise -> TEMP_VIEW
  01_silver/nb_silver_agt_faers_drug_reac.py  drug x reaction grain -> TEMP_VIEW
  01_silver/nb_silver_agt_load_exec.py        generic TEMP_VIEW -> Delta
  02_gold/nb_gold_dim_drug.py                 DIM_DRUG -> TEMP_VIEW
  02_gold/nb_gold_dim_reaction.py             DIM_REACTION -> TEMP_VIEW
  02_gold/nb_gold_fact_signal.py              pooled measures -> TEMP_VIEW
  02_gold/nb_gold_fact_signal_strat.py        age x sex measures -> TEMP_VIEW
  02_gold/nb_gold_fact_drug_pair.py           co-occurrence -> TEMP_VIEW
  02_gold/nb_gold_load_exec.py                generic TEMP_VIEW -> Delta, no-NULL gate
  03_pbvi/nb_pbvi_views.py                    four Power BI views
  04_export/nb_export_to_app.py               single-file parquet for the Flask app
  jobs/reportscope_quarterly_job.json            Jobs API 2.1 definition
  tests/test_statistics.py                    pytest, no Spark required
```

Every transform notebook ends by registering `global_temp.TEMP_VIEW_<NAME>`; a
generic exec notebook writes the physical Delta table. Global temp views live in
the Spark application, not the notebook session, so **every task must run on the
same job cluster** and `max_concurrent_runs` must stay at 1. Both are set in the
job JSON and asserted by `tests/test_statistics.py`.

---

## Documented SOP deviation — NULLs in `FACT_SIGNAL` measure columns

> **Raise this with the SOP owner.** It is a deliberate, declared exception, not
> an oversight, and the pipeline fails the load if anyone quietly reverts it.

The SOP requires Gold to carry no NULLs, with defaults String `NOT DEFINED`,
Numeric `0`, Date `1900-01-01`. **That rule is applied to every descriptive and
dimension column here and deliberately not applied to the statistical measures**
in `FACT_SIGNAL`, `FACT_SIGNAL_STRAT` and `FACT_DRUG_PAIR`.

The rule assumes zero is a safe marker for "missing". For these columns it is
not — zero is a real reading, and in some cases the most consequential one:

| Column | Why 0 is not "missing" |
|---|---|
| `IC025` | `0` is **exactly the signal threshold**. Everything above it is reported more than expected; everything at or below it is not. A defaulted 0 lands a never-measured pair precisely on the decision boundary. |
| `ROR`, `ROR_LOWER`, `ROR_UPPER` | `ROR = (a*d)/(b*c)` cannot produce 0 for any table with `a > 0`. Writing 0 states a measurement that is arithmetically impossible. |
| `PRR`, `CHI2`, `IC` | Same: `IC` is a log ratio, so 0 means independence — a strong claim, not an absence of one. |
| `ACTIVE_COMPARATOR_ROR` (openFDA path) | Legitimately absent for a drug with no comparator class. 0 would say the comparator analysis collapsed the signal, which is the opposite conclusion. |
| `DIAGNOSED` | `false` must stay distinguishable from "never assessed". |

Defaulting these would silently convert *"we did not measure this"* into *"we
measured zero"* — the precise failure mode the whole project exists to guard
against. The application already renders assessed and unassessed rows
differently for the same reason.

### How the exception is enforced rather than assumed

`nb_gold_load_exec` applies the SOP defaults to every column **except** those a
task names in its `null_permitted_columns` widget, and then **fails the load** if
any NULL remains in an unnamed column. So:

- the exception is declared per table, in the job JSON, by column name;
- it is visible in every run log, which prints how many values were left
  unmeasured in each exempted column;
- dimensions are rejected outright if they try to claim it
  (`table_type=dim` with a non-empty exception list raises);
- `tests/test_statistics.py::test_measure_columns_are_declared_null_permitted_in_the_job`
  fails if the list is emptied.

Every other Gold column obeys the SOP: `NOT DEFINED` for unmapped drug classes,
therapeutic areas and SOC groups; a `-1` unknown member in each dimension so no
fact carries a NULL foreign key.

**Related type note.** The SOP's `DECIMAL(32,3)` rule for amount and quantity
columns is applied to `AGE_YEARS`, `WEIGHT_KG`, `EXPECTED_ADDITIVE` and
`EXPECTED_MULTIPLICATIVE`, which are quantities. Ratios and log-scale statistics
(`ROR`, `IC`, `IC025`, `OMEGA`) stay `DOUBLE`: they are not amounts, and
quantising `IC025` at three decimals would round values onto the threshold that
decides the tier.

---

## The statistics

Reproduced exactly from the validated `src/score.py`. The anchor is **statins x
rhabdomyolysis**: `a=8820, b=426752, c=32257, d=20224861` must give
**ROR 12.96 [12.65–13.27]**. `tests/test_statistics.py` pins it.

```
ROR    = (a*d) / (b*c)
SE     = sqrt(1/a + 1/b + 1/c + 1/d)
CI     = exp(ln(ROR) +/- 1.96*SE)
PRR    = (a/(a+b)) / (c/(c+d))
chi2   = (ad-bc)^2 * N / ((a+b)(c+d)(a+c)(b+d))
IC     = log2( (a*N) / ((a+b)*(a+c)) )
var_IC = (1 - a/(a+b))/(a*ln2) + (1 - (a+c)/N)/((a+c)*ln2)
IC025  = IC - 1.96*sqrt(var_IC)
TIER   = IC025 > 2 STRONG | > 1 MODERATE | > 0 WEAK | else NONE; NONE when a < 3
```

### The 2x2 is counted at report level

Every cell is `countDistinct(PRIMARYID)`. The unit of analysis is the report,
never the flattened row. A report with 40 drugs and 47 reactions expands to 1,880
rows in Silver; counting rows puts 47 into that drug's marginal instead of 1,
inflating cell `b` by each report's reaction count and deflating every ROR by a
factor that varies per drug. Nothing about the output would look wrong.

`min_a` filters rows **after** the marginals are computed over the whole
universe, so filtering cannot change a surviving row's statistics — only whether
it is stored.

### Interaction baselines — both are stored

A multiplicative-only implementation already exists in `src/interactions.py` and
failed all twelve curated pairs in `config/interaction_pairs.json`:

```
warfarin + NSAID        x GI HAEMORRHAGE          n=1,565   omega025 -1.19
opioid + benzodiazepine x RESPIRATORY DEPRESSION  n=513     omega025 -2.94
ACE inhibitor + NSAID   x ACUTE KIDNEY INJURY     n=1,454   omega025 -1.78
```

When both drugs already associate strongly with a reaction, the multiplicative
baseline becomes unreachable: warfarin + NSAID demands that 9.78% of co-reports
mention GI bleeding, and the observed 4.56% is far above background and
clinically real. Worse, what *did* clear the bar was confounding — the same pair
reached +3.71 on SEPSIS. The measure inverts.

`FACT_DRUG_PAIR` therefore computes `OMEGA` / `OMEGA025` against the **additive**
baseline (`E = n_both * (p_a + p_b - p_0)`) and stores
`EXPECTED_MULTIPLICATIVE` alongside, so the old measure stays reconstructible
from the table without another run.

> **`FACT_DRUG_PAIR` is not exported to the application.** The additive baseline
> has not yet been validated against those twelve pairs. Until it passes them it
> is a research table, matching the existing decision to withhold M8.

---

## How to run

### 1. Stage the config files where Spark can read them

`DIM_DRUG` and `DIM_REACTION` read the repository's existing config. Copy it to a
Volume, DBFS mount or object store path:

```bash
databricks fs cp config/targets.json dbfs:/mnt/reportscope/config/targets.json
databricks fs cp config/dme.txt      dbfs:/mnt/reportscope/config/dme.txt
```

### 2. Import the notebooks and create the job

`notebook_path` in the job JSON assumes `/Workspace/Repos/reportscope/databricks/...`
— edit it to wherever the repo is imported, then:

```bash
databricks jobs create --json @databricks/jobs/reportscope_quarterly_job.json
```

### 3. Run a quarter

```bash
databricks jobs run-now --job-id <id> --notebook-params '{"quarter": "2026q2"}'
```

Or run notebooks interactively in order: bronze, both silver transforms with
their exec loads, both dims with their loads, the three facts with their loads,
then PBVI and export. The transform/exec split means a transform on its own
produces nothing durable.

### 4. Tests

```bash
pytest databricks/tests/test_statistics.py
```

No Spark and no cluster required. `pyspark` is not importable locally and is not
needed; the notebooks import it, the tests do not.

---

## Parameters

All parameters are Databricks widgets. No catalog, schema or path is hardcoded in
any notebook.

### Job-level (`jobs/reportscope_quarterly_job.json`)

| Parameter | Default | Notes |
|---|---|---|
| `quarter` | `2026q2` | `yyyyqN`; validated by the bronze notebook |
| `catalog` | `reportscope` | one catalog, four schemas |
| `bronze_schema` / `silver_schema` / `gold_schema` / `pbvi_schema` | `bronze` / `silver` / `gold` / `pbvi` | |
| `overwrite` | `true` | `false` makes a re-run of a loaded quarter a no-op |
| `staging_root` | `dbfs:/mnt/reportscope/faers_staging` | extracted ASCII files |
| `config_path` | `dbfs:/mnt/.../targets.json` | drug class and therapeutic area mapping |
| `dme_path` | `dbfs:/mnt/.../dme.txt` | designated medical events |
| `soc_path` | *(empty)* | optional MedDRA PT-to-SOC map; see below |
| `snapshot_date` | *(empty)* | blank = today |
| `min_a` | `3` | below this, `TIER` is `NONE` regardless, so nothing scoreable is lost |
| `output_path` | `dbfs:/mnt/.../scored_pairs.parquet` | the application seam |

### Notebook-level of note

| Widget | Notebook | Why it exists |
|---|---|---|
| `max_plausible_age` (120) | silver report | FAERS carries ages of 20,000 years; left in, they land in the 75+ band and bias that stratum |
| `min_alias_length` (6) | dim drug | a short alias matches unrelated molecules more often than its own |
| `max_suspect_drugs` (10) | fact drug pair | pairs grow quadratically: a 10-drug report gives 45, a 40-drug report gives 780 |
| `min_triple` (5) | fact drug pair | below this, an interaction figure describes a handful of forms |
| `drug_characterization` (1) | all facts | 1=Suspect, 2=Concomitant, 3=Interacting, 4=undocumented |
| `max_rows` (500,000) | export | the app loads the parquet whole with pandas |

---

## The application seam

`04_export/nb_export_to_app.py` writes exactly the schema `src/app.py` reads:
`drug`, `reaction_pt`, `a`, `b`, `c`, `d`, `N`, `ROR`, `ROR_lower`, `ROR_upper`,
`PRR`, `chi2`, `IC`, `IC025`, `signal`, `tier` (lowercase), `dme`, `diagnosed`.

Two things are **not** interchangeable with the openFDA path's output:

1. `drug` here is the FAERS active-ingredient name in upper case (`SEMAGLUTIDE`),
   not the class key the API path emits (`glp1`). The two tables must not be
   concatenated — a drug present under both spellings would be scored twice
   against the same reports.
2. `diagnosed` here means the 2x2 was measurable. On the API path it meant the
   indication-confounding check had run. Both answer "was this row actually
   assessed", which is what the app renders, but they are not the same
   assessment.

---

## Known limitations

- **MedDRA SOC is licensed** and cannot ship with this repository, so `SOC_GROUP`
  is `NOT DEFINED` unless `soc_path` supplies an authorised mapping. An invented
  grouping would be indistinguishable from a real one downstream.
- **Combination products stay whole.** `PROD_AI` renders them as
  backslash-separated ingredients (`AMLODIPINE BESYLATE\VALSARTAN`). Splitting
  would change the grain and double-count the co-formulated reports.
- **`IS_WITHDRAWN` is `false` for everything** unless `config/targets.json` grows
  a `withdrawn` array. No withdrawal source is wired yet. This matters more than
  it looks: cerivastatin, withdrawn in 2001 for fatal rhabdomyolysis, is the
  highest-scoring statin in the existing results.
- **Deleted cases are ignored.** FAERS ships a `DELETED` list per quarter that
  this pipeline does not yet apply.
- **`FACT_DRUG_PAIR` is unvalidated** against the twelve curated pairs and is not
  exported.
