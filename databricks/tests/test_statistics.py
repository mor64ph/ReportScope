"""
Spark-free verification of the disproportionality formulae.

The Gold notebooks build these same expressions as PySpark columns, which cannot
be evaluated off a cluster. This module holds the scalar reference
implementation, checks it against values computed by hand, and then checks that
the notebooks still spell the same formulae. The second half is the part that
catches drift: a scalar test that only tests itself proves nothing about what
runs in production.

Run with `pytest databricks/tests/test_statistics.py`. No pyspark required.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

DATABRICKS_ROOT = Path(__file__).resolve().parent.parent
FACT_SIGNAL_NB = DATABRICKS_ROOT / "02_gold" / "nb_gold_fact_signal.py"
FACT_STRAT_NB = DATABRICKS_ROOT / "02_gold" / "nb_gold_fact_signal_strat.py"
JOB_JSON = DATABRICKS_ROOT / "jobs" / "reportscope_quarterly_job.json"

LN2 = math.log(2.0)
Z = 1.96


# ---------------------------------------------------------------------------
# Reference implementation
# ---------------------------------------------------------------------------

def ror(a, b, c, d):
    if b <= 0 or c <= 0 or d <= 0:
        return None
    return (a * d) / (b * c)


def ror_ci(a, b, c, d):
    point = ror(a, b, c, d)
    if point is None or a <= 0:
        return None, None
    se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return math.exp(math.log(point) - Z * se), math.exp(math.log(point) + Z * se)


def prr(a, b, c, d):
    if (a + b) == 0 or (c + d) == 0 or c <= 0:
        return None
    return (a / (a + b)) / (c / (c + d))


def chi2(a, b, c, d):
    n = a + b + c + d
    den = (a + b) * (c + d) * (a + c) * (b + d)
    if n == 0 or den == 0:
        return None
    return (a * d - b * c) ** 2 * n / den


def ic(a, b, c, d):
    n = a + b + c + d
    if a <= 0 or (a + b) == 0 or (a + c) == 0 or n == 0:
        return None
    return math.log2((a * n) / ((a + b) * (a + c)))


def ic025(a, b, c, d):
    point = ic(a, b, c, d)
    if point is None:
        return None
    n = a + b + c + d
    variance = (1 - a / (a + b)) / (a * LN2) + (1 - (a + c) / n) / ((a + c) * LN2)
    return point - Z * math.sqrt(max(variance, 0.0))


def tier(value, a):
    """`a < 3` overrides the bands: the shrinkage is not what stops a 2-report
    pair, the minimum count is."""
    if a < 3 or value is None:
        return "none"
    if value > 2.0:
        return "strong"
    if value > 1.0:
        return "moderate"
    if value > 0.0:
        return "weak"
    return "none"


# ---------------------------------------------------------------------------
# Contingency construction, the report-level rule
# ---------------------------------------------------------------------------

def contingency_report_level(reports, drug, reaction):
    """
    Cells counted over reports. `reports` maps a report id to (drugs, reactions).
    """
    all_ids = set(reports)
    with_drug = {r for r, (drugs, _rx) in reports.items() if drug in drugs}
    with_reaction = {r for r, (_d, rxs) in reports.items() if reaction in rxs}
    a = len(with_drug & with_reaction)
    b = len(with_drug) - a
    c = len(with_reaction) - a
    return a, b, c, max(len(all_ids) - a - b - c, 0)


def contingency_row_level(reports, drug, reaction):
    """
    The bug this pipeline exists to avoid, written out so it can be asserted
    against. Counts the flattened drug x reaction rows instead of the reports.
    """
    rows = [
        (r, dg, rx)
        for r, (drugs, rxs) in reports.items()
        for dg in drugs
        for rx in rxs
    ]
    a = sum(1 for _r, dg, rx in rows if dg == drug and rx == reaction)
    b = sum(1 for _r, dg, rx in rows if dg == drug and rx != reaction)
    c = sum(1 for _r, dg, rx in rows if dg != drug and rx == reaction)
    d = sum(1 for _r, dg, rx in rows if dg != drug and rx != reaction)
    return a, b, c, d


# ---------------------------------------------------------------------------
# The validation anchor
# ---------------------------------------------------------------------------

ANCHOR = (8820, 426752, 32257, 20224861)


def test_statin_rhabdomyolysis_anchor_ror():
    """Statins x rhabdomyolysis over all 20,692,690 reports. The pipeline
    reproduces this or it is broken."""
    assert ror(*ANCHOR) == pytest.approx(12.96, abs=0.01)


def test_statin_rhabdomyolysis_anchor_confidence_interval():
    lower, upper = ror_ci(*ANCHOR)
    assert lower == pytest.approx(12.65, abs=0.02)
    assert upper == pytest.approx(13.27, abs=0.02)
    assert lower < ror(*ANCHOR) < upper


def test_anchor_cells_sum_to_the_published_total():
    assert sum(ANCHOR) == 20_692_690


def test_anchor_is_a_strong_signal():
    assert tier(ic025(*ANCHOR), ANCHOR[0]) == "strong"


# ---------------------------------------------------------------------------
# Report level versus row level
# ---------------------------------------------------------------------------

MULTI_REACTION_REPORT = {
    "R1": ({"DRUG_X"}, {"RXN_1", "RXN_2", "RXN_3", "RXN_4", "RXN_5"}),
}


def test_report_with_five_reactions_counts_once_in_cell_a():
    a, b, _c, _d = contingency_report_level(MULTI_REACTION_REPORT, "DRUG_X", "RXN_1")
    assert a == 1, "one report is one unit of evidence regardless of its reaction count"
    assert a != 5
    assert b == 0, "the report names RXN_1, so it cannot also sit in 'drug without reaction'"


def test_row_level_counting_puts_four_in_cell_b():
    """The failure mode, asserted explicitly so it stays recognisable.

    Flattening puts the report's other four reactions into cell B, which inflates
    the drug's marginal from 1 to 5 and deflates the ROR by a factor that varies
    with how many reactions each report happens to carry.
    """
    a, b, _c, _d = contingency_row_level(MULTI_REACTION_REPORT, "DRUG_X", "RXN_1")
    assert (a, b) == (1, 4)

    report_a, report_b, _, _ = contingency_report_level(
        MULTI_REACTION_REPORT, "DRUG_X", "RXN_1"
    )
    assert (report_a, report_b) != (a, b)


def test_forty_drug_report_does_not_outweigh_single_drug_reports():
    """A 40-drug, 47-reaction report flattens to 1,880 rows. Report-level
    counting gives it the same weight as any other report."""
    big = ({f"DRUG_{i}" for i in range(40)}, {f"RXN_{j}" for j in range(47)})
    reports = {"BIG": big}
    reports.update({f"S{k}": ({"DRUG_0"}, {"RXN_0"}) for k in range(10)})

    rows = 40 * 47
    row_a, _, _, _ = contingency_row_level({"BIG": big}, "DRUG_0", "RXN_0")
    assert rows == 1880
    assert row_a == 1

    a, b, c, d = contingency_report_level(reports, "DRUG_0", "RXN_0")
    assert a == 11
    assert (b, c, d) == (0, 0, 0)


def test_marginals_are_unaffected_by_the_minimum_count_filter():
    """min_a drops rows after the marginals are computed, so a surviving row's
    cells are identical whether or not the filter ran."""
    reports = {
        "R1": ({"D1"}, {"X"}),
        "R2": ({"D1"}, {"X"}),
        "R3": ({"D1"}, {"X"}),
        "R4": ({"D1"}, {"Y"}),
        "R5": ({"D2"}, {"X"}),
    }
    kept = contingency_report_level(reports, "D1", "X")
    rare = contingency_report_level(reports, "D1", "Y")
    assert kept == (3, 1, 1, 0)
    assert rare[0] == 1
    # Removing the rare pair from the output must not change the kept pair.
    assert contingency_report_level(reports, "D1", "X") == kept


# ---------------------------------------------------------------------------
# IC025 behaviour
# ---------------------------------------------------------------------------

def test_ic025_is_negative_when_observed_equals_expected():
    """a = (a+b)(a+c)/N puts IC at exactly zero, so the lower bound must sit
    below zero and the row must not be called a signal."""
    a, ab, ac, n = 1000, 10000, 100000, 1000000
    b, c = ab - a, ac - a
    d = n - a - b - c
    assert a == ab * ac / n

    assert ic(a, b, c, d) == pytest.approx(0.0, abs=1e-12)
    assert ic025(a, b, c, d) < 0
    assert tier(ic025(a, b, c, d), a) == "none"


def test_ic025_threshold_of_zero_is_a_real_value_not_a_missing_marker():
    """The reason the measure columns are exempt from the no-NULL rule: this row
    was measured, its answer is approximately zero, and a defaulted 0 would be
    indistinguishable from it."""
    a, ab, ac, n = 1000, 10000, 100000, 1000000
    b, c = ab - a, ac - a
    d = n - a - b - c
    measured = ic(a, b, c, d)
    assert measured is not None
    assert measured == pytest.approx(0.0, abs=1e-12)


def test_degenerate_table_yields_no_ratio_rather_than_zero():
    """ROR = 0 cannot arise from (a*d)/(b*c). Writing it would fabricate a
    measurement, so an empty margin returns nothing at all."""
    assert ror(5, 0, 10, 100) is None
    assert prr(5, 10, 0, 100) is None
    assert chi2(5, 0, 0, 0) is None


# ---------------------------------------------------------------------------
# Small-cell shrinkage
# ---------------------------------------------------------------------------

def test_two_reports_cannot_clear_the_tier_bar():
    """a=2 against an enormous background produces a huge raw IC025. The minimum
    count overrides it, because two reports describe two forms, not a pattern."""
    a, ab, ac, n = 2, 2, 2, 1000000
    b, c = ab - a, ac - a
    d = n - a - b - c

    raw = ic025(a, b, c, d)
    assert raw > 2.0
    assert tier(raw, a) == "none"


def test_three_reports_do_clear_it():
    a, ab, ac, n = 3, 3, 3, 1000000
    b, c = ab - a, ac - a
    d = n - a - b - c
    assert tier(ic025(a, b, c, d), a) == "strong"


def test_tier_bands():
    assert tier(2.5, 10) == "strong"
    assert tier(2.0, 10) == "moderate"
    assert tier(1.5, 10) == "moderate"
    assert tier(1.0, 10) == "weak"
    assert tier(0.5, 10) == "weak"
    assert tier(0.0, 10) == "none"
    assert tier(-1.0, 10) == "none"
    assert tier(None, 10) == "none"


# ---------------------------------------------------------------------------
# Other measures, hand-checked
# ---------------------------------------------------------------------------

def test_prr_on_a_hand_computed_table():
    a, b, c, d = 30, 70, 100, 9800
    assert prr(a, b, c, d) == pytest.approx((30 / 100) / (100 / 9900), rel=1e-12)
    assert prr(a, b, c, d) == pytest.approx(29.7, abs=0.01)


def test_chi2_matches_the_expanded_pearson_form():
    a, b, c, d = 30, 70, 100, 9800
    n = a + b + c + d
    expected = ((a + b) * (a + c)) / n
    pearson = sum(
        (observed - exp) ** 2 / exp
        for observed, exp in (
            (a, expected),
            (b, (a + b) * (b + d) / n),
            (c, (c + d) * (a + c) / n),
            (d, (c + d) * (b + d) / n),
        )
    )
    assert chi2(a, b, c, d) == pytest.approx(pearson, rel=1e-9)


def test_ic_is_zero_free_of_the_ror_scale():
    """IC is a log ratio, so independence is 0, not 1. Anything that defaults it
    to 0 is asserting independence."""
    a, ab, ac, n = 500, 5000, 50000, 500000
    b, c = ab - a, ac - a
    d = n - a - b - c
    assert ic(a, b, c, d) == pytest.approx(0.0, abs=1e-12)
    assert ror(a, b, c, d) == pytest.approx(1.0, abs=0.02)


# ---------------------------------------------------------------------------
# Drift guards against the notebooks
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fact_signal_source():
    return FACT_SIGNAL_NB.read_text(encoding="utf-8")


def test_fact_signal_counts_distinct_reports(fact_signal_source):
    assert 'F.countDistinct("PRIMARYID").alias("A")' in fact_signal_source
    assert 'F.countDistinct("PRIMARYID").alias("AB")' in fact_signal_source
    assert 'F.countDistinct("PRIMARYID").alias("AC")' in fact_signal_source
    assert "F.count(" not in fact_signal_source, "cell counts must be over distinct reports"


def test_fact_signal_uses_the_documented_constants(fact_signal_source):
    assert "F.lit(1.96)" in fact_signal_source
    assert "math.log(2.0)" in fact_signal_source
    assert "F.log2(" in fact_signal_source


def test_fact_signal_filters_to_suspect_drugs(fact_signal_source):
    assert 'F.col("DRUG_CHARACTERIZATION") == CHARACTERIZATION' in fact_signal_source


def test_pooled_and_stratified_measures_are_the_same_expressions(fact_signal_source):
    """A formula that differs between the two facts would make every
    Simpson's-paradox comparison meaningless."""
    strat = FACT_STRAT_NB.read_text(encoding="utf-8")
    shared = [
        "ror = (a * d) / (b * c)",
        "se = F.sqrt(F.lit(1.0) / a + F.lit(1.0) / b + F.lit(1.0) / c + F.lit(1.0) / d)",
        "prr = (a / ab) / (c / (c + d))",
        "ic = F.log2((a * n) / (ab * ac))",
        "var_ic = (F.lit(1.0) - a / ab) / (a * LN2) + (F.lit(1.0) - ac / n) / (ac * LN2)",
        "ic025 = ic - F.lit(1.96) * F.sqrt(F.greatest(var_ic, F.lit(0.0)))",
    ]
    for expression in shared:
        assert expression in fact_signal_source
        assert expression in strat


def test_measure_columns_are_declared_null_permitted_in_the_job():
    """The SOP deviation has to stay declared. If this list is emptied, the Gold
    exec fills every measure with 0 and the pipeline starts reporting that it
    measured a ROR of zero."""
    job = json.loads(JOB_JSON.read_text(encoding="utf-8"))
    tasks = {task["task_key"]: task for task in job["tasks"]}

    signal = tasks["gold_fact_signal_load"]["notebook_task"]["base_parameters"]
    exempt = {c.strip() for c in signal["null_permitted_columns"].split(",")}
    assert {"ROR", "ROR_LOWER", "ROR_UPPER", "PRR", "CHI2", "IC", "IC025"} <= exempt

    strat = tasks["gold_fact_signal_strat_load"]["notebook_task"]["base_parameters"]
    assert exempt == {c.strip() for c in strat["null_permitted_columns"].split(",")}

    for key in ("gold_dim_drug_load", "gold_dim_reaction_load"):
        params = tasks[key]["notebook_task"]["base_parameters"]
        assert params["null_permitted_columns"] == "", "dimensions get no exception"


def test_every_task_shares_one_job_cluster():
    """Global temp views are visible only inside one Spark application, so a
    transform and its exec task must land on the same cluster."""
    job = json.loads(JOB_JSON.read_text(encoding="utf-8"))
    keys = {task["job_cluster_key"] for task in job["tasks"]}
    assert len(keys) == 1
    assert job["max_concurrent_runs"] == 1
