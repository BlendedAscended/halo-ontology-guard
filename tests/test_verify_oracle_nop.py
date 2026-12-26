"""Oracle/NOP gate stays deterministic; diagnostic rubric scores never move it."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from verify_oracle_nop import (  # noqa: E402
    OracleNopTaskResult,
    summarize_batch,
    verify_task_gate,
)

DIGEST = "0123456789abcdef" * 4


def _task(task_id="t1", **overrides):
    fields = dict(task_id=task_id, fixture_sha256=DIGEST, oracle_score=1.0,
                  nop_score=0.0, metric_count=2)
    fields.update(overrides)
    return OracleNopTaskResult(**fields)


@pytest.mark.parametrize("rubric", [None, 0.0, 0.1, {"score": 0.05}])
def test_clean_oracle_nop_passes_whatever_the_rubric_says(rubric):
    gate = verify_task_gate(_task(diagnostic_rubric_score=rubric), DIGEST)
    assert gate["passed"] is True
    assert gate["reasons"] == []
    assert gate["rl_reward"] == 1.0
    assert gate["rl_reward_source"] == "outcome_only"


def test_low_rubric_warns_in_diagnostic_summary_only():
    summary = summarize_batch([_task(diagnostic_rubric_score=0.1)], {"t1": DIGEST})
    assert summary["passed"] == 1 and summary["failed"] == 0
    assert summary["pass_rate"] == 1.0
    assert summary["failures"] == {}
    assert {"task_id": "t1", "warning": "low_diagnostic_rubric_score"} in summary["diagnostic_summary"]["warnings"]


@pytest.mark.parametrize("overrides, reason", [
    ({"oracle_score": 0.99}, "oracle_score_not_1"),
    ({"oracle_score": 0.0}, "oracle_score_not_1"),
    ({"nop_score": 0.01}, "nop_score_not_0"),
    ({"nop_score": 1.0}, "nop_score_not_0"),
])
def test_perfect_rubric_cannot_rescue_failed_outcome(overrides, reason):
    for rubric in (1.0, {"score": 1.0}):
        gate = verify_task_gate(_task(diagnostic_rubric_score=rubric, **overrides), DIGEST)
        assert gate["passed"] is False
        assert reason in gate["reasons"]
        assert gate["rl_reward"] == 0.0
        assert gate["rl_reward_source"] == "outcome_only"


def test_fatal_veto_fails_closed_despite_clean_scores():
    gate = verify_task_gate(_task(fatal_veto=True, diagnostic_rubric_score=1.0), DIGEST)
    assert gate["passed"] is False
    assert gate["reasons"] == ["fatal_veto"]


@pytest.mark.parametrize("veto", [1, "false", None])
def test_fatal_veto_must_be_literal_false(veto):
    gate = verify_task_gate(_task(fatal_veto=veto), DIGEST)
    assert gate["passed"] is False
    assert "fatal_veto" in gate["reasons"]


@pytest.mark.parametrize("actual, expected, reason", [
    ("f" * 64, DIGEST, "fixture_sha256_mismatch"),
    (DIGEST[:-1] + "0", DIGEST, "fixture_sha256_mismatch"),
    ("", DIGEST, "fixture_sha256_malformed"),
    (None, DIGEST, "fixture_sha256_malformed"),
    (DIGEST[:63], DIGEST, "fixture_sha256_malformed"),
    ("z" * 64, DIGEST, "fixture_sha256_malformed"),
    (DIGEST, None, "expected_fixture_sha256_malformed"),
    (DIGEST, "", "expected_fixture_sha256_malformed"),
])
def test_tampered_or_missing_digest_fails_closed(actual, expected, reason):
    gate = verify_task_gate(_task(fixture_sha256=actual, diagnostic_rubric_score=1.0), expected)
    assert gate["passed"] is False
    assert reason in gate["reasons"]


def test_digest_missing_from_batch_map_fails_closed():
    summary = summarize_batch([_task("known"), _task("unknown")], {"known": DIGEST})
    assert summary["passed"] == 1
    assert summary["failures"] == {"unknown": ["expected_fixture_sha256_malformed"]}


@pytest.mark.parametrize("field, value, reason", [
    ("oracle_score", True, "oracle_score_is_bool"),
    ("oracle_score", float("nan"), "oracle_score_not_finite"),
    ("oracle_score", float("inf"), "oracle_score_not_finite"),
    ("oracle_score", "1.0", "oracle_score_not_numeric"),
    ("nop_score", False, "nop_score_is_bool"),
    ("nop_score", float("nan"), "nop_score_not_finite"),
    ("nop_score", float("-inf"), "nop_score_not_finite"),
    ("nop_score", None, "nop_score_not_numeric"),
])
def test_bool_nan_inf_scores_rejected_with_named_reason(field, value, reason):
    gate = verify_task_gate(_task(**{field: value}), DIGEST)
    assert gate["passed"] is False
    assert reason in gate["reasons"]


@pytest.mark.parametrize("count, reason", [
    (0, "metric_count_below_1"),
    (-1, "metric_count_below_1"),
    (True, "metric_count_not_int"),
    (1.0, "metric_count_not_int"),
])
def test_metric_count_must_be_positive_int(count, reason):
    gate = verify_task_gate(_task(metric_count=count), DIGEST)
    assert gate["passed"] is False
    assert gate["reasons"] == [reason]


@pytest.mark.parametrize("rubric, warning", [
    (True, "diagnostic_rubric_score_is_bool"),
    (float("nan"), "diagnostic_rubric_score_not_finite"),
    ({"other": 1.0}, "diagnostic_rubric_score_not_numeric"),
])
def test_bad_rubric_is_warned_and_never_affects_gate(rubric, warning):
    gate = verify_task_gate(_task(diagnostic_rubric_score=rubric), DIGEST)
    assert gate["passed"] is True
    assert gate["diagnostic_rubric_score"] is None
    assert gate["diagnostic_warning"] == warning


def test_batch_pass_rate_separate_from_rubric_mean():
    results = [
        _task("pass_low_rubric", diagnostic_rubric_score=0.2),
        _task("pass_no_rubric"),
        _task("fail_high_rubric", oracle_score=0.5, diagnostic_rubric_score=1.0),
        _task("fail_veto", fatal_veto=True, diagnostic_rubric_score=0.9),
    ]
    summary = summarize_batch(results, {r.task_id: DIGEST for r in results})
    assert summary["total"] == 4
    assert summary["passed"] == 2 and summary["failed"] == 2
    assert summary["pass_rate"] == 0.5
    assert summary["rl_reward_source"] == "outcome_only"
    assert set(summary["failures"]) == {"fail_high_rubric", "fail_veto"}

    diag = summary["diagnostic_summary"]
    assert diag["count"] == 3
    assert diag["mean"] == pytest.approx(0.7)
    assert diag["min"] == 0.2 and diag["max"] == 1.0
    # A rubric mean of 0.7 must not leak into the outcome pass rate, and vice versa.
    assert summary["pass_rate"] != diag["mean"]
    assert "mean" not in summary and "pass_rate" not in diag


def test_empty_batch_has_no_rubric_stats():
    summary = summarize_batch([], {})
    assert summary["total"] == 0 and summary["pass_rate"] == 0.0
    assert summary["diagnostic_summary"] == {"count": 0, "mean": None, "min": None,
                                             "max": None, "warnings": []}


def test_selftest_cli_exits_zero():
    proc = subprocess.run([sys.executable, str(ROOT / "verify_oracle_nop.py"), "--selftest"],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert '"selftest": "pass"' in proc.stdout
