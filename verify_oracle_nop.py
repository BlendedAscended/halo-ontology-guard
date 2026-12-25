"""Oracle/NOP outcome gate, kept apart from diagnostic rubric scores.

Follows the Skill2Env (arXiv:2612.31936) Sections 5.2 and 5.4 split: a task enters the
RL reward pool only when its deterministic Oracle run scores exactly 1.0, its NOP (do
nothing) run scores exactly 0.0, and its frozen fixture digest matches. A diagnostic
rubric score, often produced by an LLM judge, is reported next to the gate but is never
read by it. A noisy rubric can neither rescue a failing task nor sink a passing one.

Pure stdlib, no network, no model calls. Run `python3 verify_oracle_nop.py --selftest`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import re
import sys
from typing import Any, Iterable, Mapping

RL_REWARD_SOURCE = "outcome_only"
ORACLE_PASS_SCORE = 1.0
NOP_PASS_SCORE = 0.0
# Below this a diagnostic rubric score earns a warning. It never changes the gate.
LOW_DIAGNOSTIC_THRESHOLD = 0.5
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class OracleNopTaskResult:
    task_id: str
    fixture_sha256: str
    oracle_score: float
    nop_score: float
    metric_count: int
    # Optional number, or a mapping with a numeric "score" key (for example the output
    # of a weighted rubric). Diagnostic only.
    diagnostic_rubric_score: Any = None
    fatal_veto: bool = False


def _score_problem(name: str, value: Any) -> str | None:
    # bool is a subclass of int, so True would otherwise pass as 1.0.
    if isinstance(value, bool):
        return f"{name}_is_bool"
    if not isinstance(value, (int, float)):
        return f"{name}_not_numeric"
    if not math.isfinite(value):
        return f"{name}_not_finite"
    return None


def _diagnostic_value(raw: Any) -> tuple[float | None, str | None]:
    """Return (usable diagnostic number, warning code). Never raises."""
    if raw is None:
        return None, None
    value = raw.get("score") if isinstance(raw, Mapping) else raw
    problem = _score_problem("diagnostic_rubric_score", value)
    if problem:
        return None, problem
    return float(value), None


def verify_task_gate(result: OracleNopTaskResult, expected_fixture_sha256: Any) -> dict[str, Any]:
    """Deterministic pass/fail for one task. Fails closed; every failure names its reason.

    Policy invariant: the gate decision below reads no diagnostic field. The diagnostic
    rubric score is copied into the report afterwards and cannot raise a failing gate to
    passing or change rl_reward_source.
    """
    reasons: list[str] = []

    if not isinstance(result.task_id, str) or not result.task_id:
        reasons.append("task_id_missing")

    oracle_problem = _score_problem("oracle_score", result.oracle_score)
    if oracle_problem:
        reasons.append(oracle_problem)
    elif result.oracle_score != ORACLE_PASS_SCORE:
        reasons.append("oracle_score_not_1")

    nop_problem = _score_problem("nop_score", result.nop_score)
    if nop_problem:
        reasons.append(nop_problem)
    elif result.nop_score != NOP_PASS_SCORE:
        reasons.append("nop_score_not_0")

    if isinstance(result.metric_count, bool) or not isinstance(result.metric_count, int):
        reasons.append("metric_count_not_int")
    elif result.metric_count < 1:
        reasons.append("metric_count_below_1")

    actual_ok = isinstance(result.fixture_sha256, str) and _SHA256_HEX.fullmatch(result.fixture_sha256)
    expected_ok = isinstance(expected_fixture_sha256, str) and _SHA256_HEX.fullmatch(expected_fixture_sha256)
    if not actual_ok:
        reasons.append("fixture_sha256_malformed")
    if not expected_ok:
        reasons.append("expected_fixture_sha256_malformed")
    if actual_ok and expected_ok and result.fixture_sha256 != expected_fixture_sha256:
        reasons.append("fixture_sha256_mismatch")

    # Only the literal False passes; a truthy or odd value fails closed.
    if result.fatal_veto is not False:
        reasons.append("fatal_veto")

    passed = not reasons
    diagnostic, diagnostic_warning = _diagnostic_value(result.diagnostic_rubric_score)
    return {
        "task_id": result.task_id,
        "passed": passed,
        "reasons": reasons,
        "rl_reward": 1.0 if passed else 0.0,
        "rl_reward_source": RL_REWARD_SOURCE,
        "diagnostic_rubric_score": diagnostic,
        "diagnostic_warning": diagnostic_warning,
    }


def summarize_batch(results: Iterable[OracleNopTaskResult],
                    expected_digests: Mapping[str, str]) -> dict[str, Any]:
    """Gate every task, then report outcome counts and diagnostics in separate blocks.

    The pass rate comes only from the deterministic gate. diagnostic_summary is built from
    the same rows but is never merged into passed, failed or pass_rate.
    """
    gates = [verify_task_gate(r, expected_digests.get(r.task_id)) for r in results]

    passed = sum(1 for g in gates if g["passed"])
    failed = len(gates) - passed

    values = [g["diagnostic_rubric_score"] for g in gates if g["diagnostic_rubric_score"] is not None]
    warnings: list[dict[str, str]] = []
    for g in gates:
        if g["diagnostic_warning"]:
            warnings.append({"task_id": g["task_id"], "warning": g["diagnostic_warning"]})
        score = g["diagnostic_rubric_score"]
        if score is not None and score < LOW_DIAGNOSTIC_THRESHOLD:
            warnings.append({"task_id": g["task_id"], "warning": "low_diagnostic_rubric_score"})

    return {
        "total": len(gates),
        "passed": passed,
        "failed": failed,
        "pass_rate": passed / len(gates) if gates else 0.0,
        "rl_reward_source": RL_REWARD_SOURCE,
        "failures": {g["task_id"]: g["reasons"] for g in gates if not g["passed"]},
        "diagnostic_summary": {
            "count": len(values),
            "mean": sum(values) / len(values) if values else None,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "warnings": warnings,
        },
    }


def _selftest() -> int:
    digest = "a" * 64
    cases = [
        (OracleNopTaskResult("clean", digest, 1.0, 0.0, 3), True),
        (OracleNopTaskResult("low_rubric", digest, 1.0, 0.0, 3, diagnostic_rubric_score=0.1), True),
        (OracleNopTaskResult("oracle_short", digest, 0.9, 0.0, 3, diagnostic_rubric_score=1.0), False),
        (OracleNopTaskResult("nop_leak", digest, 1.0, 0.2, 3, diagnostic_rubric_score=1.0), False),
        (OracleNopTaskResult("vetoed", digest, 1.0, 0.0, 3, fatal_veto=True), False),
        (OracleNopTaskResult("tampered", "b" * 64, 1.0, 0.0, 3), False),
        (OracleNopTaskResult("bool_oracle", digest, True, 0.0, 3), False),
        (OracleNopTaskResult("nan_nop", digest, 1.0, float("nan"), 3), False),
    ]
    errors = [
        case.task_id for case, want in cases
        if verify_task_gate(case, digest)["passed"] is not want
    ]
    summary = summarize_batch([case for case, _ in cases], {case.task_id: digest for case, _ in cases})
    if summary["passed"] != 2 or summary["rl_reward_source"] != RL_REWARD_SOURCE:
        errors.append("summary")
    print(json.dumps({"selftest": "fail" if errors else "pass", "errors": errors,
                      "summary": summary}, indent=2, sort_keys=True))
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Oracle/NOP outcome gate, kept apart from diagnostic rubric scores.")
    parser.add_argument("--selftest", action="store_true", help="run built in cases and exit 0 on pass")
    args = parser.parse_args(argv)
    if not args.selftest:
        parser.print_help()
        return 2
    return _selftest()


if __name__ == "__main__":
    sys.exit(main())
