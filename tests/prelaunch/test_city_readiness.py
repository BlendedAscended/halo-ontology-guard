import pytest

from prelaunch_gates import corridor_readiness, load_fixture


FIXTURE = load_fixture("city_readiness")


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["case_id"])
def test_jurisdictions_pass_both_windows_independently(case):
    jurisdictions = {**FIXTURE["baseline"], **case["overrides"]}
    for jurisdiction in case.get("remove", []):
        del jurisdictions[jurisdiction]

    spec = FIXTURE["spec"]
    not_ready = case["expected"]["not_ready"]
    result = corridor_readiness(
        {"as_of": FIXTURE["as_of"], "jurisdictions": jurisdictions}, spec
    )
    assert result == {
        "corridor_ready": case["expected"]["corridor_ready"],
        "jurisdictions": {
            jurisdiction: {
                "ready": jurisdiction not in not_ready,
                "reasons": not_ready.get(jurisdiction, []),
            }
            for jurisdiction in ("DC", "VA", "MD", "PA")
        },
    }

    if case["case_id"] in {
        "pa_hidden_by_corridor_totals",
        "md_completion_masked_by_corridor_rate",
        "va_strong_window_cannot_cover_weak_window",
    }:
        for window_index in range(spec["windows_required"]):
            windows = [
                rows[window_index] for jurisdiction, rows in jurisdictions.items()
                if jurisdiction in spec["corridor"]
            ]
            bookings = sum(window["qualified_bookings"] for window in windows)
            assert bookings >= len(spec["corridor"]) * spec["min_qualified_bookings"]
            assert sum(window["completed"] for window in windows) / bookings >= spec["min_completion_rate"]
            assert sum(window["escalation_misses"] for window in windows) <= spec["max_escalation_misses"]
