import pytest

from prelaunch_gates import admit_adapter_cohort, g16_envelope_violations


SPEC = {
    "held_verticals": ["synthetic-held-vertical"],
    "tenant_id_pattern": r"tenant-synthetic-0[1-9]",
    "min_distinct_tenants": 5,
}
VERTICAL = "synthetic-service"
ENVELOPE = {
    "training_use": "pooled",
    "adapter_resolution": "server_workspace",
    "data_class": "synthetic",
    "pooled_projection": "vertical_adapter_intersection",
    "training_opt_in": True,
    "extraction_eval_passed": True,
    "explicit_item_confirmation": False,
}


def contribution(tenant, *, vertical=VERTICAL, **overrides):
    return {"tenant_id": tenant, "vertical_id": vertical, "envelope": {**ENVELOPE, **overrides}}


FIRST_FOUR = [contribution(f"tenant-synthetic-0{i}") for i in range(1, 5)]
FIFTH = "tenant-synthetic-05"


@pytest.mark.parametrize(
    "extra_rows, admitted, excluded",
    [
        pytest.param([], False, {}, id="four-distinct-tenants"),
        pytest.param(FIRST_FOUR[:1], False, {}, id="five-rows-four-distinct-tenants"),
        pytest.param([contribution(FIFTH)], True, {}, id="five-eligible-tenants"),
        pytest.param(
            [contribution(FIFTH, vertical="other")],
            False, {FIFTH: ["vertical_mismatch"]}, id="wrong-vertical",
        ),
        pytest.param(
            [contribution("TENANT-SYNTHETIC-01")],
            False, {"TENANT-SYNTHETIC-01": ["noncanonical_tenant_id"]}, id="noncanonical-alias",
        ),
        pytest.param(
            [contribution(FIFTH, training_opt_in=False)],
            False, {FIFTH: ["missing_training_opt_in"]}, id="fifth-tenant-without-opt-in",
        ),
        pytest.param(
            [contribution(FIFTH, extraction_eval_passed=False)],
            False, {FIFTH: ["extraction_eval_not_passed"]}, id="fifth-tenant-fails-extraction",
        ),
        pytest.param(
            [contribution(FIFTH, training_use="tenant_private")],
            False, {FIFTH: ["training_use_not_pooled"]}, id="private-adapter-excluded",
        ),
        pytest.param(
            [contribution(FIFTH, pooled_projection="vertical_text", explicit_item_confirmation=True)],
            False, {FIFTH: ["projection_not_vertical_adapter_intersection"]}, id="wrong-projection",
        ),
    ],
)
def test_adr310_cohort(extra_rows, admitted, excluded):
    eligible = [row["tenant_id"] for row in FIRST_FOUR]
    if admitted:
        eligible.append(FIFTH)

    assert admit_adapter_cohort(
        {"vertical_id": VERTICAL, "contributions": FIRST_FOUR + extra_rows}, SPEC
    ) == {
        "admitted": admitted,
        "reasons": [] if admitted else ["cohort_below_minimum"],
        "eligible_tenants": eligible,
        "excluded": excluded,
    }


def test_held_vertical_denied_even_with_five_eligible_tenants():
    held = "synthetic-held-vertical"
    rows = [contribution(f"tenant-synthetic-0{i}", vertical=held) for i in range(1, 6)]
    assert admit_adapter_cohort({"vertical_id": held, "contributions": rows}, SPEC) == {
        "admitted": False,
        "reasons": ["vertical_pooling_held"],
        "eligible_tenants": [],
        "excluded": {},
    }


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"adapter_resolution": "client_supplied"}, "client_supplied_adapter_forbidden"),
        ({"data_class": "phi"}, "pooled_phi_forbidden"),
        ({"pooled_projection": "regex_only"}, "regex_only_pooling_forbidden"),
        ({"pooled_projection": "item_abstracted_share"}, "missing_explicit_item_confirmation"),
    ],
)
def test_g16_blocks_ineligible_envelope(overrides, reason):
    assert g16_envelope_violations({**ENVELOPE, **overrides}) == [reason]
