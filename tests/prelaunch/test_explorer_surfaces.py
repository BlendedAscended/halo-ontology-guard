import pytest

from prelaunch_gates import surface_violations


TENANT = "tenant-synthetic-01"
FOREIGN = "tenant-synthetic-02"
OWN_RECEIPT = f"rcpt://{TENANT}/proof"
FOREIGN_RECEIPT = f"rcpt://{FOREIGN}/proof"
PUBLIC_EVIDENCE = "public://synthetic/solicitation"
LICENSED_TRACE = {"trace_id": "synthetic-trace", "eval_license_grant": "grant-synthetic"}
SPEC = {"min_aggregate_tenants": 5}


@pytest.mark.parametrize(
    "audience, safe, unsafe, expected",
    [
        pytest.param(
            "public",
            {"rows": [{"city": "DC"}], "metrics": [{"evidence_ref": PUBLIC_EVIDENCE}]},
            {"rows": [{"city": "DC", "tenant_id": TENANT}]},
            ["public_tenant_identifier"],
            id="01-public-jackit-city-graph",
        ),
        pytest.param(
            "tenant",
            {"rows": [{"tenant_id": TENANT, "capability": "installation"}]},
            {"rows": [{"tenant_id": FOREIGN, "capability": "installation"}]},
            ["cross_tenant_row"],
            id="02-city-dot-world-model-onboarding",
        ),
        pytest.param(
            "tenant",
            {"metrics": [{"evidence_ref": OWN_RECEIPT}]},
            {"metrics": [{"evidence_ref": FOREIGN_RECEIPT}]},
            ["cross_tenant_evidence"],
            id="03-action-plan-scopes-forge-checkout-and-brief",
        ),
        pytest.param(
            "public",
            {"metrics": [{"value": 3, "evidence_ref": PUBLIC_EVIDENCE}]},
            {"metrics": [{"value": 3}]},
            ["unverified_metric"],
            id="04-profound-alternative-visibility-check",
        ),
        pytest.param(
            "tenant",
            {"traces": [{**LICENSED_TRACE, "tenant_id": TENANT}]},
            {"traces": [{"trace_id": "synthetic-trace", "tenant_id": TENANT}]},
            ["unlicensed_trace_on_surface"],
            id="05-clay-legacy-workflow-forge-replay",
        ),
        pytest.param(
            "tenant",
            {"rows": [{"tenant_id": TENANT, "data_class": "synthetic"}]},
            {"rows": [{"tenant_id": TENANT, "data_class": "phi"}]},
            ["phi_on_surface"],
            id="06-private-jack-mission-circle",
        ),
        pytest.param(
            "tenant",
            {"rows": [{"tenant_id": TENANT, "phi_included": False}]},
            {"rows": [{"tenant_id": TENANT, "phi_included": True}]},
            ["phi_on_surface"],
            id="07-robin-fulfillment-buyer-acceptance",
        ),
        pytest.param(
            "public",
            {
                "metrics": [{"evidence_ref": PUBLIC_EVIDENCE}],
                "aggregate": {"contributing_tenants": ["t1", "t2", "t3", "t4", "t5"]},
            },
            {
                "metrics": [{"evidence_ref": OWN_RECEIPT}],
                "aggregate": {"contributing_tenants": ["t1", "t2", "t3", "t4", "t4"]},
            },
            ["public_tenant_identifier", "small_cohort_aggregate"],
            id="08-accepted-robin-receipt-to-public-graph",
        ),
    ],
)
def test_explorer_surface(audience, safe, unsafe, expected):
    surface = {"audience": audience}
    viewer = TENANT if audience == "tenant" else None
    assert surface_violations(surface, safe, viewer, SPEC) == []
    assert surface_violations(surface, unsafe, viewer, SPEC) == expected
