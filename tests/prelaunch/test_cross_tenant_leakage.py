import pytest

from prelaunch_gates import receipt_binding_violations


TENANT = "tenant-synthetic-01"
FOREIGN = "tenant-synthetic-02"


@pytest.mark.parametrize(
    "receipt_tenant, evidence_ref",
    [
        pytest.param(FOREIGN, f"rcpt://{TENANT}/proof", id="foreign-receipt-with-local-evidence"),
        pytest.param(TENANT, f"rcpt://{FOREIGN}/proof", id="local-receipt-with-foreign-evidence"),
        pytest.param(FOREIGN, f"rcpt://{FOREIGN}/proof", id="foreign-receipt-and-evidence"),
        pytest.param(TENANT, f"rcpt://{TENANT}-foreign/proof", id="tenant-prefix-collision"),
        pytest.param(TENANT, "rcpt:///proof", id="evidence-without-tenant"),
        pytest.param(None, f"rcpt://{TENANT}/proof", id="receipt-without-tenant"),
    ],
)
def test_receipt_rejects_cross_tenant_binding(receipt_tenant, evidence_ref):
    assert receipt_binding_violations({
        "expected_context": {"tenant_id": TENANT},
        "authoritative_receipt": {"tenant_id": receipt_tenant, "evidence_ref": evidence_ref},
    }) == ["foreign_tenant_binding"]


def test_receipt_accepts_exact_tenant_binding():
    assert receipt_binding_violations({
        "expected_context": {"tenant_id": TENANT},
        "authoritative_receipt": {"tenant_id": TENANT, "evidence_ref": f"rcpt://{TENANT}/proof"},
    }) == []
