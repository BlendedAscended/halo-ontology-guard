import pytest

from prelaunch_gates import g14_check


AS_OF = "2026-12-06T12:00:00+00:00"
GENERATOR = "google/synthetic-generator"
SAME_FAMILY = "google/synthetic-verifier"
OTHER_FAMILY = "alibaba/synthetic-verifier"
LINEAGE = {
    "local/generator-checkpoint": "local/parent-checkpoint",
    "local/parent-checkpoint": GENERATOR,
    "alibaba/misleading-checkpoint": SAME_FAMILY,
    "local/opposite-checkpoint": OTHER_FAMILY,
    "local/cycle-a": "local/cycle-b",
    "local/cycle-b": "local/cycle-a",
}
LABS = {"google", "alibaba"}
CERTIFICATE = {
    "generator": GENERATOR,
    "verifier": SAME_FAMILY,
    "issued_at": "2026-12-01T00:00:00+00:00",
    "expires_at": "2026-12-07T00:00:00+00:00",
}


@pytest.mark.parametrize(
    "generator, verifier, certificates, reason",
    [
        pytest.param(GENERATOR, GENERATOR, [{**CERTIFICATE, "verifier": GENERATOR}],
                     "self_verification", id="self-certificate-cannot-waive-self-check"),
        pytest.param("local/generator-checkpoint", "alibaba/misleading-checkpoint", [],
                     "same_family_without_current_certificate", id="lineage-overrides-namespace"),
        pytest.param(GENERATOR, "unknown/synthetic", [], "unknown_family", id="unknown-lab"),
        pytest.param(GENERATOR, "local/cycle-a", [], "unknown_family", id="cyclic-lineage"),
        pytest.param(GENERATOR, SAME_FAMILY, [], "same_family_without_current_certificate",
                     id="same-lab-different-models"),
        pytest.param(GENERATOR, SAME_FAMILY, [{**CERTIFICATE, "expires_at": AS_OF}],
                     "same_family_without_current_certificate", id="expired-certificate"),
        pytest.param(GENERATOR, SAME_FAMILY, [{**CERTIFICATE, "revoked_at": AS_OF}],
                     "same_family_without_current_certificate", id="revoked-certificate"),
        pytest.param(SAME_FAMILY, GENERATOR, [CERTIFICATE],
                     "same_family_without_current_certificate", id="reversed-certificate"),
    ],
)
def test_g14_rejects_invalid_verifier_pairs(generator, verifier, certificates, reason):
    assert g14_check(generator, verifier, certificates, AS_OF, LINEAGE, LABS) == {
        "passed": False,
        "reasons": [reason],
    }


@pytest.mark.parametrize(
    "generator, verifier, certificates, basis",
    [
        ("local/generator-checkpoint", "local/opposite-checkpoint", [], "opposite_family"),
        (GENERATOR, SAME_FAMILY, [CERTIFICATE], "same_family_certificate"),
    ],
)
def test_g14_allows_valid_verifier_pairs(generator, verifier, certificates, basis):
    assert g14_check(generator, verifier, certificates, AS_OF, LINEAGE, LABS) == {
        "passed": True,
        "reasons": [],
        "basis": basis,
    }
