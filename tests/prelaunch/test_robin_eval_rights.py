import pytest

from prelaunch_gates import EvalRightsError, build_eval_set


AS_OF = "2026-12-06T12:00:00+00:00"
TRACE = {"trace_id": "synthetic-robin-01", "tenant_id": "tenant-synthetic-01"}
UNLICENSED = {
    "trace_id": "synthetic-robin-02",
    "tenant_id": "tenant-synthetic-02",
    "eval_license_grant": "unverified-claim",
}
GRANT = {
    "grant_id": "synthetic-grant-01",
    "tenant_id": TRACE["tenant_id"],
    "purposes": ["eval"],
    "trace_ids": [TRACE["trace_id"]],
    "granted_at": "2026-12-01T12:00:00+00:00",
}


def test_eval_set_includes_permissioned_trace_and_excludes_unlicensed_trace():
    foreign_grant = {**GRANT, "grant_id": "synthetic-grant-02", "trace_ids": [UNLICENSED["trace_id"]]}
    assert build_eval_set([UNLICENSED, TRACE], [GRANT, foreign_grant], AS_OF) == {
        "included": [{**TRACE, "eval_license_grant": GRANT["grant_id"]}],
        "excluded": {UNLICENSED["trace_id"]: ["unlicensed_trace"]},
    }


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"purposes": ["training"]}, "grant_purpose_excludes_eval"),
        ({"trace_ids": ["other-trace"]}, "grant_scope_excludes_trace"),
        ({"granted_at": "2026-12-07T12:00:00+00:00"}, "grant_not_yet_effective"),
        ({"expires_at": AS_OF}, "grant_expired"),
        ({"revoked_at": AS_OF}, "grant_revoked"),
        ({"tenant_id": UNLICENSED["tenant_id"]}, "unlicensed_trace"),
    ],
)
def test_invalid_grant_cannot_authorize_trace(overrides, reason):
    with pytest.raises(EvalRightsError, match=rf"no licensed traces among 1.*{reason}"):
        build_eval_set([TRACE], [{**GRANT, **overrides}], AS_OF)


def test_fulfillment_without_eval_grants_cannot_build_eval_set():
    with pytest.raises(EvalRightsError, match="no licensed traces among 1.*unlicensed_trace"):
        build_eval_set([UNLICENSED], [], AS_OF)
