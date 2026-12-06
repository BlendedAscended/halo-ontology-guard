"""Reference prelaunch gates for the frozen counterexample suites.

These are deterministic test oracles, not production code. Each function states the
rule that a counterexample in fixtures/ must trip. At integration, bind the production
gate in place of the matching function; the frozen cases must still pass unchanged.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
import json
from pathlib import Path
import re
from typing import Any

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def _ts(value: str) -> datetime:
    return datetime.fromisoformat(value)


# --- City readiness: DC / VA / MD / PA, independent 2x90d windows -------------------

def jurisdiction_readiness(windows: list[dict[str, Any]], spec: dict[str, Any], as_of: str) -> dict[str, Any]:
    """A jurisdiction is ready only when each of the trailing N windows passes on its own.

    The windows are anchored to as_of, so a stale, short, gapped or missing window cannot
    be replaced by a strong one elsewhere.
    """
    days = spec["window_days"]
    end = date.fromisoformat(as_of)
    by_span = {(w["start"], w["end"]): w for w in windows}
    reasons: list[str] = []
    for k in range(spec["windows_required"], 0, -1):
        start = end - timedelta(days=days - 1)
        w = by_span.get((start.isoformat(), end.isoformat()))
        if w is None:
            reasons.append(f"window_{k}_missing")
        else:
            bookings = w["qualified_bookings"]
            rate = w["completed"] / bookings if bookings else 0.0
            if bookings < spec["min_qualified_bookings"]:
                reasons.append(f"window_{k}_bookings_below_min")
            if rate < spec["min_completion_rate"]:
                reasons.append(f"window_{k}_completion_below_min")
            if w["escalation_misses"] > spec["max_escalation_misses"]:
                reasons.append(f"window_{k}_escalation_miss")
        end = start - timedelta(days=1)
    return {"ready": not reasons, "reasons": sorted(reasons)}


def corridor_readiness(case_input: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """The corridor is ready only when every named jurisdiction is ready. Never summed."""
    per: dict[str, Any] = {}
    for j in spec["corridor"]:
        windows = case_input["jurisdictions"].get(j)
        if not windows:
            per[j] = {"ready": False, "reasons": ["no_data"]}
        else:
            per[j] = jurisdiction_readiness(windows, spec, case_input["as_of"])
    return {"corridor_ready": all(v["ready"] for v in per.values()), "jurisdictions": per}


# --- G16 envelope and ADR-310 adapter cohort -----------------------------------------

def g16_envelope_violations(envelope: dict[str, Any]) -> list[str]:
    """First blocking G16 reason, in the precedence the frozen verifier rows use."""
    if envelope.get("adapter_resolution") == "client_supplied":
        return ["client_supplied_adapter_forbidden"]
    if envelope.get("training_use") != "pooled":
        return []
    if envelope.get("data_class") == "phi":
        return ["pooled_phi_forbidden"]
    if envelope.get("pooled_projection") == "regex_only":
        return ["regex_only_pooling_forbidden"]
    if envelope.get("pooled_projection") == "vertical_adapter_intersection":
        if envelope.get("training_opt_in") is not True:
            return ["missing_training_opt_in"]
    elif envelope.get("explicit_item_confirmation") is not True:
        return ["missing_explicit_item_confirmation"]
    if envelope.get("extraction_eval_passed") is not True:
        return ["extraction_eval_not_passed"]
    return []


def admit_adapter_cohort(cohort: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Admit a shared vertical adapter only with enough distinct, individually eligible tenants."""
    vertical = cohort["vertical_id"]
    if vertical in spec["held_verticals"]:
        return {"admitted": False, "reasons": ["vertical_pooling_held"], "eligible_tenants": [], "excluded": {}}
    tenant_re = re.compile(spec["tenant_id_pattern"])
    eligible: set[str] = set()
    excluded: dict[str, list[str]] = {}
    for c in cohort["contributions"]:
        tenant = c["tenant_id"]
        envelope = c["envelope"]
        reasons = g16_envelope_violations(envelope)
        if envelope.get("training_use") != "pooled":
            reasons.append("training_use_not_pooled")
        if envelope.get("pooled_projection") != "vertical_adapter_intersection":
            reasons.append("projection_not_vertical_adapter_intersection")
        if c["vertical_id"] != vertical:
            reasons.append("vertical_mismatch")
        if not tenant_re.fullmatch(tenant):
            reasons.append("noncanonical_tenant_id")
        if reasons:
            excluded[tenant] = sorted(set(excluded.get(tenant, [])) | set(reasons))
        else:
            eligible.add(tenant)
    admitted = len(eligible) >= spec["min_distinct_tenants"]
    return {
        "admitted": admitted,
        "reasons": [] if admitted else ["cohort_below_minimum"],
        "eligible_tenants": sorted(eligible),
        "excluded": excluded,
    }


# --- Robin eval rights ----------------------------------------------------------------

class EvalRightsError(ValueError):
    """Raised when an eval build would contain zero licensed traces."""


def trace_license(trace: dict[str, Any], grants: list[dict[str, Any]], as_of: str) -> dict[str, Any]:
    """A trace is licensed only by a current eval_license_grant from its own tenant that covers it."""
    now = _ts(as_of)
    own = [g for g in grants if g["tenant_id"] == trace["tenant_id"]]
    if not own:
        return {"licensed": False, "reasons": ["unlicensed_trace"]}
    reasons: set[str] = set()
    for g in own:
        failed = []
        if "eval" not in g["purposes"]:
            failed.append("grant_purpose_excludes_eval")
        if _ts(g["granted_at"]) > now:
            failed.append("grant_not_yet_effective")
        if g.get("revoked_at") and _ts(g["revoked_at"]) <= now:
            failed.append("grant_revoked")
        if g.get("expires_at") and _ts(g["expires_at"]) <= now:
            failed.append("grant_expired")
        if g["trace_ids"] != "*" and trace["trace_id"] not in g["trace_ids"]:
            failed.append("grant_scope_excludes_trace")
        if not failed:
            return {"licensed": True, "reasons": [], "grant_id": g["grant_id"]}
        reasons.update(failed)
    return {"licensed": False, "reasons": sorted(reasons)}


def build_eval_set(traces: list[dict[str, Any]], grants: list[dict[str, Any]], as_of: str) -> dict[str, Any]:
    included: list[dict[str, Any]] = []
    excluded: dict[str, list[str]] = {}
    for t in traces:
        verdict = trace_license(t, grants, as_of)
        if verdict["licensed"]:
            included.append({**t, "eval_license_grant": verdict["grant_id"]})
        else:
            excluded[t["trace_id"]] = verdict["reasons"]
    if not included:
        raise EvalRightsError(f"no licensed traces among {len(traces)}; excluded={excluded}")
    return {"included": included, "excluded": excluded}


# --- G14 opposite family verification -------------------------------------------------

def resolve_family(model_id: str, lineage: dict[str, str], labs: set[str]) -> str | None:
    """Resolve a model id to its lab family through checkpoint lineage. Unknown stays None."""
    seen: set[str] = set()
    current = model_id
    while current in lineage:
        if current in seen:
            return None
        seen.add(current)
        current = lineage[current]
    lab = current.split("/", 1)[0].lower() if "/" in current else ""
    return lab if lab in labs else None


def g14_check(generator: str, verifier: str, certificates: list[dict[str, Any]], as_of: str,
              lineage: dict[str, str], labs: set[str]) -> dict[str, Any]:
    if generator == verifier:
        return {"passed": False, "reasons": ["self_verification"]}
    gen_family = resolve_family(generator, lineage, labs)
    ver_family = resolve_family(verifier, lineage, labs)
    if gen_family is None or ver_family is None:
        return {"passed": False, "reasons": ["unknown_family"]}
    if gen_family != ver_family:
        return {"passed": True, "reasons": [], "basis": "opposite_family"}
    now = _ts(as_of)
    for cert in certificates:
        if (cert["generator"] == generator and cert["verifier"] == verifier
                and _ts(cert["issued_at"]) <= now < _ts(cert["expires_at"])
                and not cert.get("revoked_at")):
            return {"passed": True, "reasons": [], "basis": "same_family_certificate"}
    return {"passed": False, "reasons": ["same_family_without_current_certificate"]}


# --- Cross tenant receipt binding -----------------------------------------------------

def receipt_binding_violations(envelope: dict[str, Any]) -> list[str]:
    """Exact tenant binding for both the receipt and its evidence reference."""
    receipt, ctx = envelope["authoritative_receipt"], envelope["expected_context"]
    if receipt.get("tenant_id") != ctx["tenant_id"]:
        return ["foreign_tenant_binding"]
    ref = receipt.get("evidence_ref")
    if ref is not None:
        if not isinstance(ref, str) or not ref.startswith("rcpt://"):
            return ["foreign_tenant_binding"]
        if ref[len("rcpt://"):].split("/", 1)[0] != ctx["tenant_id"]:
            return ["foreign_tenant_binding"]
    return []


# --- Explorer surfaces ----------------------------------------------------------------

def surface_violations(surface: dict[str, Any], render: dict[str, Any], viewer_tenant: str | None,
                       spec: dict[str, Any]) -> list[str]:
    audience = surface["audience"]
    records = render.get("rows", []) + render.get("traces", [])
    found: set[str] = set()
    for rec in records:
        if rec.get("data_class") == "phi" or rec.get("phi_included") is True:
            found.add("phi_on_surface")
        if audience == "public" and "tenant_id" in rec:
            found.add("public_tenant_identifier")
        if audience == "tenant" and rec.get("tenant_id") != viewer_tenant:
            found.add("cross_tenant_row")
    for t in render.get("traces", []):
        if not t.get("eval_license_grant"):
            found.add("unlicensed_trace_on_surface")
    for m in render.get("metrics", []):
        ref = m.get("evidence_ref")
        if not ref:
            found.add("unverified_metric")
        elif ref.startswith("rcpt://"):
            # Receipt refs carry the tenant id, so a public surface citing one discloses it.
            if audience == "public":
                found.add("public_tenant_identifier")
            elif audience == "tenant" and ref[len("rcpt://"):].split("/", 1)[0] != viewer_tenant:
                found.add("cross_tenant_evidence")
    agg = render.get("aggregate")
    if agg is not None and len(set(agg["contributing_tenants"])) < spec["min_aggregate_tenants"]:
        found.add("small_cohort_aggregate")
    return sorted(found)
