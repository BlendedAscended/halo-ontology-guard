#!/usr/bin/env python3
"""Build the body-free P2 outcome dataset from frozen GitHub and ADR inputs."""

import argparse
from collections import Counter
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import re
import subprocess

REPOS = (
    "ai-config-transfer", "halo-ontology-guard", "jack-exec", "jack-slack",
    "veldon-outreach-engine", "vflow",
)
PR_LABELS = (
    "merged_held_14d", "merged_reverted", "merged_recent", "closed_unmerged",
)
ADR_STATUS = re.compile(
    r"^(accepted|superseded-in-part|superseded|proposed|rejected|retired|"
    r"subsumed|complete|draft|deprecated|withdrawn|amended)\b", re.I,
)
ADR_ID = re.compile(r"\bADR-\d+\b", re.I)
ADR_SUCCESSOR = re.compile(
    r"\b(?:superseded[^.;:]*?\bby|subsumed[^.;:]*?\binto)\s+"
    r"(ADR-\d+(?:\s*(?:,\s*(?:and\s+)?|and\s+)ADR-\d+)*)\b", re.I,
)
SCANS = {
    "email": re.compile(r"(?i)[\w.%+-]+@[\w.-]+\.[a-z]{2,}"),
    "phone": re.compile(r"(?<!\w)(?:\+?1[ .-]?)?(?:\([2-9]\d{2}\)[ .-]?|"
                        r"[2-9]\d{2}[ .-])[2-9]\d{2}[ .-]\d{4}(?!\w)|"
                        r"(?<![\w+])\+\d(?:[ .()-]?\d){8,14}(?!\w)|"
                        r"(?<!\w)[2-9]\d{2}[2-9]\d{6}(?!\w)"),
    "credential": re.compile(
        r"(?i)\b(?:gh[pousr]_[\w]{20,}|github_pat_[\w]{20,}|sk-[\w-]{20,}|"
        r"(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[A-Za-z0-9_-]{35}|"
        r"xox[baprs]-[\w-]{10,}|ya29\.[\w-]{20,}|"
        r"eyJ[\w-]+\.eyJ[\w-]+\.[\w-]+)\b|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
        r"(?<!\w)[a-z][a-z0-9+.-]*://[^\s/@:]+:[^\s/@]+@|"
        r"\b(?:password|passwd|api[_ -]?key|secret|token)\s*[:=]\s*[^\s,;]+"
    ),
}


def git(repo, *args, **kwargs):
    return subprocess.run(
        ["git", "--git-dir", str(repo), *args], capture_output=True, text=True, **kwargs
    )


def git_output(repo, *args):
    return git(repo, *args, check=True).stdout.strip()


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def title_scrubber(mapping):
    # Match compound-name variants and standalone tokens, including slug boundaries.
    alternatives = {}
    for name in sorted(mapping, key=len, reverse=True):
        parts = re.split(r"[ ._-]+", name)
        pattern = r"[ ._-]*".join(map(re.escape, parts))
        alternatives[pattern] = mapping[name]
    pattern = re.compile(
        r"(?<![^\W_])(?:" + "|".join(alternatives) + r")(?![^\W_])", re.I
    )
    normalized = {re.sub(r"[ ._-]+", "", k).casefold(): v for k, v in mapping.items()}
    replacements = Counter()

    def replace(match):
        key = re.sub(r"[ ._-]+", "", match[0]).casefold()
        replacements[key] += 1
        return normalized[key]

    def scrub(title):
        for name, scan in SCANS.items():
            title = scan.sub(f"[{name.upper()}]", title)
        return pattern.sub(replace, title)

    return scrub, replacements, pattern


def load_snapshot(path):
    pages = json.loads(path.read_text())
    repos = [page["data"]["repository"] for page in pages]
    branch = repos[0]["defaultBranchRef"]
    pulls = [repo["pullRequests"] for repo in repos]
    prs = [pr for page in pulls for pr in page["nodes"]]
    if (
        any(repo["defaultBranchRef"] != branch for repo in repos)
        or any(page["totalCount"] != len(prs) for page in pulls)
        or [page["pageInfo"]["hasNextPage"] for page in pulls] !=
        [True] * (len(pulls) - 1) + [False]
        or len({pr["number"] for pr in prs}) != len(prs)
    ):
        raise ValueError(f"Inconsistent snapshot: {path.name}")
    return branch["name"], branch["target"]["oid"], prs


def classify(pr, repo, branch, tip, as_of):
    state = pr["state"]
    merged = pr["mergedAt"]
    sha = (pr["mergeCommit"] or {}).get("oid")
    if timestamp(pr["createdAt"]) > as_of:
        return None, "created_after_cutoff"
    if state == "OPEN":
        return None, "open"
    for key in ("changedFiles", "additions", "deletions"):
        if type(pr[key]) is not int or pr[key] < 0:
            return None, "missing_change_counts"
    if state == "CLOSED" and not merged and not sha and pr["closedAt"]:
        if timestamp(pr["closedAt"]) > as_of:
            return None, "closed_after_cutoff"
        return "closed_unmerged", {"github_state": state, "github_merged_at": None}
    if state != "MERGED" or not merged or not sha:
        return None, "incomplete_lifecycle_evidence"
    if timestamp(merged) > as_of:
        return None, "merged_after_cutoff"
    if pr["baseRefName"] != branch:
        return None, "merged_to_non_default_branch"
    if git(repo, "cat-file", "-e", f"{sha}^{{commit}}").returncode:
        return None, "merge_object_unavailable"
    ancestry = git(repo, "merge-base", "--is-ancestor", sha, tip).returncode
    if ancestry != 0:
        return None, "merge_not_in_default_branch" if ancestry == 1 else "ancestry_failed"
    # First-parent messages identify PR-number reverts. The SHA search also
    # covers revert commits brought in through merge commits.
    pr_number = re.compile(rf"(?<!\w)#{pr['number']}(?!\w)")
    log = git_output(repo, "log", "--first-parent", "-z", "--format=%H%n%B", f"{sha}..{tip}")
    revert_sha, method = None, None
    for entry in log.split("\0"):
        commit, _, message = entry.partition("\n")
        if message.startswith("Revert") and (pr_number.search(message) or sha in message.lower()):
            revert_sha, method = commit.strip(), "first_parent_revert_message"
            break
    if not revert_sha:
        hits = git_output(
            repo, "log", "--ancestry-path", "--regexp-ignore-case",
            f"--grep={sha}", "--format=%H", f"{sha}..{tip}",
        ).splitlines()
        if hits:
            revert_sha, method = hits[0], "later_merge_sha_reference"
    if revert_sha:
        label = "merged_reverted"
    elif as_of - timestamp(merged) >= timedelta(days=14):
        label = "merged_held_14d"
    else:
        label = "merged_recent"
    return label, {
        "github_state": state,
        "default_branch": branch,
        "default_branch_tip": tip,
        "ancestry_command": f"git merge-base --is-ancestor {sha} {tip}",
        "ancestry_exit_code": ancestry,
        "revert_sha": revert_sha,
        "revert_match": method,
    }


def adr_rows(directory, scrub, excludes):
    paths = sorted(directory.glob("ADR-*.md"))
    if not paths:
        raise ValueError("No ADR inputs found")
    identities = Counter(ADR_ID.match(p.name)[0].upper() for p in paths if ADR_ID.match(p.name))
    for path in paths:
        match = ADR_ID.match(path.name)
        if not match:
            excludes["missing_adr_id"] += 1
            continue
        ident = match[0].upper()
        if identities[ident] != 1:
            excludes["duplicate_adr_id"] += 1
            continue
        for line_number, line in enumerate(path.read_text().splitlines()[:20], 1):
            field = re.match(r"^\s*status\s*:\s*(.*)", line.replace("**", ""), re.I)
            if field:
                status = ADR_STATUS.match(field[1].strip(" *`"))
                if status:
                    # Only identifiers explicitly described as successors are evidence.
                    successors = {
                        ref.upper() for clause in ADR_SUCCESSOR.findall(field[1])
                        for ref in ADR_ID.findall(clause)
                    }
                    yield {
                        "repo": "ADRs", "adr_id": ident, "title": scrub(path.stem),
                        "label": status[0].lower(),
                        "evidence": {
                            "status_line": line_number,
                            "status_field": status[0].lower(),
                            "superseding_adr_ids": sorted(successors - {ident}),
                        },
                    }
                    break
                excludes["unrecognized_status"] += 1
                break
        else:
            excludes["missing_leading_status"] += 1


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode_json(value):
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--adr-dir", type=Path, required=True)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--pseudonyms", type=Path, required=True)
    args = parser.parse_args()
    as_of = timestamp(args.as_of)
    output = args.root / "data/outcomes"
    raw = output / "raw"
    mapping_bytes = args.pseudonyms.read_bytes()
    mapping = json.loads(mapping_bytes)
    if not mapping or any(not re.fullmatch(r"\[ORG_\d{3}\]", value) for value in mapping.values()):
        raise ValueError("Expected a non-empty name-to-pseudonym map")
    scrub, replacements, name_scan = title_scrubber(mapping)
    pr_counts = Counter(dict.fromkeys(PR_LABELS, 0))
    pr_excludes, adr_excludes = Counter(), Counter()
    rows, sources = [], {}
    for name in REPOS:
        snapshot = raw / f"{name}-prs.json"
        repo = raw / f"{name}.git"
        branch, tip, prs = load_snapshot(snapshot)
        git_output(repo, "cat-file", "-e", f"{tip}^{{commit}}")
        sources[name] = {"default_branch_tip": tip, "candidates": len(prs),
                         "graphql_sha256": digest(snapshot.read_bytes())}
        for pr in prs:
            label, evidence = classify(pr, repo, branch, tip, as_of)
            if not label:
                pr_excludes[evidence] += 1
                continue
            pr_counts[label] += 1
            rows.append({
                "repo": name, "number": pr["number"], "title": scrub(pr["title"]),
                "label": label, "created_at": pr["createdAt"], "closed_at": pr["closedAt"],
                "merged_at": pr["mergedAt"], "merge_sha": (pr["mergeCommit"] or {}).get("oid"),
                "files_changed_count": pr["changedFiles"], "additions": pr["additions"],
                "deletions": pr["deletions"], "evidence": evidence,
            })
    adrs = list(adr_rows(args.adr_dir, scrub, adr_excludes))
    rows.extend(adrs)
    rows.sort(key=lambda row: (row["repo"], str(row.get("number", row.get("adr_id")))))
    eval_keys = []
    for row in rows:
        key = f"{row['repo']}:{row.get('number', row.get('adr_id'))}"
        row["data_class"] = "own_ops"
        if int(digest(key.encode())[:8], 16) % 10 == 0:
            row["split"] = "eval"
            eval_keys.append(key)
        else:
            row["split"] = "pending" if row["label"] == "merged_recent" else "train"
    splits = Counter(row["split"] for row in rows)
    counts = {
        "as_of": args.as_of, "pr_counts": dict(pr_counts),
        "adr_counts": dict(Counter(row["label"] for row in adrs)),
        "excluded_prs": sum(pr_excludes.values()), "excluded_pr_reasons": dict(pr_excludes),
        "excluded_adrs": sum(adr_excludes.values()), "excluded_adr_reasons": dict(adr_excludes),
        "total_rows": len(rows), "train": splits["train"], "frozen_eval": splits["eval"],
        "pending": splits["pending"],
    }
    artifacts = {
        "rows.jsonl": "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        "counts.json": encode_json(counts),
        "eval_keys.json": encode_json(eval_keys),
    }
    scan_counts = {
        name: sum(len(list(scan.finditer(contents))) for contents in artifacts.values())
        for name, scan in SCANS.items()
    }
    scan_counts["mapped_title_name"] = sum(
        len(list(name_scan.finditer(row["title"]))) for row in rows
    )
    if any(scan_counts.values()):
        raise ValueError(f"Output scan failed: {scan_counts}")
    manifest = {
        "schema_version": "p2-outcomes-v0", "data_class": "own_ops", "counts": counts,
        "sources": sources, "secret_scan": {"result": "clean", "findings": scan_counts},
        "title_replacements": sum(replacements.values()),
        "pseudonym_map_sha256": digest(mapping_bytes),
        "eval_rule": "first 8 hex digits of SHA-256(repo:number-or-ADR-id), modulo 10 == 0",
        "training_rule": "merged_recent outside frozen eval stays pending",
        "hashes": {
            **{name: digest(contents.encode()) for name, contents in artifacts.items()},
            "scripts/extract_outcomes.py": digest(Path(__file__).read_bytes()),
            "scripts/fetch_outcomes.sh": digest(Path(__file__).with_name("fetch_outcomes.sh").read_bytes()),
        },
        "commands": [
            "bash scripts/fetch_outcomes.sh",
            'python3 scripts/extract_outcomes.py --root . --adr-dir "$HOME/Documents/Obsidian Vault/System/ADRs" '
            f'--as-of {args.as_of} --pseudonyms data/outcomes/raw/pseudonyms.json',
        ],
    }
    for name, contents in {**artifacts, "manifest.json": encode_json(manifest)}.items():
        scratch = output / f".{name}.tmp"
        scratch.write_text(contents, encoding="utf-8")
        scratch.replace(output / name)
    print(encode_json(counts))


if __name__ == "__main__":
    main()
