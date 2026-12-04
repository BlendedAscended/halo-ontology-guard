# P2 v0 second attempt

The dataset contains 584 body-free rows from six GitHub PR histories and the ADR vault. Each PR row carries the GitHub change counts and lifecycle dates. Merge labels record the merge object, pinned default-branch tip, ancestry result, and any matching revert. Each ADR row carries its ADR ID, leading status line number, normalized status, and explicit superseding IDs where available.

| PR label | Rows |
| --- | ---: |
| `merged_held_14d` | 101 |
| `merged_reverted` | 0 |
| `merged_recent` | 142 |
| `closed_unmerged` | 49 |

The 292 ADR rows include 236 accepted, 3 amended, 6 complete, 20 proposed, 1 retired, 2 subsumed, 23 superseded, and 1 superseded-in-part. The extractor excluded 69 open PRs, 5 PRs merged to a non-default branch, and 16 ADR files. The ADR exclusions comprise 12 files with duplicate identifiers, one missing identifier, two missing leading status fields, and one unrecognized status.

The dataset has 394 train rows, 70 frozen eval rows, and 120 pending rows. The frozen eval IDs are in `data/outcomes/eval_keys.json`. Recent merges outside the eval split stay pending until they meet the 14-day threshold. The manifest records the cutoff, source snapshots, hashes, and split rules.

## Reproduction and verification

```bash
bash scripts/fetch_outcomes.sh
python3 scripts/extract_outcomes.py --root . --adr-dir "$HOME/Documents/Obsidian Vault/System/ADRs" --as-of 2026-12-04T23:59:59Z --pseudonyms data/outcomes/raw/pseudonyms.json
python3 -m pytest -q
```

The fetcher caches the seven GraphQL pages and bare repositories under the ignored `data/outcomes/raw/` directory. Use the fixed local pseudonym map at `data/outcomes/raw/pseudonyms.json`. The scan found zero email, phone, credential, or mapped-name matches in the emitted artifacts. The private results note records the names detected during the review.

The cached rerun reproduced the manifest byte for byte. Five repository tests passed. A separate verification checked all row metadata and artifact hashes, used a seeded 20-row sample to recheck source evidence, and exercised the revert label with a synthetic Git history.
