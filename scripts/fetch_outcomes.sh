#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
raw=data/outcomes/raw
mkdir -p "$raw"
for repo in ai-config-transfer halo-ontology-guard jack-exec jack-slack veldon-outreach-engine vflow; do
  (
    if [[ ! -s "$raw/$repo-prs.json" ]]; then
      snapshot=$(mktemp "$raw/$repo-prs.XXXXXX")
      trap 'rm -f "$snapshot"' EXIT
      gh api graphql --paginate --slurp -F name="$repo" -f query='query($name:String!,$endCursor:String){repository(owner:"BlendedAscended",name:$name){defaultBranchRef{name target{oid}} pullRequests(first:100,after:$endCursor,states:[OPEN,CLOSED,MERGED]){totalCount pageInfo{hasNextPage endCursor} nodes{number title state mergedAt closedAt createdAt changedFiles additions deletions mergeCommit{oid} baseRefName}}}}' > "$snapshot"
      jq -e 'length > 0 and all(.[]; .errors == null and .data.repository != null) and (.[-1].data.repository.pullRequests.pageInfo.hasNextPage == false)' "$snapshot" >/dev/null
      mv "$snapshot" "$raw/$repo-prs.json"
    fi
    if [[ ! -d "$raw/$repo.git" ]]; then
      scratch=$(mktemp -d "$raw/$repo.XXXXXX")
      git clone --quiet --bare "https://github.com/BlendedAscended/$repo.git" "$scratch/repo.git"
      mv "$scratch/repo.git" "$raw/$repo.git"
      rmdir "$scratch"
    fi
    jq -r --arg repo "$repo" '[$repo, length, .[0].data.repository.pullRequests.totalCount] | @tsv' "$raw/$repo-prs.json"
  ) &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
