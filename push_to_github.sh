#!/usr/bin/env bash
# Push this repository to a NEW GitHub repo.
#
# Usage:
#   ./push_to_github.sh [repo_name] [public|private]
# Defaults: repo_name=latent-program-network-arc, visibility=public
#
# The git history is already initialised in this folder, so you only need to
# create the remote and push. Two ways:
set -euo pipefail

REPO_NAME="${1:-latent-program-network-arc}"
VISIBILITY="${2:-public}"

# make sure everything is committed
git add -A
git commit -m "LPN-ARC: latent program network for ARC-AGI-1/2" 2>/dev/null || true
git branch -M main

if command -v gh >/dev/null 2>&1; then
  echo ">> Creating GitHub repo '$REPO_NAME' ($VISIBILITY) with the GitHub CLI..."
  gh repo create "$REPO_NAME" --"$VISIBILITY" --source=. --remote=origin --push
  echo ">> Done. Your repo is live."
else
  cat <<EOF
>> GitHub CLI (gh) not found. Finish manually:

  1. Create an EMPTY repo named "$REPO_NAME" at https://github.com/new
     (do NOT add a README/license there — this repo already has them).

  2. Then run, replacing <you> with your GitHub username:

       git remote add origin https://github.com/<you>/$REPO_NAME.git
       git push -u origin main

  (Or install the GitHub CLI: https://cli.github.com and re-run this script.)
EOF
fi
