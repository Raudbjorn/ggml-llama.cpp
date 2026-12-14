#!/usr/bin/env bash
#
# Pre-commit hook for llama-ui
# Runs: format (staged files only) + type-check
# Stashes unstaged changes temporarily and restores them after.

# Only run when there are staged changes in ui/apps/chat/
if ! git diff --cached --name-only | grep -q "^ui/apps/chat/"; then
    exit 0
fi

REPO_ROOT=$(git rev-parse --show-toplevel)
cd "$REPO_ROOT/ui/apps/chat" || exit 1

# Check that node_modules exists
if [ ! -d "node_modules" ]; then
    echo "ERROR: node_modules not found. Run 'npm ci' first."
    exit 1
fi

# Stash unstaged changes in ui/apps/chat/ so they don't interfere
stash_before=$(git rev-parse -q --verify refs/stash)
git stash push --keep-index -u -m "pi-ui-precommit" -- . || exit 1
stash_after=$(git rev-parse -q --verify refs/stash)

echo "Running pre-commit checks for llama-ui..."

# Format only staged files
staged_ui=()
while IFS= read -r -d '' path; do
    staged_ui+=("$path")
done < <(git diff --cached --relative --name-only --diff-filter=ACMR -z -- .)
if [ "${#staged_ui[@]}" -gt 0 ]; then
    npm run format:files -- "${staged_ui[@]}" && git add -- "${staged_ui[@]}"
    format_ok=$?
else
    format_ok=0
fi

# Type-check the clean tree
npm run check
check_ok=$?

# Restore only the stash this run created.
if [ "$stash_after" != "$stash_before" ]; then
    if [ "$(git rev-parse -q --verify refs/stash)" != "$stash_after" ]; then
        echo "ERROR: Stash changed during checks. Restore pi-ui-precommit ($stash_after) manually."
        exit 1
    fi
    git stash pop || exit 1
fi

if [ $format_ok -ne 0 ]; then
    echo "ERROR: Format failed"
    exit 1
fi
if [ $check_ok -ne 0 ]; then
    echo "ERROR: Type check failed"
    exit 1
fi

echo "Pre-commit checks passed"
exit 0
