#!/usr/bin/env bash
#
# Pre-push hook for llama-ui
# Runs: lint + test
# Ignores unstaged changes (stashes them temporarily and restores after).

needs_check=false

# Read refs from stdin: local_ref local_sha remote_ref remote_sha
while read local_ref local_sha remote_ref remote_sha; do
    # New branch or force-push -- always check
    if [ "$local_sha" = "0000000000000000000000000000000000000000" ] || \
       [ "$remote_sha" = "0000000000000000000000000000000000000000" ]; then
        needs_check=true
        continue
    fi

    # Check for changes in ui/apps/chat/ between remote and local
    if git diff --name-only "$remote_sha...$local_sha" -- ui/apps/chat/ | grep -q .; then
        needs_check=true
    fi
done

if [ "$needs_check" = false ]; then
    exit 0
fi

REPO_ROOT=$(git rev-parse --show-toplevel)
cd "$REPO_ROOT/ui/apps/chat" || exit 1

# Check that node_modules exists
if [ ! -d "node_modules" ]; then
    echo "ERROR: node_modules not found. Run 'npm ci' first."
    exit 1
fi

# Stash unstaged changes so they don't interfere with checks
stash_before=$(git rev-parse -q --verify refs/stash)
git stash push -u -m "pi-ui-prepush" -- . || exit 1
stash_after=$(git rev-parse -q --verify refs/stash)

echo "Running pre-push checks for llama-ui..."

# Lint
npm run lint
lint_ok=$?

# Test
npm test
test_ok=$?

# Restore only the stash this run created.
if [ "$stash_after" != "$stash_before" ]; then
    if [ "$(git rev-parse -q --verify refs/stash)" != "$stash_after" ]; then
        echo "ERROR: Stash changed during checks. Restore pi-ui-prepush ($stash_after) manually."
        exit 1
    fi
    git stash pop || exit 1
fi

if [ $lint_ok -ne 0 ]; then
    echo "ERROR: Lint failed"
    exit 1
fi

if [ $test_ok -ne 0 ]; then
    echo "ERROR: Tests failed"
    exit 1
fi

echo "Pre-push checks passed"
exit 0
