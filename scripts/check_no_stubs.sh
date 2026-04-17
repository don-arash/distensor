#!/usr/bin/env bash
# scripts/check_no_stubs.sh
#
# CI guard against silent-stub patterns in production code. Run by
# `make -f Makefile.ci ci-no-stubs` and chained into `ci-lint`.
#
# Each rule targets a concrete pattern previously found in the codebase
# and documented in plan/thoughts/claimed_vs_wired_audit.md §"2026-04-17
# follow-up". When a new silent-stub shape is worth permanently banning,
# add a rule here.

set -eo pipefail

fail=0

run_rule() {
  local label="$1"; shift
  local justification="$1"; shift
  local pattern="$1"; shift
  # Remaining args: paths/globs. If empty, use "distensor".
  local paths=("$@")
  [[ ${#paths[@]} -eq 0 ]] && paths=(distensor)

  # grep -r with --include selectors and explicit exclusion of tests/.
  local matches
  matches=$(grep -rnE \
    --include='*.py' \
    --exclude-dir='__pycache__' \
    --exclude-dir='tests' \
    "$pattern" \
    "${paths[@]}" 2>/dev/null || true)

  if [[ -n "$matches" ]]; then
    fail=1
    echo "❌ [$label]"
    echo "   $justification"
    echo "$matches" | sed 's/^/   /'
    echo
  fi
}

# Rule 1 — fake checksum literals (item #11).
# Any `checksum=` string containing a fake word is a stub.
run_rule \
  "fake_checksum" \
  "Fake checksum literals are CheckpointService-style stubs. Compute a real SHA-256 of the payload, or raise." \
  "checksum[[:space:]]*=[[:space:]]*[\"'][^\"']*\\b(mock|fake|dummy|placeholder|stub)\\b[^\"']*[\"']"

# Rule 2 — hardcoded GB-scale byte constants in service handlers (item #12).
# Real memory / capacity info must come from a backend probe, not a
# constructor literal.
run_rule \
  "hardcoded_gb_in_services" \
  "Hardcoded GB constants in a service handler are a diagnostics stub. Query the real backend." \
  "[0-9]+[[:space:]]*\\*[[:space:]]*1024[[:space:]]*\\*[[:space:]]*1024[[:space:]]*\\*[[:space:]]*1024" \
  distensor/hub/services distensor/cloud/services distensor/node/services

if (( fail == 0 )); then
  echo "✅ check_no_stubs: clean."
  exit 0
fi

echo "See plan/thoughts/claimed_vs_wired_audit.md for context. Add a rule here when a new stub shape is worth permanently banning."
exit 1
