#!/usr/bin/env bash
# Enforce cross-link discipline between published docs and dev-notes/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

for tool in find grep; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: check_doc_links.sh requires '$tool'" >&2
    exit 2
  fi
done

fail=0

# grep exits 0 on a match and 1 on no match. Any other status is an error.
check_absent() {
  local pattern="$1"
  local path="$2"
  local message="$3"
  shift 3
  local hits=""
  local status=0

  hits=$(grep -rnHIE ${1+"$@"} -e "$pattern" "$path") || status=$?
  case "$status" in
    0)
      echo "ERROR: $message"
      printf '%s\n' "$hits"
      fail=1
      ;;
    1) ;;
    *)
      echo "ERROR: grep failed with status $status in $path" >&2
      exit 2
      ;;
  esac
}

# Structural invariant: internal folder names must not exist under docs/.
forbidden=$(find docs -type d \( \
  -name plans -o -name investigations -o -name reviews \
  -o -name tech_notes -o -name archive -o -name references \
\))
if [[ -n "$forbidden" ]]; then
  echo "ERROR: docs/ must not contain internal-only directories:"
  printf '%s\n' "$forbidden"
  fail=1
fi

check_absent 'dev-notes/' docs 'published docs/ must not reference dev-notes/' \
  --include='*.md' --include='*.rst' --exclude-dir=_build --exclude-dir=notebooks

check_absent 'dev-notes/' normix 'normix/ docstrings must not reference dev-notes/'
check_absent 'dev-notes/' README.md 'README.md must not reference dev-notes/'

# Legacy internal paths must not appear in tracked agent-facing files.
LEGACY_PATTERN='docs/(plans|tech_notes|investigations|reviews|archive|references)/'
for path in AGENTS.md .cursor/rules .agents/skills; do
  if [[ -e "$path" ]]; then
    check_absent "$LEGACY_PATTERN" "$path" "$path still references legacy docs/ internal paths"
  fi
done

if [[ "$fail" -ne 0 ]]; then
  exit 1
fi

echo "Cross-link checks: OK"
