#!/usr/bin/env bash
# Static contract check for the Colab notebook: catches renamed binaries,
# stale metric markers/endpoints and mismatched log parsers BEFORE a run.
# Pure shell + jq + grep (no Python, per the zero-Python repository contract).
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NB="${1:-$REPO_ROOT/notebooks/spectral_stream_v13_1_deepseek_v41_flash_frontier_colab.ipynb}"

if ! command -v jq >/dev/null 2>&1; then
    echo "SKIP: jq not installed"
    exit 0
fi
if [[ ! -f "$NB" ]]; then
    echo "FAIL: notebook not found: $NB"
    exit 1
fi

FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
ok()   { echo "  ok: $*"; }

jq empty "$NB" 2>/dev/null || { echo "FAIL: invalid notebook JSON"; exit 1; }
SRC="$(jq -r '[.cells[].source[]?] | join("")' "$NB")"

# 1. Zero-Python repository contract.
PY_COUNT="$(find "$REPO_ROOT" -name '*.py' -not -path '*/.git/*' | wc -l)"
[[ "$PY_COUNT" -eq 0 ]] && ok "zero .py files in repo" || fail "$PY_COUNT .py files in repo"

# 2. Every binary the notebook names must still be a CMake target.
BINS="$(printf '%s\n' "$SRC" | grep -oE '"(spectral-[a-z0-9-]+|test_all|test_e2e_subprocess|micro_rd_harness)"' | tr -d '"' | sort -u)"
for b in $BINS; do
    if grep -qE "add_spectral_bin\($b[ )]|add_executable\($b[ )]" "$REPO_ROOT/CMakeLists.txt"; then
        ok "binary target exists: $b"
    else
        fail "notebook references missing CMake target: $b"
    fi
done

# 3. The metrics snapshot marker must match what spectral-serve actually prints.
if grep -q 'marker = "telemetry snapshot:"' <<<"$SRC"; then
    if grep -q 'telemetry snapshot:' "$REPO_ROOT/src/serve/spectral_serve.cpp"; then
        ok "metrics marker matches spectral-serve stdout"
    else
        fail "notebook marker 'telemetry snapshot:' not emitted by spectral-serve"
    fi
fi

# 4. No HTTP call to the non-existent /v1/metrics route (self-test stdout only).
if grep -qE 'urlopen\(.*127\.0\.0\.1:\{port\}/v1/metrics' <<<"$SRC"; then
    fail "notebook calls http://.../v1/metrics (server only serves /metrics)"
else
    ok "no HTTP call to non-existent /v1/metrics route"
fi

# 5. Role-wire parser must key off the 'Wire=' token printed by the merger.
if grep -q 'role_wire_pat = re.compile' <<<"$SRC"; then
    if grep -q 'entries=.*Wire=' <<<"$SRC"; then
        ok "role-wire regex matches merger 'entries=... Wire=' format"
    else
        fail "role-wire regex does not match merger output format"
    fi
fi

# 6. Pre-flight gate must keep a real RSS ceiling and parse the watchdog line.
for token in 'PREFLIGHT_MAX_RSS_MIB' 'Peak Process VmHWM' 'Process Peak RSS (VmHWM)'; do
    if grep -qF "$token" <<<"$SRC"; then ok "pre-flight token present: $token"; else fail "pre-flight token missing: $token"; fi
done

echo
if [[ "$FAILS" -eq 0 ]]; then
    echo "PASS: Colab notebook contract checks"
    exit 0
fi
echo "$FAILS contract check(s) failed"
exit 1
