#!/usr/bin/env bash
# Spectral-Stream-CPP v24.0.0-frontier — Atomic Colab Upload Bundle Exporter (Pure Bash, Zero Python)
# Produces:
#   1. <OUT_DIR>/spectral-stream-cpp-v24.0.0-frontier.zip  (entire repo minus .git/ and build/)
#   2. <OUT_DIR>/spectral_stream_v13_1_deepseek_v41_flash_frontier_colab.ipynb (plain notebook)
# Default OUT_DIR is "$HOME/Documents" (override via first argument).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${1:-${HOME}/Documents}"

BUNDLE_VERSION="24.0.0-frontier"
ZIP_NAME="spectral-stream-cpp-v24.0.0-frontier.zip"
NB_NAME="spectral_stream_v13_1_deepseek_v41_flash_frontier_colab.ipynb"
NB_SRC="${REPO_ROOT}/notebooks/${NB_NAME}"

ZIP_DEST="${OUT_DIR}/${ZIP_NAME}"
NB_DEST="${OUT_DIR}/${NB_NAME}"

command -v zip >/dev/null 2>&1 || { echo "ERROR: 'zip' not found in PATH" >&2; exit 1; }
command -v unzip >/dev/null 2>&1 || { echo "ERROR: 'unzip' not found in PATH" >&2; exit 1; }

if [[ ! -f "${REPO_ROOT}/CMakeLists.txt" ]]; then
    echo "ERROR: CMakeLists.txt not found at ${REPO_ROOT}" >&2
    exit 1
fi
if [[ ! -f "${NB_SRC}" ]]; then
    echo "ERROR: Notebook not found at ${NB_SRC}" >&2
    exit 1
fi

# ------------------------------------------------------------------------------
# Pre-Bundle CI Gate 1: Zero-Python Repository Contract
# Explicitly verify zero .py files in include/, src/, shaders/, tests/, and whole repo.
# ------------------------------------------------------------------------------
for CHECK_DIR in include src shaders tests; do
    if [[ -d "${REPO_ROOT}/${CHECK_DIR}" ]]; then
        DIR_PY_COUNT="$(find "${REPO_ROOT}/${CHECK_DIR}" -name '*.py' -print | wc -l)"
        if [[ "${DIR_PY_COUNT}" -ne 0 ]]; then
            echo "ERROR: [CI-GATE] Found ${DIR_PY_COUNT} .py file(s) inside ${CHECK_DIR}/; refusing to package." >&2
            exit 1
        fi
    fi
done

PY_COUNT="$(find "${REPO_ROOT}" -path "${REPO_ROOT}/.git" -prune -o -name '*.py' -print | wc -l)"
if [[ "${PY_COUNT}" -ne 0 ]]; then
    echo "ERROR: [CI-GATE] Found ${PY_COUNT} .py file(s) in repository; refusing to package." >&2
    exit 1
fi
echo "[CI-GATE] Zero-Python check PASS (include/, src/, shaders/, tests/, repo == 0 .py files)."

# ------------------------------------------------------------------------------
# Pre-Bundle CI Gate 2: hygiene_single_hsum == 1
# ------------------------------------------------------------------------------
HSUM_COUNT="$(grep -rn 'inline float hsum256' "${REPO_ROOT}/include/spectral/" | wc -l | tr -d '[:space:]')"
if [[ "${HSUM_COUNT}" -ne 1 ]]; then
    echo "ERROR: [CI-GATE] hygiene_single_hsum FAILED (expected 1 canonical 'inline float hsum256' in include/spectral/, found ${HSUM_COUNT})." >&2
    exit 1
fi
echo "[CI-GATE] hygiene_single_hsum == 1 PASS."

# ------------------------------------------------------------------------------
# Pre-Bundle CI Gate 3: spectral-eval --pentad --mutation-bench (34/34 mutations)
# Enforced whenever build/spectral-eval exists.
# ------------------------------------------------------------------------------
EVAL_BIN="${REPO_ROOT}/build/spectral-eval"
if [[ -x "${EVAL_BIN}" ]]; then
    echo "[CI-GATE] Running ${EVAL_BIN} --pentad --kg-gan --mutation-bench (requiring 34/34 mutations caught)..."
    PENTAD_CFG="${REPO_ROOT}/configs/models/deepseek_v41_flash.json"
    PENTAD_ARGS=(--pentad --kg-gan --mutation-bench --repo "${REPO_ROOT}")
    if [[ -f "${PENTAD_CFG}" ]]; then
        PENTAD_ARGS+=(--model-config "${PENTAD_CFG}" --vram-budget-mb 2304)
    fi
    PENTAD_LOG="$(mktemp "${TMPDIR:-/tmp}/spectral_pentad_ci.XXXXXX.log")"
    if ! "${EVAL_BIN}" "${PENTAD_ARGS[@]}" > "${PENTAD_LOG}" 2>&1; then
        tail -n 40 "${PENTAD_LOG}" >&2
        rm -f "${PENTAD_LOG}"
        echo "ERROR: [CI-GATE] spectral-eval --pentad --kg-gan --mutation-bench exited non-zero; refusing to package." >&2
        exit 1
    fi
    if ! grep -Eq '(34\s*/\s*34|mutations_caught[^0-9]*34)' "${PENTAD_LOG}"; then
        tail -n 40 "${PENTAD_LOG}" >&2
        rm -f "${PENTAD_LOG}"
        echo "ERROR: [CI-GATE] spectral-eval --pentad --mutation-bench did not report 34/34 mutations caught; refusing to package." >&2
        exit 1
    fi
    rm -f "${PENTAD_LOG}"
    echo "[CI-GATE] spectral-eval --pentad --kg-gan --mutation-bench 34/34 mutations PASS."
else
    echo "[CI-GATE] Note: ${EVAL_BIN} not found (no local build/); skipping mutation-bench execution."
fi

# Verify notebook targets this exact ZIP_NAME
if ! grep -Fq "${ZIP_NAME}" "${NB_SRC}"; then
    echo "ERROR: Notebook ${NB_NAME} does not reference ${ZIP_NAME}!" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"

STAGE_TMP="$(mktemp -d "${TMPDIR:-/tmp}/spectral_export.XXXXXX")"
ZIP_TMP="${OUT_DIR}/.${ZIP_NAME}.tmp.$$"
NB_TMP="${OUT_DIR}/.${NB_NAME}.tmp.$$"

cleanup() {
    rm -rf "${STAGE_TMP}" "${ZIP_TMP}" "${NB_TMP}"
}
trap cleanup EXIT

# Create clean top-level folder 'spectral-stream-cpp' minus .git/, build/, and temp artifacts
STAGE_REPO="${STAGE_TMP}/spectral-stream-cpp"
mkdir -p "${STAGE_REPO}"

(
    cd "${REPO_ROOT}"
    tar --exclude='./.git' \
        --exclude='./.git/*' \
        --exclude='./build' \
        --exclude='./build/*' \
        --exclude='./.cache' \
        --exclude='./.cache/*' \
        --exclude='*.tmp' \
        --exclude='*.tmp.*' \
        --exclude='*.swp' \
        --exclude='.DS_Store' \
        --exclude='__pycache__' \
        -cf - .
) | tar -xf - -C "${STAGE_REPO}"

# Double-check zero .git and zero .py inside staged tree
if [[ -e "${STAGE_REPO}/.git" ]]; then
    echo "ERROR: .git leaked into staged archive!" >&2
    exit 1
fi
STAGED_PY="$(find "${STAGE_REPO}" -name '*.py' | wc -l)"
if [[ "${STAGED_PY}" -ne 0 ]]; then
    echo "ERROR: ${STAGED_PY} .py file(s) leaked into staged archive!" >&2
    exit 1
fi

# Stamp immutable bundle version manifest (pure JSON, zero Python) so Colab's
# notebook reliably detects the newest code version regardless of Drive renames "(1).zip" or FUSE mtimes.
EXPORT_EPOCH="$(date -u +%s)"
EXPORT_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
GIT_SHORT="$(git -C "${REPO_ROOT}" rev-parse --short=12 HEAD 2>/dev/null || echo "nogit")"
GIT_DIRTY="false"
if [[ -n "$(git -C "${REPO_ROOT}" status --porcelain 2>/dev/null || true)" ]]; then
    GIT_DIRTY="true"
fi
cat > "${STAGE_REPO}/.spectral_bundle_manifest.json" <<EOF
{
  "schema": "spectral-bundle-v1",
  "schema_version": "${BUNDLE_VERSION}",
  "version": "${BUNDLE_VERSION}",
  "version_tuple": [24, 0, 0],
  "zip_name": "${ZIP_NAME}",
  "exported_utc": "${EXPORT_UTC}",
  "exported_epoch": ${EXPORT_EPOCH},
  "git_commit": "${GIT_SHORT}",
  "git_dirty": ${GIT_DIRTY},
  "ci_gates": {
    "zero_python_repo": true,
    "hygiene_single_hsum": ${HSUM_COUNT},
    "mutation_bench_required": "34/34"
  },
  "features": [
    "trained_rgat_8_relation_categories",
    "clang_ast_multi_tu_compile_commands",
    "clangd_lsp_callhierarchy",
    "real_sha256_kg_prior_v2",
    "derigged_wgan_gp_r1_physics_grad",
    "closed_loop_colab_kg_telemetry",
    "dual_stream_calib",
    "zipf_kkt",
    "joint_w1w3",
    "streaming_top_rows",
    "on_expert_done_evict",
    "qronos_dual_telemetry",
    "exact_embed_head_role",
    "sub_dim_bpe_calib",
    "moe_floor_guard",
    "router_mall_cap_guard",
    "kg_v18_octad_28_mutants",
    "live_sv_gamma_priors",
    "free_prob_mp_shrink",
    "rmt_full_spectrum_guard",
    "moe_rank_cap_guard",
    "pontryagin_bit_bank_signed",
    "zvocab_zvc1",
    "zvocab_calib_handoff",
    "zvocab_streaming_audit",
    "mera_moe",
    "symplectic_floquet",
    "multimodel_agnostic",
    "strict_real",
    "colab_xet_unconditional_purge",
    "colab_engram_disk_guard_1_25x_8gib",
    "colab_run_version_header_guard",
    "colab_nonblocking_log_tail",
    "colab_local_nvme_staging",
    "colab_atomic_checkpoint_jsonl"
  ]
}
EOF

# Build zip atomically
(
    cd "${STAGE_TMP}"
    zip -rq -9 "${ZIP_TMP}" "spectral-stream-cpp"
)

# Verify archive integrity, zero .git entries, zero .py entries, and CMakeLists.txt presence
# Capture listing once (avoids SIGPIPE/141 race with `set -o pipefail` + `grep -q` on Colab!)
unzip -tq "${ZIP_TMP}"
ZIP_LIST="$(unzip -Z1 "${ZIP_TMP}")"
if grep -Eq '(^|/)\.git(/|$)' <<< "${ZIP_LIST}"; then
    echo "ERROR: .git entry found inside generated zip!" >&2
    exit 1
fi
if grep -Eq '\.py$' <<< "${ZIP_LIST}"; then
    echo "ERROR: .py entry found inside generated zip!" >&2
    exit 1
fi
if ! grep -Fxq "spectral-stream-cpp/CMakeLists.txt" <<< "${ZIP_LIST}"; then
    echo "ERROR: spectral-stream-cpp/CMakeLists.txt missing from zip!" >&2
    exit 1
fi

# Atomic publish both zip and plain notebook into OUT_DIR
cp -f "${NB_SRC}" "${NB_TMP}"
mv -f "${ZIP_TMP}" "${ZIP_DEST}"
mv -f "${NB_TMP}" "${NB_DEST}"

ZIP_SIZE="$(du -h "${ZIP_DEST}" | awk '{print $1}')"
NB_SIZE="$(du -h "${NB_DEST}" | awk '{print $1}')"
ZIP_SHA="$(sha256sum "${ZIP_DEST}" | awk '{print $1}')"
NB_SHA="$(sha256sum "${NB_DEST}" | awk '{print $1}')"
ZIP_FILES="$(unzip -Z1 "${ZIP_DEST}" | wc -l)"

echo "================================================================================"
echo "Spectral-Stream-CPP ${BUNDLE_VERSION} Colab Bundle Exported Successfully"
echo "================================================================================"
echo "  Repo Zip : ${ZIP_DEST}"
echo "             size=${ZIP_SIZE} | entries=${ZIP_FILES} | sha256=${ZIP_SHA:0:16}... (.git=0, .py=0)"
echo "  Notebook : ${NB_DEST}"
echo "             size=${NB_SIZE} | sha256=${NB_SHA:0:16}... (targets ${ZIP_NAME})"
echo "================================================================================"
echo "Next steps:"
echo "  1. Upload '${ZIP_NAME}' to Google Drive (MyDrive/ or MyDrive/spectral_stream_v12/)."
echo "  2. Upload '${NB_NAME}' into Google Colab and run Cell 1."
