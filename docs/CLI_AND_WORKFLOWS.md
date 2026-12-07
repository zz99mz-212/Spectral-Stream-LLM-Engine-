# Spectral-Stream-CPP v13.1 — Build, CLI Reference & Production Workflows

> Every CLI flag below is verified directly against the live C++20 source entrypoints (`src/*/*.cpp`) and `--help` outputs of v13.1.

---

## 1. Prerequisites & Build Instructions

### Required Toolchain (Linux x86_64)
- **Compiler:** `g++ >= 11` or `clang++ >= 14` with C++20 and `AVX2 / FMA / BMI2 / F16C` support (`-march` not required; flags `-mavx2 -mfma -mbmi2 -mf16c` are explicit).
- **Build System:** `cmake >= 3.20` + `make` or `ninja`.
- **Optional (Recommended):**
  - `libz3-dev` — enables `spectral-z3-verify` (`7/7` formal SMT proofs in `ctest`).
  - `libvulkan-dev` + `glslang-tools` — enables Vulkan 1.3 RDNA 2 GPU execution (`-DSPECTRAL_ENABLE_VULKAN=ON`).
  - `zip` + `unzip` — required only for `./scripts/export_colab_bundle.sh`.

### Standard Release Build (Zero Warnings Under `-Werror`)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build -j"$(nproc)"
```

### Enable Vulkan 1.3 (Local RX 6600) or Sanitizers
```bash
# With Vulkan 1.3 RDNA 2 compute backend
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPECTRAL_ENABLE_VULKAN=ON
cmake --build build -j"$(nproc)"

# AddressSanitizer / UndefinedBehaviorSanitizer build
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DSPECTRAL_ENABLE_ASAN=ON
cmake --build build-asan -j"$(nproc)"
```

### Run Full Automated Verification Gate (`6/6` CTest Suites)
```bash
ctest --test-dir build --output-on-failure
```
Runs:
1. `test_all` — `129/129` unit, integration, zero-alloc, Qronos dual-stream, DeepSeek sub-dim BPE propagation, and NASA `SWE-193` `FI-01..FI-12` tests.
2. `ks_gate_fast` — `micro_rd_harness --ablation --ks-gate` (real-weight Kill-Switch Gates).
3. `cpg_ricci_audit` — Clang AST + ORCA-GCN + Ricci CPG + `17/17` GLSL ABI verifier (`0` static HPC bugs).
4. `z3_formal_verify` — `7/7 UNSAT` Z3 SMT formal proofs (when `libz3-dev` is installed).
5. `hygiene_zero_python` — asserts `0` `.py` files in the repository.
6. `hygiene_single_hsum` — asserts exactly `1` canonical AVX2 `hsum256_ps` definition.

---

## 2. Binary Catalog (`15` C++20 Executables)

| Binary | Source | Primary Purpose |
| :--- | :--- | :--- |
| `spectral` | `src/cli/spectral_cli.cpp` | Unified top-level dispatcher CLI |
| `spectral-bake` | `src/bake/spectral_bake.cpp` | Streaming `.sstr v12` + `ESLB` Engram baker, merger, and `HonestAuditor` |
| `spectral-serve` | `src/serve/spectral_serve.cpp` | Zero-allocation OpenAI-compatible HTTP inference server (`--strict-real`) |
| `spectral-loop` | `src/train/spectral_loop.cpp` | `USLA-v2` (`.slop`) Floquet-Kuramoto loop adapter trainer & `LKS` gate |
| `spectral-eval` | `src/eval/spectral_eval.cpp` | DeepSeek parity suite, Clang AST Knowledge Graph, Ricci CPG & GLSL ABI audit |
| `spectral-bench` | `src/bench/spectral_bench.cpp` | Kernel microbenchmarks & AVX2/Vulkan parity verifier (`--verify-all`) |
| `spectral-e2e` | `src/e2e/spectral_e2e.cpp` | End-to-end bake -> archive -> load -> decode integration pipeline |
| `spectral-2000x` | `src/bench/spectral_2000x.cpp` | Extreme `2,000:1` frontier compression stress test |
| `spectral-dial` | `src/sim/spectral_dial.cpp` | Interactive rate-distortion / VRAM budget Pareto explorer |
| `spectral-sim` | `src/sim/spectral_sim.cpp` | Hardware memory-tier & RX 6600 latency simulator |
| `spectral-finetune` | `src/finetune/spectral_finetune.cpp` | Post-compression LoRA / BQ-LoRA / ARENAS QAT fine-tuning |
| `spectral-heal` | `src/finetune/spectral_heal.cpp` | `OnQ` dynamic-KL alpha healer for post-quantization drift recovery |
| `micro_rd_harness` | `benchmarks/micro_rd_harness/micro_rd_harness.cpp` | Hostile real-weight GGUF rate-distortion falsification harness (`M1–M6`, `KS-1..KS-7`) |
| `test_all` | `tests/test_all.cpp` | Complete `128`-test verification & fault-injection suite |
| `spectral-z3-verify` | `src/eval/spectral_z3_verify.cpp` | Optional Z3 SMT formal contract verifier (`7/7 UNSAT`) |

---

## 3. Verified CLI Flag Reference

### 3.1 `spectral-bake` (Streaming Baker, Merger & Auditor)

| Flag | Description |
| :--- | :--- |
| `--in <path>` | Input safetensors shard file or directory containing shards |
| `--out <path>` | Output `.sstr` archive path (published atomically via `.tmp -> fsync -> rename`) |
| `--mode <name>` | Compression mode: `frontier-loop`, `sub-qawm`, `qawm`, `mobe`, `qaw-v12`, `mpo-v12`, `cptc-v12` |
| `--ratio <float>` | Target compression ratio vs. FP16 (e.g., `2000`, `1000`, `500`, `320`, `50`) |
| `--vram-budget-mb <int>` | Hard VRAM budget in MiB for KKT dynamic BPW allocation (must be `<= 7680`) |
| `--total-vram-fp16-bytes <u64>` | Exact global FP16 VRAM-eligible byte denominator across all shards (for rolling per-layer bakes) |
| `--layers <spec>` | Subset to bake: `top`, `0`, `0-3`, `engram`, or `all` |
| `--stream-rows <int>` | Row chunk size for streaming `LB2J v3` top embedding/head factorization (default `4096`, keeps `VmHWM <= 450 MiB`) |
| `--calib-ids <path>` | Path to `SCALIDS1` real BPE token IDs file |
| `--calib-tokens <int>` / `--test-tokens <int>` | Strictly disjoint calibration vs. held-out OOS token counts |
| `--chain-calib <dir>` | Directory for cross-unit activation state chaining |
| `--dual-stream-calib` | Enable closed-loop Qronos dual-stream (`X_ref` + `X_hat`) calibration (`SCALST02`) |
| `--calib-activations <path>` | External activation dump override |
| `--save-loop-traj <path>` | Emit `USLATRJ1` middle-layer hidden trajectories for `spectral-loop` distillation |
| `--moe-clusters <int>` / `--moe-rank <int>` | `Sub-QAWM v2` cluster count (e.g., `4`) and shared basis rank (e.g., `96`–`128`) |
| `--zipf-kkt` | Enable real-router Zipf frequency KKT bit allocation across `384` MoE experts |
| `--joint-w1w3` | Amortize a single shared quantized input basis across paired `w1`/`w3` gate+up projections |
| `--kd-steps <int>` | Coordinate-descent / closed-loop knowledge distillation refinement steps |
| `--skip-engram` | Omit Engram tensors from `.sstr` (never placed in VRAM) |
| `--engram-slab <path>` | Output external 4KB-aligned `ESLB` slab path (`0 B` VRAM) |
| `--engram-mode <holo\|dense>` | `holo` (`ESLB v3` holographic @ `--engram-ratio`) or `dense` (`ESLB v2` @ `--engram-bits`) |
| `--engram-ratio <float>` / `--engram-bits <1\|2\|4\|8>` | Engram compression ratio (holographic) or bit-width (dense) |
| `--model-index <path>` / `--config <path>` | HuggingFace `model.safetensors.index.json` / `config.json` paths |
| `--kg-prior <path>` | Optional AST Knowledge Graph Ricci-curvature prior JSON |
| `--loop-adapter <path>` / `--loop-out <path>` / `--loop-budget-mb <int>` / `--loop-max <int>` | Inline or external `USLA-v2` loop adapter wiring |
| `--onq-heal` | Run `OnQ` post-quantization dynamic-KL alpha healing |
| `--probe` / `--profile-shard` | Inspect shard topology / memory profile without writing `.sstr` |
| `--resume` | Resume interrupted rolling bake using crash-safe journal |
| `--audit` / `--no-audit` / `--ks3-baselines` | Run `HonestAuditor` (strict byte-deserialized OOS metrics; optional KS-3 baseline comparison) |
| `--merge <a.sstr> <b.sstr> ... --out <merged.sstr>` | Merge per-unit `.sstr` parts into one unified archive with recomputed SHA-256 Merkle root |
| `--verify-merkle <path>` | Verify all per-tensor CRC32C checksums and canonical SHA-256 Merkle root |
| `--quiet` | Suppress verbose per-tensor progress logs |

### 3.2 `spectral-serve` (Zero-Alloc OpenAI HTTP Inference Server)

> **Note:** `spectral-serve` does not implement a `--help` exit flag; running it without `--self-test` or `--fdir-self-test` binds the HTTP listener immediately.

| Flag | Description |
| :--- | :--- |
| `--port <int>` | HTTP listen port (default `8080`, exposes `/v1/chat/completions`, `/v1/models`, `/health`) |
| `--sstr <path>` / `--model <path>` | Path to baked `.sstr v12` archive |
| `--config <path>` | Path to HuggingFace `config.json` |
| `--tokenizer <path>` | Path to HuggingFace `tokenizer.json` |
| `--engram-slab <path>` | External `ESLB v2/v3` Engram slab path (tiered in DDR4/NVMe, `0 B` VRAM) |
| `--loop-adapter <path>` / `--loop <path>` | Optional `.slop` (`USLA-v2`) Floquet-Kuramoto loop adapter |
| `--loop-depth <int>` | Maximum recursive loop passes $K$ |
| `--loop-cd <float>` | Loop-CD contrastive damping weight $\alpha$ |
| `--no-adaptive-halt` | Disable early halting in `USLA-v2` loop passes |
| `--strict-real` | **Production Coherence Guard:** hard-fail if any tensor falls back to synthetic weights (`fallback_tensors == 0` required) |
| `--cpu` / `--gpu` | Force AVX2 CPU or Vulkan 1.3 RDNA 2 GPU execution backend |
| `--self-test` | Run built-in zero-allocation & fallback-free runtime self-test and exit |
| `--fdir-self-test` | Run NASA `SWE-193` FDIR runtime fault-containment self-test and exit |

### 3.3 `spectral-loop` (`USLA-v2` Loop Adapter Distillation)

| Flag | Description |
| :--- | :--- |
| `--lks-gate` | Run all 5 Loop Kill-Switch Gates (`LKS-1..LKS-5`) and exit |
| `--attach-sstr <path>` | Base `.sstr` archive to attach `USLA-v2` adapter to |
| `--calib-trajectories <path>` | Real `USLATRJ1` layer-boundary trajectories captured during baking |
| `--out <path>` | Output `.slop` wire file |
| `--config <path>` | Model `config.json` |
| `--ratio <float>` / `--budget-mb <int>` | Target compression ratio and adapter budget in MiB (fits in `32 MiB` MALL or VRAM slab) |
| `--max-loops <int>` / `--branches <int>` / `--floquet-period <int>` | Floquet-Kuramoto recurrence depth, phase branches, and period |
| `--rank <int>` / `--epochs <int>` | Adapter rank and distillation epochs |
| `--bench-gguf <path>` / `--probe-dynamics` | Benchmark loop convergence or probe spectral radius dynamics |
| `--layers <int>` / `--hidden <int>` / `--first-k-dense <int>` | Synthetic architecture override for micro-probes |

### 3.4 `spectral-eval` (Parity, AST Knowledge Graph & Ricci CPG Auditor)

```bash
# DeepSeek-V4.1-Flash 7/7 architectural parity verification
./build/spectral-eval --deepseek-parity

# Full Clang Sema AST Knowledge Graph + Ricci CPG static HPC audit + 17/17 GLSL ABI check
./build/spectral-eval --kg-gnn --cpg-audit --glsl-abi --ast --repo . \
  --out build/kg_ast_v13.json \
  --out-audit build/cpg_ast_audit_v13.json \
  --html build/kg_v13.html
```
Additional flags: `--shard <path>` (inspect live safetensors shard), `--lsp`, `--llvm-mca`, `--logs <dir>`.

---

## 4. Production Workflows

### 4.1 Exporting a Clean Colab Upload Bundle (Zero `.git/`, Zero `.py`)
```bash
# Pure Bash script (or via CMake: cmake --build build --target export-colab-bundle)
./scripts/export_colab_bundle.sh
```
Atomically writes into `$HOME/Documents/` (or a custom directory passed as `$1`):
1. `spectral-stream-cpp-v13.1-frontier.zip` — clean repo tree minus `.git/` and `build/`, stamped with `.spectral_bundle_manifest.json` (`version`, `exported_epoch`, `git_commit`, `features`) so the Colab notebook always selects the newest verified code version even across Google Drive `(1).zip` duplicate renames.
2. `spectral_stream_v13_1_deepseek_v41_flash_frontier_colab.ipynb` — plain notebook ready for direct upload to Google Colab.

### 4.2 Rolling 46-Unit Bake on Colab High-RAM CPU (`$0` GPU Burn)
1. Upload `spectral-stream-cpp-v13.1-frontier.zip` to Google Drive (`/content/drive/MyDrive` or `/content/drive/MyDrive/spectral_stream_v12`) or directly to `/content/`.
2. Open `spectral_stream_v13_1_deepseek_v41_flash_frontier_colab.ipynb` in Colab with **CPU + High-RAM** (`51–89 GiB` RAM, `SPECTRAL_ALLOW_SMT=1`).
3. Leave `REPO_ZIP_NAME = "auto"` — Cell 1 inspects all candidate archives, verifies all 6 mandatory v13.1 C++ fixes directly in the archive contents, and selects the highest verified version automatically.
4. Select a profile (`frontier_2000x_dynamic` for `~760–950 MB` total / `~680 MB` VRAM, or `coherent_rx6600_2gb` for `~1.5–1.9 GB` golden coherence) and execute Cells 1 -> 7 sequentially.

### 4.3 Local Serving on Ryzen 7 2700X + AMD RX 6600 (`--strict-real`)
```bash
# 1. Verify Merkle integrity before deployment
./build/spectral-bake --verify-merkle deepseek-v41-flash-v13.1.sstr

# 2. Launch strict zero-fallback OpenAI-compatible server
./build/spectral-serve \
  --sstr deepseek-v41-flash-v13.1.sstr \
  --engram-slab deepseek-v41-flash-v12-engram-holo-r2000.engram.slab \
  --loop-adapter deepseek-v41-flash-usla-v2.slop \
  --config config.json \
  --tokenizer tokenizer.json \
  --gpu --strict-real --port 8080
```
