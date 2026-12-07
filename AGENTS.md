# AGENTS.md — Spectral-Stream-CPP Engineering Contract

This file defines the non-negotiable engineering rules, hardware envelopes, **empirically verified information-theoretic ground truth**, locked kill-switches, codebase map, and frontier R&D priorities for **Spectral-Stream-CPP** (currently **v11.0 R&D**, `0` compiler warnings, `0` Python files; note: `tests/test_all.cpp` currently has `2` known legacy v11 failures on `HEAD` — Tests 84 & 85 — documented below and in [RD_VERDICT.md](docs/RD_VERDICT.md)).

---

## 1. Mission, Frontier Axioms & Empirical Ground Truth

**Spectral-Stream-CPP** is a pure **C++20 (AVX2/FMA/BMI2/F16C)** + **Vulkan 1.3 GLSL 4.60 (RDNA 2 Wave32)** compression, baking, auditing, and inference engine engineered to run frontier-class MoE models on consumer hardware by **challenging both mainstream industry dogma and unverified internal heuristics with raw math and byte-exact experiments**.

### 1.1 Primary Target Checkpoint (`deepseek-ai/DeepSeek-V4.1-Flash-1017`)
- **Real Disk Footprint**: **`510 GB` (`476 GiB`)** across `48` safetensors shards (`~763.2B` total params: `551.9B` backbone + `196.6B` Engram).
  - **Routed MoE Experts**: **`~296 GB`** (`40` layers × `384` routed experts/layer = `15,360` experts, `46,080` projection matrices of `[2304 × 5120]`, Top-6 active, native 4-bit MXFP4 @ `4.25 bpw`, `18.80 MB`/expert; `1,103.8 GB` if FP16).
  - **Engram Conditional Memory**: **`~203 GB`** (`196.6B` params, native FP8; 2 layers, near-i.i.d. 256-D Gaussian rows — **cannot** be low-rank shared; must be tiered to DDR4/NVMe via `--skip-engram`).
  - **Dense Backbone**: **`~11 GB`** (CSA2 + SWA attention, shared experts, mHC, norms, embeddings, vision, MTP heads, native FP8).
  - **KV Cache**: **`890 bytes/token`** native FP4 MLA (`< 1 GB` for 1M context).

### 1.2 Locked Information-Theoretic Ground Truth (From Hostile Audit & `build/micro_rd_harness`)
All sessions MUST operate from these **exact, measured numbers** (see [THESIS_AND_REDTEAM.md](docs/THESIS_AND_REDTEAM.md) and [RD_VERDICT.md](docs/RD_VERDICT.md)):

- **Exact Bit Budget of `2,000:1`**:
  - vs. FP16 (`16.0 bpw`): **`0.00800 bpw`** (`11,796 B` per `[2304 × 5120]` matrix).
  - vs. FP8 (`8.0 bpw`): **`0.00400 bpw`** (`5,898 B` per matrix).
  - vs. Native MXFP4 (`4.25 bpw`): **`0.002125 bpw`** (`3,133 B` per matrix).
- **Shannon Isotropic Wall at `96.8%` Cosine (`rel_mse <= 0.06298`, `SNR >= 12.01 dB`)**:
  - For i.i.d. Gaussian weights: $R_{\text{Gauss}}(0.968) = \frac{1}{2}\log_2(1/(1-0.968^2)) = \mathbf{1.9945\text{ bpw}}$ (**`8.02:1` vs FP16**, **`2.13:1` vs MXFP4**). `2,000:1` isotropic weight reconstruction violates Shannon by **`249.3×`**.
- **Measured Real-Weight Spectral Oracles (`nomic-embed-text-v1.5.f16.gguf`, Real Trained FP16 Weights + Strictly Disjoint Out-of-Sample Token Activations `X_test`)**:
  - **Real Attention (`blk.6.attn_output.weight`, `768×768`)**:
    - Isotropic $W$: `87.9%` in Marchenko–Pastur bulk, `eff_rank = 387.2/768`, Reverse Water-Filling $R_{\text{WF}}(0.968) = \mathbf{1.2594\text{ bpw}}$ (**`12.7:1`**).
    - **Activation-Whitened $W L$ ($H = X^T X/T$)**: `H_eff_rank = 49.41/768`, `WL_eff_rank = 34.18`, $R_{\text{WF}}(0.968) = \mathbf{0.3101\text{ bpw}}$ (**`51.6:1`** — a **`4.1×`** genuine physical loophole!).
  - **Real SwiGLU MLP (`blk.6.ffn_gate.weight`, `3072×768`)**:
    - Isotropic $W$: `64.2%` in MP bulk, `eff_rank = 511.7/768`, $R_{\text{WF}}(0.968) = \mathbf{1.6954\text{ bpw}}$ (**`9.4:1`**).
    - **Activation-Whitened $W L$**: `H_eff_rank = 2.22/768`, `WL_eff_rank = 9.52`, $R_{\text{WF}}(0.968) = \mathbf{0.1911\text{ bpw}}$ (**`83.7:1`** — an **`8.9×`** genuine physical loophole!).
  - **Real Non-Synthetic 12-Layer Pool (`blk.0..11.attn_output.weight`)**:
    - Pairwise `|cos(W_i, W_j)|`: **`mean = 0.00171`**, **`max = 0.00830`** (virtually orthogonal — NOT rotated copies of a shared matrix!).

### 1.3 Dual-Front Axiom Challenge (The Values We Are Pushing)
We simultaneously reject **two false narratives**:
1. **Reject Internal Physics-Washing & Circular Tests**:
   - **Never** validate on synthetic matrices that are `75%–99.96%` identical copies of a shared base (as legacy `tests/test_all.cpp` Tests 71, 76, 77, 79, 85 did).
   - **Never** evaluate functional cosine **in-sample** on calibration activations `X_calib` (as `UnifiedGkpGroupV11::fit_group` currently does).
   - **Never** count destructive expert deletion (REAP 50%) as compression ratio or omit `.sstr` / rANS (`560 B`) / FP16 `diag_warp` / `uint32_t` CSR header bytes from reported ratios.
   - **Never** dress 4th-order kurtosis rotation harmonics as "Riemannian sectional curvature" or column RMS as a "Fisher metric".
2. **Reject Mainstream Industry Dogma ("Sub-2-Bit Hits a Wall at 8:1; Buy H100s")**:
   - Mainstream PTQ (GPTQ/AWQ/IQ4/CPTC/Leech) optimizes isotropic weight MSE and fails below `~2 bpw` (`CPTC-2bpw` at `5.8:1` scored only `OOS_SNR = 3.98 dB` on real `ffn_gate`).
   - By attacking **Axiom 2 (Operator-Space Fidelity under Activation Metric $H$)** AND **Axiom 3 (Rank–Precision Joint Water-Filling)** simultaneously, our new **`Ridge-Q-AWSVD` (`QAW1`)** kernel **crushes both industry baselines and legacy repo codecs** on real trained weights:
     - **Real `ffn_gate` at `10.0:1` (`1.60 bpw`)**: `OOS_cos = 0.9712`, `OOS_SNR = 12.56 dB`, `OOS_KL = 0.0267 nats` (**`+8.30 dB` over FP16-SVD**, **`+11.14 dB` over Quantization**, **`+8.58 dB` over `CPTC-2bpw` at `42%` fewer bytes**!).
     - **Real `ffn_gate` at `51.0:1` (`0.31 bpw`)**: `OOS_cos = 0.9152`, `OOS_SNR = 7.97 dB` (**`+5.57 dB` over FP16-SVD**, **`+7.34 dB` over Pruning**).
     - **Real `12-layer attn_output` pool at `28.1:1` (`0.57 bpw`)**: `OOS_cos = 0.9727`, `OOS_SNR = 12.70 dB`, `OOS_KL = 0.0274` (**`+11.47 dB` over `Butterfly-v10A`**, **`+12.00 dB` over FP16-SVD**!).
     - **Real `12-layer attn_output` pool at `83.3:1` (`0.19 bpw`)**: `OOS_cos = 0.9635`, `OOS_SNR = 11.46 dB` (**`+10.93 dB` over `Butterfly-v10B`**!).
     - **Real `12-layer attn_output` pool at `5.6:1`**: `OOS_cos = 0.9881`, `OOS_SNR = 16.26 dB` (**`+3.05 dB` over `Unified GKP-v11`** at identical bytes!).

### 1.4 The 4 True-Frontier R&D Priorities (Next Session Action Contract)
Do **NOT** invest cycles scaling falsified codecs (`Butterfly-v10` orbits, `HyperManifold` 1-bit deltas, `Leech-24` Mode 1, `GKP-v11` `uint32_t` CSR). Focus all R&D and production porting on:
1. **Port `Ridge-Q-AWSVD` (`QAW1`) to Production C++20/AVX2/Vulkan**: Tikhonov-damped activation whitening ($H_\lambda = H_{\text{cal}} + 0.03\bar{h}I$) + Block-RHT + rate-allocated 1/2/3/4-bit Lloyd-Max factors + greedy $H$-metric deflation (`10–12:1` MLP, `28–83:1` Attn @ `>= 0.968` OOS; `25–50:1` MoE fits 551.9B DeepSeek MoE into `22–44 GB` DDR4!).
2. **Solve Kill-Switch KS-4 (12-Layer Compounding Cascade — Currently `L12_cos = 0.6713 < 0.90`)**:
   - Implement **Closed-Loop Sequential Error-Compensated Calibration**: fit Layer $l$'s $\hat{W}_l$ against the *actually compressed* activations $\hat{X}^{(l)}$ from Layers `0..l-1` ($\min_{\hat{W}_l} \|\hat{X}^{(l)}\hat{W}_l^T - X_{\text{ref}}^{(l)}W_l^T\|_F^2$).
   - Replace diagonal-only whitening on wide `down_proj` (`[D × F]`) with **Nyström / Randomized-Subspace Full-Covariance $H$-Whitening** + **SwiGLU Jacobian weighting**.
3. **Exploit Same-Layer MoE Shared Input Basis ($V_l$ Amortization) on Real MoE Checkpoints**:
   - Distinct depth layers are orthogonal (`|cos|=0.0017`), so cross-layer weight sharing fails — **but** `384` routed experts *inside the same MoE layer* share ONE input covariance $H_l$! Sharing a single quantized input basis $V_l \in \mathbb{R}^{r_{\text{in}} \times N}$ (`384×` amortized) + compact `Q-AWSVD` per-expert output cores is the honest mathematical path to **`100:1–500:1`** on MoE without deleting experts.
4. **Push Beyond Single-Layer Reverse Water-Filling (`500:1–2,000:1` True Frontier)**:
   - Single-layer operator matching hits a hard information-theoretic wall around `50:1–84:1` (`0.19–0.31 bpw`). Reaching `500:1–2,000:1` (`0.008 bpw`) requires **breaking Axiom 2 completely**: recursive depth weight sharing (`RLT + STARS`) + end-to-end logit-manifold distillation (`OnQ` Dynamic KL) where depth layers share a generative weight operator rather than storing independent per-layer matrices.

---

## 2. Target Hardware & Compute Constraints

All design decisions must respect the owner's actual hardware and zero-waste compute policy:

1. **Local Workstation (Primary Target)**:
   - **CPU**: AMD Ryzen 7 2700X (`8C/16T`, Zen+, AVX2/FMA/BMI2/F16C, 32 KB L1d/core, 512 KB L2/core, 16 MB L3).
   - **RAM**: **64 GB DDR4** (`56 GiB` safe pinned budget for hot Engram tables & cold expert tiers).
   - **GPU**: AMD Radeon RX 6600 (`gfx1032`, RDNA 2, **8 GB GDDR6 / `7.5 GiB` strict safe VRAM cap**, `224 GB/s` bandwidth, Vulkan 1.3 Wave32 — never spill into RADV GTT!).
   - **Storage**: NVMe SSD (cold Engram tail & cold `.sstr` shards).
2. **Cloud / Colab Policy (Zero Expensive GPU Waste)**:
   - **DO NOT** suggest A100/H100 rentals, paid cloud GPU clusters, or external teacher runs.
   - All baking, factorization, auditing, and testing must run **100% on CPU** (local Ryzen 7 2700X or **Colab CPU mode**, which is fast and free of GPU unit burn).
   - If GPU acceleration is ever explicitly requested, target only the owner's included Colab Pro **T4 (16 GB)** or **L4 (24 GB)** — never A100+.

---

## 3. Hard Non-Negotiable Rules & Mandatory Kill-Switches

1. **Zero Python in the Repository**:
   - Never add `.py` files anywhere in the repo (`find . -name '*.py' | wc -l` MUST be `0`).
   - All codecs, micro-harnesses, bakers, auditors, benchmarks, and inference runtimes must be pure **C++20** or **GLSL 4.60**.
2. **Zero Compiler Warnings**:
   - Every binary must compile cleanly with **zero warnings** under:
     ```bash
     g++ -std=c++20 -O3 -mavx2 -mfma -mbmi2 -mf16c -Wall -Wextra -Wpedantic -Iinclude -pthread
     ```
3. **Mandatory 5 Kill-Switch Gates (No Codec Earns Production Wiring Without Passing KS-1 & KS-3!)**:
   - **KS-1 (Gaussian Control Oracle)**: On i.i.d. $\mathcal{N}(0,1)$, $\text{SNR}_W \le 6.0206 \cdot R_{\text{eff}} + 0.5\text{ dB}$ (proves zero byte-accounting leaks).
   - **KS-2 (Single-Layer Quality Gate)**: Strictly out-of-sample on held-out real activations `X_test`: `OOS_cos >= 0.968`, `OOS_SNR >= 12.0 dB`, `OOS_KL <= 0.05 nats`.
   - **KS-3 (Baseline Dominance Gate)**: Must beat **both** Exact FP16 Truncated SVD and Uniform Quantization / Sparse Pruning by **`>= +1.0 dB` OOS SNR** at the **exact same serialized byte budget** (deserialized strictly from raw byte buffer!).
   - **KS-4 (Multi-Layer Compounding Gate)**: On all 12 real layers of `nomic-embed-text-v1.5.f16.gguf`, preserve `L12_cos >= 0.90` and `L12_KL <= 0.15 nats`.
   - **KS-5 (Multi-Matrix Pool Gate)**: Any shared-substrate codec must beat independent per-matrix `Ridge-Q-AWSVD` by **`>= +1.0 dB`** on real non-synthetic weights at identical pool bytes.
4. **Production-First Wiring (Only AFTER Passing Micro-Harness KS-1 & KS-3)**:
   - Wire surviving codecs end-to-end across: `manifest.hpp`, `sstr_archive.hpp` (serialize + bake + `--audit`), `spectral_bake.cpp`, `full_model_runner.hpp`, `vk_rdna2_ctx.hpp` + `shaders/*.comp`, and `tests/test_all.cpp`.
5. **Honest Metrics & Mathematical Rigor**:
   - Always serialize to an actual `std::vector<uint8_t>`, destroy encoder state, deserialize strictly from bytes, and report exact `raw_bytes / serialized_bytes` (both vs FP16 and vs native MXFP4/FP8), `W_cos`, `SNR_W`, **out-of-sample** `OOS_cos`, `OOS_SNR`, and `OOS_KL`.
   - **Reject on classical hardware**: $O(2^N)$ classical statevector VQC/Quantum-Train and QPU-only Floquet `DTC-QRC`.
6. **Tesseract Governance Invariants (`include/spectral/tesseract/`)**:
   - Preserve deterministic canonical SHA-256 hashing (`-0.0 == +0.0`), fail-closed CRC32C + Merkle tamper quarantine, atomic archive publication (`.tmp` → rename), CPU-reference-first vs. AVX2 parity receipts (`max_abs_diff < 1e-4`), and bounded VRAM/DRAM budgets.

---

## 4. Repository Architecture Map

```text
spectral-stream-cpp/
├── docs/
│   ├── THESIS_AND_REDTEAM.md              # Phase 1-2: Hostile audit, exact bit math, axiom loopholes, locked KS-1..KS-5
│   └── RD_VERDICT.md                      # Phase 5: Complete M1-M6 real-weight empirical tables & PASS/FAIL rulings
├── benchmarks/micro_rd_harness/
│   ├── gguf_reader.hpp                    # Zero-dependency C++20 GGUF v2/v3 reader for real FP16 Transformer weights
│   ├── linalg_exact.hpp                   # Exact double-precision Householder+QL SVD, Cholesky, MP & R_WF oracles
│   ├── codecs_and_pivots.hpp              # Byte-exact FP16-SVD, Quant/Prune, Q-AWSVD (Pivot 1), Ridge-Q-AWSVD (Pivot 2)
│   └── micro_rd_harness.cpp               # Full M1-M6 falsification & rate-distortion curve runner (10:1..2000:1)
├── include/spectral/
│   ├── manifest.hpp                       # CompressionFormat (0..14), PlacementTier, PreparedContract VRAM gate
│   ├── aligned_arena.hpp                  # 64B cache-line aligned bump arena (zero decode-loop heap allocs)
│   ├── engram_cache.hpp                   # 2-bit Bloom row cache for DDR4/NVMe tiered Engram tables
│   ├── honest_metrics.hpp                 # SNR, W_cos, MatVec_cos, KL divergence metrics
│   ├── compression/                       # Cross-layer manifold, CSA2 KV pool, PlasmaSherry, REAP, LittleBit2
│   ├── io/                                # safetensors_reader.hpp, sstr_archive.hpp (.sstr v2 + --audit), nvme_uring_slab.hpp
│   ├── kernels/                           # avx2_cptc_trellis, avx2_leech24_llvq, avx2_rans, avx2_sherry, ccx_threadpool
│   ├── physics/                           # butterfly_stacked_v10, unified_gkp_v11, riemannian_manifold_codec, rlt_lla, kashin
│   ├── runtime/                           # full_model_runner.hpp, vk_rdna2_ctx.hpp, openai_http_server.hpp
│   └── tesseract/                         # Canonical SHA-256, 12D coords, receipts, root & covenant authority
├── shaders/                               # RDNA 2 Wave32 GLSL 4.60 shaders (cptc, butterfly, gkp, leech24, sherry, etc.)
├── src/                                   # bake/, bench/, eval/, serve/, sim/, train/
└── tests/test_all.cpp                     # End-to-end test suites (Note: v11 Tests 84 & 85 fail on HEAD — see RD_VERDICT.md)
```

---

## 5. Standard Build, Verification & R&D Harness Commands

```bash
mkdir -p build
# Build & run Hostile Micro R-D Harness (0 warnings required; tests real FP16 nomic-embed-text-v1.5 weights)
g++ -std=c++20 -O3 -mavx2 -mfma -mbmi2 -mf16c -Wall -Wextra -Wpedantic -Iinclude -pthread \
  benchmarks/micro_rd_harness/micro_rd_harness.cpp -o build/micro_rd_harness
./build/micro_rd_harness                   # Full M1-M6 rate-distortion sweep (10:1..2000:1)
./build/micro_rd_harness --tail-only       # Fast M4 cliff (10x-30x) + M5 real 12L pool + M6 12L cascade

# Build core engine binaries (0 warnings required)
g++ -std=c++20 -O3 -mavx2 -mfma -mbmi2 -mf16c -Wall -Wextra -Wpedantic -Iinclude -pthread tests/test_all.cpp -o build/test_all
g++ -std=c++20 -O3 -mavx2 -mfma -mbmi2 -mf16c -Wall -Wextra -Wpedantic -Iinclude -pthread src/bake/spectral_bake.cpp -o build/spectral-bake
g++ -std=c++20 -O3 -mavx2 -mfma -mbmi2 -mf16c -Wall -Wextra -Wpedantic -Iinclude -pthread src/bench/spectral_bench.cpp -o build/spectral-bench

# Mandatory hygiene & verification checks
find . -name '*.py' | wc -l                # MUST be 0
./build/test_all                           # Check legacy + new suites (fix or retire failing v11 Tests 84 & 85)
```

---

## 6. Agent Working Checklist Before Marking Any Task Done

- [ ] Zero `.py` files anywhere in the repo.
- [ ] All modified binaries compile with **0 warnings** under `-std=c++20 -O3 -mavx2 -mfma -mbmi2 -mf16c -Wall -Wextra -Wpedantic`.
- [ ] Every new codec passes **KS-1** (Gaussian control) and **KS-3** (beats FP16-SVD and Quant/Prune by `>= +1.0 dB` OOS on real weights) in `build/micro_rd_harness` BEFORE full-engine wiring.
- [ ] Multi-layer changes are verified against **KS-4** (`M6` 12-layer real cascade) with strictly disjoint `X_calib` vs `X_test`.
- [ ] VRAM footprint respects the **7.5 GiB RX 6600** safe ceiling (`PreparedContract::validate`), and Engram tables remain tiered off VRAM (`--skip-engram` / DDR4+NVMe).
- [ ] All reported numbers (`SNR`, `W_cos`, `OOS_cos`, `OOS_KL`, actual serialized byte ratios) come directly from executed binary output — never estimates, in-sample evaluations, or synthetic-copy circular tests.

---

## v12.0 Release Gate Status (Verified by Independent Hostile Verifier)
- **Test Suite:** `105/105 PASS` (`test_all`, Tests `1..105` incl. NASA `SWE-193` `FI-01..FI-12` and `0`-alloc `forward_token_zero_alloc`).
- **Binaries:** `13/13` compile with `0` warnings under `-std=c++20 -O3 -mavx2 -mfma -mbmi2 -mf16c -Wall -Wextra -Wpedantic -Werror`.
- **Hygiene:** `PY_COUNT == 0`, `HSUM_COUNT == 1`, `TMP8_SPILLS == 0`, `14/14` GLSL 4.60 shaders `LDS <= 6,336 B <= 8,192 B`.
- **Kill-Switch Gates:** `KS-1..KS-7` wired & verified (`micro_rd_harness --ablation --ks-gate`, `spectral-bench --verify-all`, `spectral-eval --deepseek-parity`).
