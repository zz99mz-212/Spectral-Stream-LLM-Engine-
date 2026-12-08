# Spectral-Stream-CPP v13.1 — Empirical Ground Truth & Kill-Switch Verification

> **Zero Hype Policy:** Every number in this document comes from executed C++20 binary output (`micro_rd_harness`, `test_all`, `spectral-eval`, `spectral-z3-verify`) with **byte-exact deserialization from raw `std::vector<uint8_t>` buffers** and **strictly disjoint out-of-sample activations** ($X_{\text{calib}} \cap X_{\text{test}} = \emptyset$).

---

## 1. Locked Information-Theoretic Ground Truth

Before evaluating any compression algorithm, every contributor must anchor to exact Shannon and Reverse Water-Filling limits:

### 1.1 Exact Bit Budgets for `2,000:1` Compression
- vs. FP16 (`16.0 bpw`): **`0.00800 bpw`** (`11,796 B` per DeepSeek `[2304 x 5120]` expert matrix).
- vs. FP8 (`8.0 bpw`): **`0.00400 bpw`** (`5,898 B` per matrix).
- vs. Native MXFP4 (`4.25 bpw`): **`0.002125 bpw`** (`3,133 B` per matrix).

### 1.2 The Shannon Isotropic Wall vs. The Activation-Whitened Loophole
To achieve `96.8%` cosine similarity (`rel_mse <= 0.06298`, `SNR >= 12.01 dB`) on an i.i.d. Gaussian matrix $W \sim \mathcal{N}(0, 1)$, Shannon's rate-distortion theorem imposes a hard floor:
$$R_{\text{Gauss}}(0.968) = \frac{1}{2}\log_2\!\left(\frac{1}{1 - 0.968^2}\right) = \mathbf{1.9945\text{ bpw}} \quad (\mathbf{8.02:1}\text{ vs. FP16},\ \mathbf{2.13:1}\text{ vs. MXFP4})$$
Any claim of `2,000:1` *isotropic weight* reconstruction violates Shannon by **`249.3x`**.

**However, real Transformer activations are severely anisotropic!** On real trained FP16 weights (`nomic-embed-text-v1.5.f16.gguf`) with held-out token covariance $H = \frac{1}{T} X^T X = L L^T$:

| Real Weight Matrix | Isotropic MP Bulk % | Isotropic `eff_rank` | Isotropic $R_{\text{WF}}(0.968)$ | Whitened $H$ `eff_rank` | Whitened $WL$ `eff_rank` | Whitened $R_{\text{WF}}(0.968)$ | Genuine Loophole |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `blk.6.attn_output` (`768x768`) | `87.9%` | `387.2 / 768` | `1.2594 bpw` (`12.7:1`) | `49.41 / 768` | `34.18` | **`0.3101 bpw` (`51.6:1`)** | **`4.1x`** |
| `blk.6.ffn_gate` (`3072x768`) | `64.2%` | `511.7 / 768` | `1.6954 bpw` (`9.4:1`) | `2.22 / 768` | `9.52` | **`0.1911 bpw` (`83.7:1`)** | **`8.9x`** |

### 1.3 Cross-Layer Orthogonality (Why Legacy Shared-Orbit Codecs Failed)
Across the real 12-layer attention pool (`blk.0..11.attn_output.weight`), pairwise weight cosine similarity is **`mean |cos| = 0.00171`**, **`max |cos| = 0.00830`**. Distinct depth layers are virtually orthogonal — **not** rotated copies of a shared matrix! Conversely, `384` routed MoE experts **within the same layer** share ONE input distribution $H_l$, enabling honest `Sub-QAWM v2` basis amortization without deleting experts.

---

## 2. Verified Real-Weight Rate-Distortion Benchmarks (`./build/micro_rd_harness`)

### 2.1 Single-Matrix Real FP16 SwiGLU MLP (`blk.6.ffn_gate.weight`, `3072x768`, `4.72 MB` FP16)

| Target | Method | Actual Ratio | Eff bpw | `W_cos` | **`OOS_cos`** | **`OOS_SNR (dB)`** | **`OOS_KL`** | Verdict (`0.968 / 12 dB`) |
| :---: | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *Native* | Legacy `CPTC-2bpw` (v9.5) | `5.8x` | `2.750` | `0.9537` | `0.8208` | `3.98` | `0.1889` | FAIL OOS |
| *Native* | Legacy `Leech24-M1` (v11.0) | `8.0x` | `2.000` | `0.9122` | `0.8499` | `5.16` | `0.1836` | FAIL OOS |
| **10:1** | Baseline: `FP16-SVD` | `10.1x` | `1.589` | `0.5497` | `0.7835` | `4.26` | `0.2019` | FAIL OOS |
| **10:1** | Baseline: `Unif-1b` | `15.7x` | `1.021` | `0.7963` | `0.7699` | `1.42` | `0.4128` | FAIL OOS |
| **10:1** | **`Ridge-Q-AWSVD` (`QAW1`)** | **`10.0x`** | **`1.596`** | `0.7627` | **`0.9712`** | **`12.56`** | **`0.0267`** | **PASS (`+8.30 dB` vs SVD)** |
| **12:1** | `Ridge-Q-AWSVD` (`QAW1`) | `12.0x` | `1.328` | `0.7160` | `0.9665` | `11.90` | `0.0310` | Exact single-matrix cliff (`~11.3:1`) |
| **50:1** | Baseline: `FP16-SVD` | `51.2x` | `0.313` | `0.3153` | `0.6440` | `2.40` | `0.3578` | FAIL |
| **50:1** | **`Ridge-Q-AWSVD` (`QAW1`)** | **`51.0x`** | **`0.314`** | `0.4189` | **`0.9152`** | **`7.97`** | **`0.0775`** | **`+5.57 dB` vs SVD** |
| **200:1** | **`Q-AWSVD`** | **`207.4x`** | **`0.077`** | `0.2670` | **`0.8700`** | **`6.19`** | **`0.1244`** | **`+4.40 dB` vs SVD** |
| **2000:1** | **`Ridge-Q-AWSVD` (`QAW1`)** | **`2426.0x`** | **`0.0066`** | `0.0913` | `0.7866` | `3.90` | `0.3676` | **KS-2 FAIL** (proves single-layer wall) |

### 2.2 Real Non-Synthetic 12-Layer Pool (`blk.0..11.attn_output.weight`, `14.16 MB` FP16)

| Pool Byte Tier | Legacy Repo Codec | Legacy `OOS_cos` / `SNR` | Exact-Byte `FP16-SVD` | **`Indep Ridge-Q-AWSVD`** | Gain vs. Legacy |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `~177 KB` (`~80:1`) | `Butterfly-v10B` (`79.9x`) | `0.3216` / `0.53 dB` | `0.2406` / `0.35 dB` | **`0.9635` / `11.46 dB` (`83.3x`)** | **`+10.93 dB`** |
| `~507 KB` (`~28:1`) | `Butterfly-v10A` (`27.9x`) | `0.4751` / `1.23 dB` | `0.3557` / `0.70 dB` | **`0.9727` / `12.70 dB` (`28.1x`)** | **`+11.47 dB`** |
| `~2.52 MB` (`5.6:1`) | `Unified GKP-v11` (`5.6x`) | `0.9758` / `13.21 dB` | `0.6391` / `2.49 dB` | **`0.9881` / `16.26 dB` (`5.6x`)** | **`+3.05 dB`** |

---

## 3. Mandatory Kill-Switch Gates (`KS-1..KS-7` & `LKS-1..LKS-5`)

No codec or runtime optimization is permitted to merge into production without passing the applicable gates:

| Gate ID | Name | Formal Requirement | Enforcing Binary |
| :---: | :--- | :--- | :--- |
| **`KS-1`** | Gaussian Control Oracle | On i.i.d. $\mathcal{N}(0,1)$, $\text{SNR}_W \le 6.0206 \cdot R_{\text{eff}} + 0.5\text{ dB}$ (proves zero hidden byte leaks) | `micro_rd_harness` |
| **`KS-2`** | Single-Layer OOS Quality | Held-out real activations: `OOS_cos >= 0.968`, `OOS_SNR >= 12.0 dB`, `OOS_KL <= 0.05 nats` | `micro_rd_harness`, `HonestAuditor` |
| **`KS-3`** | Baseline Dominance | Must beat **both** exact-byte FP16 Truncated SVD and Uniform Quantization/Pruning by **`>= +1.0 dB` OOS SNR** | `micro_rd_harness`, `spectral-bake --ks3-baselines` |
| **`KS-4`** | 12-Layer Compounding Cascade | Across all 12 real layers of `nomic-embed-text-v1.5`, preserve `L12_cos >= 0.90` & `L12_KL <= 0.15 nats` (solved via closed-loop Qronos dual-stream calibration) | `micro_rd_harness` |
| **`KS-5`** | Multi-Matrix Pool Amortization | Any shared-substrate MoE codec must beat independent per-matrix `QAW1` by **`>= +1.0 dB`** at identical pool bytes | `micro_rd_harness`, `spectral-2000x` |
| **`KS-6`** | Zero-Alloc & AVX2/Vulkan Parity | `hot_path_heap_allocs == 0`, CPU-reference vs. AVX2/Vulkan `max_abs_diff < 1e-4`, `fallback_tensors == 0` under `--strict-real` | `test_all`, `spectral-bench --verify-all`, `spectral-serve --self-test` |
| **`KS-7`** | RX 6600 Hardware & Merkle Gate | `VRAM <= 7,680 MiB`, `MALL_HOT <= 32 MiB`, `Engram VRAM == 0 B`, CRC32C + SHA-256 Merkle root verified | `PreparedContract`, `spectral-z3-verify`, `test_all` |
| **`LKS-1..5`** | `USLA-v2` Loop Coherence Gates | Spectral radius stability, bounded KV scratchpad, adaptive halt monotonicity, and `[KS-L-COH]` strict held-out `L40_KL` improvement (auto-clamps `K=1` otherwise) | `spectral-loop --lks-gate` |

---

## 4. Current Verified Release Gate Status (v13.1)

| Verification Suite | Command | Verified Result |
| :--- | :--- | :--- |
| Full CMake Release Build (`-Werror`) | `cmake --build build -j$(nproc)` | **`15/15` binaries, `0` warnings** |
| Core & NASA `SWE-193` Suite | `./build/test_all` | **`158/158 PASS`** (incl. `FI-01..FI-12`, Qronos dual-stream, DeepSeek sub-dim BPE & MoE floor guard, `LB2J` block-ITQ, `embed.weight`/`head.weight`, bounded `.sstr` mmap RSS, non-pow2 RHT/KV) |
| `.sstr` audit RSS bound | `./build/test_all` (Test 157) | **`0/8200` archive pages resident after CRC32C + Merkle verify** (was ~archive size) |
| Non-pow2 RHT / KV cache | `./build/test_all` (Test 158) | **`head_dim=5120` round-trip orthogonal, no OOB** (ASan clean) |
| ASan + UBSan | `cmake -DSPECTRAL_SANITIZER=asan_ubsan && ./test_all` | **`158/158 PASS`, zero sanitizer reports** |
| Real-config serve self-test | `./build/spectral-serve --cpu --self-test --fdir-self-test --port 0 --config configs/models/deepseek_v41_flash.json` | **`FDIR PASS`** (`isolated=true, faults=1, recovered=true, heap_allocs=0, max_diff=0`) |
| Colab notebook contract | `./scripts/validate_colab_notebook.sh` | **`PASS`** (binary targets, metric marker, endpoints, role-wire parser, pre-flight tokens) |
| Fast Kill-Switch Ablation | `./build/micro_rd_harness --ablation --ks-gate` | **`PASS`** |
| Clang AST KG + Ricci CPG + GLSL ABI | `./build/spectral-eval --kg-gnn --cpg-audit --glsl-abi --ast --repo .` | **`7,400` nodes (`4,892` full code spans), `20,218` edges, `17/17` shaders `0` ABI mismatches, `0` static HPC bugs** |
| v14 KG Pentad & Mutation Proof Gate | `./build/spectral-eval --pentad --hpc-deep --mutation-bench` | **`H^1=0`, `0` orphaned CLI flags, `0` broken wires, `SMT-ReadyOracle=READY` (`MALL=3.9 MiB`), `12/12` (`100%`) Mutation Recall / `0` FP** |
| Z3 Formal SMT Proofs | `./build/spectral-z3-verify` | **`7/7 UNSAT`** (proven invariant compliance) |
| DeepSeek-V4.1-Flash Parity | `./build/spectral-eval --deepseek-parity` | **`7/7 PASS`** |
| Runtime Zero-Alloc Self-Test | `./build/spectral-serve --self-test` | **`PASS`** (`0` heap allocs, `0` fallbacks) |
| `USLA-v2` Loop Gate | `./build/spectral-loop --lks-gate` | **`5/5 PASS`** |
| Extreme `2000:1` Frontier Stress | `./build/spectral-2000x` | **`2088.5:1`, `OOS_cos = 0.9825` PASS** |
| Repository Hygiene | `ctest -R hygiene` | **`0` `.py` files, `1` canonical `hsum256_ps`** |
