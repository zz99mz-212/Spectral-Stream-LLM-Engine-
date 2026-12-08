# Spectral-Stream-CPP v13.1 — Pure C++20 AVX2 + RDNA 2 Vulkan LLM Compression & Inference Engine

Zero-dependency, pure **C++20 (AVX2/FMA/BMI2/F16C)** + **Vulkan 1.3 GLSL 4.60 (RDNA 2 Wave32)** compression R&D, streaming baker, formal auditor, and zero-allocation inference engine engineered to run frontier-class MoE models (`deepseek-ai/DeepSeek-V4.1-Flash-1017`, `763.2B` params / `510 GB` on disk) on consumer hardware (**Ryzen 7 2700X / 64 GB DDR4 / 8 GB RX 6600** — zero Python, zero cloud A100/H100 burn).

---

## License & Commercial Royalty Summary (Source-Available Dual License)

> **Important:** Spectral-Stream-CPP is **Source-Available Dual-Licensed** (not OSI-approved Open Source).

| Tier | License | Eligibility | Royalty |
| :--- | :--- | :--- | :---: |
| **Community / Indie / Research** | [`LICENSE`](LICENSE) (`SS-SAPL v1.0`) | Individuals, academic labs, non-profits, and commercial entities whose **Aggregated Group ARR** is strictly `<= $1,000,000 USD` (including all Affiliates `>=25%`, Brother-Sister controlled groups, UBOs, acting-in-concert clusters, and upstream beneficiaries) | **\$0** |
| **Inference Providers & Model Labs (> \$1M ARR)** | [`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md) (`SS-CRL v1.0`) | Any Inference Provider, Model Lab, or Corporate Umbrella / Acting-in-Concert Group exceeding **\$1,000,000 USD ARR** (including offline-baked `.sstr` / `.engram.slab` / `.slop` artifacts) | **10.0% of Aggregated Covered Gross Revenue / ARR** (zero COGS deductions) |
| **External Contributors** | [`CLA.md`](CLA.md) (`SS-CLA v1.0`) | All pull requests must include `Signed-off-by:` and `CLA-Accepted: SS-CLA-1.0` | Mandatory |

See [`docs/LICENSING_STRATEGY.md`](docs/LICENSING_STRATEGY.md) for the complete 7-layer Anti-Splitting Threat Model Matrix and [`docs/OPERATION_NEEDLE_BUBBLE.md`](docs/OPERATION_NEEDLE_BUBBLE.md) for the Private-Core / Public-Shell hardening roadmap.

---

## Why This Repo Exists: Challenging Both Industry Dogma & Compression Hype

We reject **two competing illusions** in LLM compression:

1. **Industry Dogma ("Sub-2-Bit Hits a Wall at 8:1; Buy More H100s"):** Standard PTQ optimizes isotropic Euclidean MSE $\|W - \hat{W}\|_F^2$, hitting Shannon's i.i.d. wall at **`1.9945 bpw` (`8.02:1` vs. FP16)** for `96.8%` cosine (`12.01 dB` SNR). **Real Transformer activations are NOT isotropic:** on real trained FP16 weights (`nomic-embed-text-v1.5`), empirical activation covariance $H = \frac{1}{T} X^T X$ has an effective rank of just **`2.22 / 768`** entering SwiGLU FFN and **`49.41 / 768`** entering attention output — creating a genuine **`4.1x–8.9x` operator-space loophole** (`51.6:1` to **`83.7:1`** reverse water-filling ceiling!).
2. **Compression Hype (Unfalsified `2,000:1` Claims & Circular Synthetic Tests):** Our hostile information-theoretic audit ([`docs/VERIFICATION_AND_KILLSWITCHES.md`](docs/VERIFICATION_AND_KILLSWITCHES.md)) proved that earlier v5–v11 claims relied on synthetic copy-cat matrices, in-sample metrics, or destructive pruning. Every v13.1 codec is serialized to raw bytes, deserialized cold, and evaluated strictly out-of-sample ($X_{\text{calib}} \cap X_{\text{test}} = \emptyset$) under mandatory Kill-Switch Gates **`KS-1..KS-7`**.

---

## Verified v13.1 Release Gate Status

- **Pure C++20 + GLSL 4.60:** `0` Python files (`PY_COUNT == 0`), `1` canonical AVX2 horizontal sum (`HSUM_COUNT == 1`), `0` compiler warnings under `-Werror` across **`15/15` binaries**.
- **CMake / CTest Suite (`7/7 PASS`):**
  - `test_all`: **`129/129 PASS`** (incl. NASA `SWE-193` `FI-01..FI-12`, Qronos dual-stream `SCALST02`, DeepSeek `kv_norm`/`q_norm` `layer_D` isolation + intra-layer sub-dim real BPE propagation + MoE floor guard + `RouterGate` MALL cap fix, Block-Diagonal Joint-ITQ `LB2J v3`, `0`-alloc `forward_token_zero_alloc`, exact `embed.weight` / `head.weight` role classification).
  - `ks_gate_fast`: **`PASS`** (`micro_rd_harness --ablation --ks-gate`).
  - `cpg_ricci_audit`: **`PASS`** (`7,400` Clang AST nodes, `20,218` edges, full line spans & excerpts, `17/17` GLSL 4.60 shaders `0` ABI mismatches, `LDS <= 6,336 B <= 8,192 B`, **`0` static HPC bugs**).
  - `pentad_readiness_and_mutation`: **`PASS`** (`v14` KG Pentad: `Sheaf-BugNet` `H^1=0`, `Vlasov-HPCNet` + `llvm-mca znver1`, `CTQW-RivalNet`, `Betti-WiringNet` `0` orphaned CLI flags / `0` broken wire flows, `SMT-ReadyOracle` `DeepSeek-V4.1-Flash` **`READY`** with `MALL=3.9 MiB <= 32 MiB`, and **`12/12` = `100%` Recall / `0` FP** Mutation Benchmark).
  - `z3_formal_verify`: **`7/7 UNSAT`** formal SMT invariant proofs.
  - `hygiene_zero_python` & `hygiene_single_hsum`: **`PASS`**.
- **Runtime & Frontier Smoke Gates:** `spectral-eval --deepseek-parity` (`7/7`), `spectral-bench --verify-all`, `spectral-serve --self-test` (`0` heap allocs, `0` fallbacks), `spectral-loop --lks-gate` (`5/5`), `spectral-2000x` (`2088.5:1`, `OOS_cos = 0.9825`).

---

## Verified Real-Weight Empirical Frontier (`nomic-embed-text-v1.5.f16.gguf`)

### Single-Matrix Real FP16 SwiGLU MLP (`blk.6.ffn_gate.weight`, `3072x768`, `4.72 MB` FP16)

| Target Ratio | Method | Actual Ratio | Eff bpw | `W_cos` | **`OOS_cos`** | **`OOS_SNR (dB)`** | **`OOS_KL`** | Verdict (`0.968 / 12 dB`) |
| :---: | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *Native* | Legacy `CPTC-2bpw` (v9.5) | `5.8x` | `2.750` | `0.9537` | `0.8208` | `3.98` | `0.1889` | Fails OOS |
| *Native* | Legacy `Leech24-M1` (v11.0) | `8.0x` | `2.000` | `0.9122` | `0.8499` | `5.16` | `0.1836` | Fails OOS |
| **10:1** | Baseline: `FP16-SVD` | `10.1x` | `1.589` | `0.5497` | `0.7835` | `4.26` | `0.2019` | Fails OOS |
| **10:1** | **`Ridge-Q-AWSVD` (`QAW1`)** | **`10.0x`** | **`1.596`** | `0.7627` | **`0.9712`** | **`12.56`** | **`0.0267`** | **PASS (`+8.30 dB` vs. SVD)** |
| **50:1** | **`Ridge-Q-AWSVD` (`QAW1`)** | **`51.0x`** | **`0.314`** | `0.4189` | **`0.9152`** | **`7.97`** | **`0.0775`** | **`+5.57 dB` vs. SVD** |
| **200:1** | **`Q-AWSVD`** | **`207.4x`** | **`0.077`** | `0.2670` | **`0.8700`** | **`6.19`** | **`0.1244`** | **`+4.40 dB` vs. SVD** |

### Real Non-Synthetic 12-Layer Pool (`blk.0..11.attn_output.weight`, `14.16 MB` FP16, Pairwise `|cos| = 0.00171`)

| Pool Byte Tier | Legacy Repo Codec | Legacy `OOS_cos` / `SNR` | Exact-Byte `FP16-SVD` | **`Indep Ridge-Q-AWSVD`** | Gain vs. Legacy |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `~177 KB` (`~80:1`) | `Butterfly-v10B` (`79.9x`) | `0.3216` / `0.53 dB` | `0.2406` / `0.35 dB` | **`0.9635` / `11.46 dB` (`83.3x`)** | **`+10.93 dB`** |
| `~507 KB` (`~28:1`) | `Butterfly-v10A` (`27.9x`) | `0.4751` / `1.23 dB` | `0.3557` / `0.70 dB` | **`0.9727` / `12.70 dB` (`28.1x`)** | **`+11.47 dB`** |
| `~2.52 MB` (`5.6:1`) | `Unified GKP-v11` (`5.6x`) | `0.9758` / `13.21 dB` | `0.6391` / `2.49 dB` | **`0.9881` / `16.26 dB` (`5.6x`)** | **`+3.05 dB`** |

---

## Quick Build & Verification

```bash
# 1. Configure & build all 15 C++20 binaries (0 warnings under -Werror)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build -j"$(nproc)"

# 2. Run full 6-suite CTest verification gate
ctest --test-dir build --output-on-failure

# 3. Export clean Colab upload bundle (repo minus .git/ & build/ + plain notebook)
./scripts/export_colab_bundle.sh
```

---

## Documentation Map

| Document | Contents |
| :--- | :--- |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | System architecture, AST KG map (`7,399` nodes / `20,190` edges), 3-tier memory contract, `17` GLSL shaders, Mermaid diagrams |
| [`docs/CLI_AND_WORKFLOWS.md`](docs/CLI_AND_WORKFLOWS.md) | Exact CLI reference for all `15` binaries, CMake build presets, rolling Colab baking, local RX 6600 `--strict-real` serving |
| [`docs/BINARY_FORMATS.md`](docs/BINARY_FORMATS.md) | Byte-exact wire specs (`SSTRv012`, `QAW1` v2, `QWM1`/`QWE1`, `LB2J` v3, `MPO2`, `RDEQ`, `ESLB` v2/v3, `SLOP` v2, `SCALST02`) |
| [`docs/VERIFICATION_AND_KILLSWITCHES.md`](docs/VERIFICATION_AND_KILLSWITCHES.md) | Empirical Shannon/water-filling bounds, `nomic-embed` tables, `KS-1..KS-7`, `LKS-1..LKS-5`, Z3 SMT & NASA `SWE-193` results |
| [`docs/FRONTIER_MATH_AND_PHYSICS.md`](docs/FRONTIER_MATH_AND_PHYSICS.md) | Five falsifiable frontier R&D algorithms (Free-Prob MP, Symplectic Vlasov-Poisson, MERA-MoE, Ollivier-Ricci, Floquet-Tropical) |
| [`docs/FRONTIER_PROGRAM_V25.md`](docs/FRONTIER_PROGRAM_V25.md) | v25 program: raw-material-first method, independent verification, falsifiable physics/math directions, metabolic-governor architecture |
| [`docs/LICENSING_STRATEGY.md`](docs/LICENSING_STRATEGY.md) | 7-layer Anti-Splitting Threat Model Matrix, `CLA.md` copyright chain, CPA audit playbook, IP counsel checklist |
| [`docs/OPERATION_NEEDLE_BUBBLE.md`](docs/OPERATION_NEEDLE_BUBBLE.md) | Anti-ripoff Private-Core / Public-Shell repo split, hardened binary SDK (`libneedle_core.so`), Ed25519 attestation & watermarking |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Onboarding guide, mandatory `CLA-Accepted: SS-CLA-1.0` sign-off, engineering contract, pre-PR verification commands |
| [`AGENTS.md`](AGENTS.md) | Internal engineering contract, hardware envelopes, and locked axioms |
