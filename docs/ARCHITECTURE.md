# Spectral-Stream-CPP v13.1 — System Architecture

> **Source-of-Truth Grounding:** All counts, symbol maps, shader ABI tables, and topology invariants in this document are extracted directly from the live C++20 AST Knowledge Graph (`build/kg_ast_v13.json`: `7,399` AST nodes, `20,190` edges, `87` headers, `15` sources, `17` GLSL 4.60 shaders, `0` static HPC bugs) and `CMakeLists.txt`.

---

## 1. Architectural Philosophy & Design Constraints

**Spectral-Stream-CPP** is a zero-Python, zero-framework **C++20 (AVX2/FMA/BMI2/F16C)** + **Vulkan 1.3 GLSL 4.60 (RDNA 2 Wave32)** compression, baking, auditing, and inference engine designed around four non-negotiable engineering axioms:

1. **Operator-Space Compression Over Isotropic MSE:** Rather than compressing raw weights under Euclidean Frobenius norm $\|W - \hat{W}\|_F^2$ (which hits Shannon's i.i.d. wall at `1.9945 bpw` / `8.02:1`), the baker whitens every linear operator against real empirical input covariance $H_\lambda = \frac{1}{T} X^T X + \lambda \bar{h} I$, exploiting the low effective rank of real Transformer activations (`4.1x–8.9x` genuine information-theoretic loophole).
2. **Hard Hardware Memory Contracts (`PreparedContract`):** Every tensor's placement tier (`VRAM_MALL_HOT`, `VRAM_SLAB`, `DDR4_PINNED`, `NVME_URING_SLAB`) and scratch footprint is validated at load time before a single decode token executes. On the primary target GPU (**AMD RX 6600**, `8 GB` GDDR6), total VRAM is strictly capped at **`7,680 MiB` (`7.5 GiB`)** with **`<= 32 MiB`** Infinity Cache (`MALL_HOT`) residency to guarantee **zero RADV GTT spill**.
3. **Zero-Allocation Hot Decode Loop:** `FullModelRunnerV12::forward_token_zero_alloc` executes entirely inside a pre-allocated 64-byte-aligned bump arena (`AlignedArena`), verified under live `malloc`/`new` interposition to perform **`0` heap allocations** per token.
4. **Fail-Closed Cryptographic & Scientific Governance (Tesseract + NASA `SWE-193`):** Every `.sstr` archive carries per-tensor hardware CRC32C checksums, a canonical SHA-256 Merkle root (`-0.0 == +0.0`), and atomic `.tmp -> fsync -> rename` publication. No codec is wired to production without passing Kill-Switch Gates **`KS-1` through `KS-7`**.

---

## 2. Target Hardware Envelope

| Subsystem | Local Workstation Target | Cloud Baker Target (Colab High-RAM CPU) |
| :--- | :--- | :--- |
| **CPU** | AMD Ryzen 7 2700X (`8C/16T` Zen+, AVX2/FMA/BMI2/F16C, `32 KB` L1d / `512 KB` L2 / `16 MB` L3) | Intel Xeon `8–12` vCPU (`AVX2/FMA/BMI2/F16C`, `SPECTRAL_ALLOW_SMT=1`) |
| **System RAM** | `64 GB` DDR4 (`56 GiB` safe pinned cap for `embed.weight` + `ESLB` Engram LRU) | `51–89 GiB` RAM (strict baker process cap: `VmHWM <= 900 MiB`, target `<= 450 MiB`) |
| **GPU** | AMD Radeon RX 6600 (`gfx1032`, RDNA 2 Wave32, `8 GB` GDDR6, `224 GB/s`, `32 MiB` MALL) | CPU-only (`$0` cloud GPU burn) |
| **Storage** | NVMe SSD (raw Linux `io_uring` syscalls, zero `liburing-dev` dependency) | Local ephemeral SSD (`/content/shard_stage`) + Google Drive persistence |

### Primary Target Checkpoint: `deepseek-ai/DeepSeek-V4.1-Flash-1017`
- **Disk Footprint:** `510.29 GB` (`476 GiB`) across `48` safetensors shards (`~763.2B` total parameters).
- **Routed MoE Experts:** `40` layers × `384` routed experts/layer = `15,360` experts (`46,080` matrices of `[2304 x 5120]`, Top-6 active, native OCP MXFP4 @ `4.25 bpw`, `~296 GB` on disk, `1,103.8 GB` FP16 equivalent).
- **Engram Conditional Memory:** `196.6B` parameters across 2 layers (native FP8, `~203 GB` on disk; near-i.i.d. 256-D rows). Strictly tiered off VRAM into external `ESLB v2/v3` slabs (`DDR4_PINNED` / `NVME_URING_SLAB`, **`0 B` VRAM**).
- **Dense Backbone:** `~11 GB` native FP8 (`CSA2 + SWA` attention, shared experts, `mHC` Sinkhorn residual routing, `RMSNorm`, `embed.weight` `[129280 x 5120]`, `head.weight` `[129280 x 5120]`, vision/MTP heads).
- **KV Cache:** `890 bytes/token` native FP4 MLA/CSA2 (`< 1 GB` at 1M context).

---

## 3. End-to-End Dataflow Diagrams

### 3.1 Streaming Rolling Baker Pipeline (`spectral-bake`)

```mermaid
flowchart LR
    SHARDS["48 Safetensors Shards<br/>(Native MXFP4 / FP8 / BF16)"] --> READER["StreamingSafetensorsReader<br/>(64B mmap + MADV_DONTNEED)"]
    READER --> TOPO["TensorTopologyTag<br/>(embed.weight / head.weight / MoE / Engram)"]
    TOPO --> ALLOC["DynamicBpwAllocator<br/>(KKT Water-Filling + 7.5 GiB Gate)"]
    CALIB["SCALIDS1 Real BPE IDs<br/>+ SCALST02 Dual-Stream (X_ref, X_hat)"] --> BAKER["StreamingBakerV12"]
    ALLOC --> BAKER
    BAKER --> DENSE["Dense / Attn: QAW1 v2<br/>(Tikhonov H_lambda + Block-RHT + Qronos)"]
    BAKER --> MOE["384-Expert MoE: Sub-QAWM v2 (QWM1/QWE1)<br/>(Shared Joint w1/w3 Basis + Zipf KKT)"]
    BAKER --> EMB["Top Embeddings: LB2J v3<br/>(Streaming Row-Chunked Joint-ITQ)"]
    BAKER --> ENG["Engram 196.6B: ESLB v2/v3<br/>(External 4KB-Aligned Slab, 0 B VRAM)"]
    DENSE --> SSTR["Atomic .sstr v12 Archive<br/>(128B HDR + CRC32C + SHA-256 Merkle)"]
    MOE --> SSTR
    EMB --> SSTR
    SSTR --> AUDIT["HonestAuditor<br/>(Strict Byte-Deserialized OOS_cos/SNR/KL)"]
    BAKER --> TRAJ["USLATRJ1 Trajectories"] --> LOOP["spectral-loop -> .slop<br/>(USLA-v2 Floquet-Kuramoto Adapter)"]
```

### 3.2 Zero-Allocation Runtime Decode Pipeline (`spectral-serve`)

```mermaid
flowchart TD
    REQ["OpenAI HTTP /v1/chat/completions"] --> TOK["BPE Tokenizer (tokenizer.json)"]
    TOK --> EMB["DDR4_PINNED Embed Lookup<br/>(LB2J / TiedFactorized, 0 B VRAM)"]
    EMB --> LOOP["40-Layer Backbone Loop (Zero Heap Allocs)"]
    subgraph LAYER["Per-Layer Execution (AlignedArena Scratch)"]
        NORM["MALL_HOT RMSNorm + mHC Sinkhorn"] --> ATTN["CSA2 FP4 Attention (890 B/tok KV)"]
        ATTN --> ROUTER["MALL_HOT MoE Router (Top-6 of 384)"]
        ROUTER --> FUSED["Fused Sub-QAWM SwiGLU GEMV<br/>(AVX2 or RDNA 2 Wave32)"]
        FUSED --> USLA["Optional USLA-v2 Loop Adapter (.slop)<br/>(Adaptive Halt + Loop-CD)"]
    end
    LOOP --> ENGRAM["Async Engram Lookup<br/>(DDR4 Bloom LRU -> NVMe io_uring)"]
    ENGRAM --> HEAD["VRAM_SLAB / DDR4 LM Head<br/>(head.weight -> Logits)"]
    HEAD --> SAMPLE["Greedy / Nucleus Sampler -> SSE Stream"]
```

---

## 4. Codebase & Subsystem Map (`87` Headers, `15` Sources, `17` Shaders)

```text
Spectral-Stream-LLM-Engine-/
├── CMakeLists.txt                       # 15 C++20 targets, 6 CTest suites, Vulkan/Z3 options, bundle exporter
├── include/spectral/
│   ├── manifest.hpp                     # CompressionFormat (0..28), PlacementTier (0..3), PreparedContract
│   ├── aligned_arena.hpp                # 64B cache-line bump allocator (0 hot-path heap allocs)
│   ├── engram_cache.hpp                 # ESLB v2/v3 reader + 2-bit Bloom DDR4 LRU (0 B VRAM)
│   ├── honest_metrics.hpp               # W_cos, SNR_W, OOS_cos, OOS_SNR, OOS_KL, rel_mse
│   ├── compression/                     # LittleBit2 Joint-ITQ (LB2J v3), CSA2 KV, DSpark, PlasmaSherry, REAP
│   ├── engine/                          # hf_config_parser.hpp, unified_rdo_engine.hpp
│   ├── eval/                            # spectral_kg_gnn.hpp (Clang AST + ORCA-GCN + Ricci CPG + GLSL ABI)
│   ├── finetune/                        # OnQ alpha healer, BQ-LoRA, ARENAS QAT, Ternary LoRA
│   ├── frontier_lab/                    # Clifford rotor & experimental frontier probes
│   ├── io/                              # sstr_container.hpp, streaming_baker.hpp, honest_auditor.hpp,
│   │                                    # safetensors_reader.hpp, codec_registry.hpp, nvme_uring_slab.hpp
│   ├── kernels/                         # AVX2/FMA/BMI2 kernels (canonical hsum256, FWHT, CPTC, Leech24,
│   │                                    # Golay/Hadamard syndromes, rANS, LUT-GEMM, CCX threadpool)
│   ├── math/                            # Exact linear algebra, Householder/QL SVD, Cholesky, randomized RSVD
│   ├── ops/                             # spectral_linear_op.hpp (QAW1), spectral_moe_op.hpp (QWM1/QWE1),
│   │                                    # dynamic_bpw_allocator.hpp (KKT), tensor_network_op.hpp (MPO2)
│   ├── physics/                         # spectral_loop_adapter.hpp (USLA-v2 SLOP), revdeq_loop_codec.hpp,
│   │                                    # butterfly_stacked_v10, unified_gkp_v11, riemannian/plasma codecs
│   ├── runtime/                         # full_model_runner.hpp, vk_rdna2_ctx.hpp, openai_http_server.hpp
│   └── tesseract/                       # Canonical SHA-256, 12D coords, Merkle receipts, FDIR SWE-193/219
├── shaders/                             # 17 Vulkan 1.3 GLSL 4.60 RDNA 2 Wave32 compute shaders
├── src/                                 # 15 executable entrypoints (bake, bench, eval, serve, sim, train, etc.)
├── benchmarks/micro_rd_harness/         # Hostile R-D falsification harness (KS-1..KS-7) + GGUF reader
├── tests/test_all.cpp                   # 128 end-to-end & NASA SWE-193 fault-injection tests
├── scripts/export_colab_bundle.sh       # Pure-Bash atomic Colab zip + notebook exporter
└── notebooks/                           # v13.1 Colab High-RAM CPU rolling baker notebook
```

### Key AST Knowledge Graph Metrics (`build/kg_ast_v13.json`)
- **Total Nodes:** `7,399` (`Header=87`, `Source=15`, `Shader=17`, `StructOrClass=639`, `Function=6,579`, `ModelLayer=4`, `RoleBucket=5`, `MetricGate=53`)
- **Total Edges:** `20,190` (`CALLS`, `INCLUDES`, `DEFINES`, `IMPLEMENTS_CODEC`, `DISPATCHES_SHADER`, `VALIDATES_GATE`)
- **Curvature Diagnostics:** `MeanORC = -0.1434`, `MinORC = -0.8104`, `MeanBF = -1.1951` (identifies architectural chokepoints such as `StreamingBakerV12` and `FullModelRunnerV12` for regression prioritization)
- **Static HPC & ABI Audit:** `0` static HPC bugs (`SKIPPED_VULKAN_GATE`, `UNBOUNDED_ALLOC`, `SIMD_TAIL_OOB`, `RACE_HAZARD`), `17/17` GLSL push-constant ABI parity exact.

---

## 5. Memory Placement Hierarchy & RX 6600 Budget Contract

| Tier Enum (`PlacementTier`) | Hardware Target | Strict Capacity Cap | Assigned Tensors |
| :--- | :--- | :---: | :--- |
| `VRAM_MALL_HOT` (`0`) | RX 6600 L3 Infinity Cache | **`<= 24 MiB` (`32 MiB` hard)** | `RMSNorm`, `mHC` Sinkhorn scalars, MoE router gates, `USLA-v2` loop controller |
| `VRAM_SLAB` (`1`) | RX 6600 GDDR6 (`256 MiB` slabs) | **`<= 7,680 MiB` (`7.5 GiB`)** | Dense attention (`QAW1`), shared experts, `Sub-QAWM v2` MoE bases/cores, `head.weight` (when budget permits) |
| `DDR4_PINNED` (`2`) | Host DDR4 (`mlock`/pinned) | **`<= 56 GiB`** | `embed.weight` (`LB2J v3`), hot `ESLB` Engram LRU rows, cold MoE overflow |
| `NVME_URING_SLAB` (`3`) | NVMe SSD (batched `io_uring`) | Disk-bounded | Cold `ESLB v2/v3` Engram tail (`196.6B` params), cold `.sstr` shards |

> **Hard Invariant:** `PreparedContract::validate()` rejects any archive whose combined `VRAM_MALL_HOT + VRAM_SLAB` footprint exceeds `7,680 MiB` or places any `*engram*` tensor into a VRAM tier.

---

## 6. Vulkan 1.3 GLSL 4.60 Shader Suite (`17` Shaders, RDNA 2 Wave32)

All `17` shaders are compiled and statically audited by `spectral-eval --glsl-abi` against `include/spectral/runtime/vk_rdna2_ctx.hpp` push-constant `static_assert(sizeof(...))` declarations. Every shader enforces `LDS <= 6,336 B <= 8,192 B` to preserve Wave32 occupancy on `gfx1032`.

| Status | Shader File (`shaders/`) | Push Const Size | Role |
| :--- | :--- | :---: | :--- |
| **Prod-Wired** | `qaw_unified_gemv.comp` | `32 B` | `QAW1` v2 whitened low-rank quantized GEMV |
| **Prod-Wired** | `qawm_moe_swiglu_fused.comp` | `32 B` | Fused `Sub-QAWM v2` MoE `w1/w3` SwiGLU + `w2` GEMV |
| **Prod-Wired** | `csa2_fp4_attn.comp` | `20 B` | CSA2 FP4 Flash Attention (`890 B/tok` KV) |
| **Bench-Wired** | `littlebit2_joint_itq_gemv.comp` | `32 B` | `LB2J v3` 1-bit Joint-ITQ GEMV |
| **Bench-Wired** | `mega_mhc.comp` | `32 B` | `mHC` Sinkhorn-Knopp doubly stochastic residual mixer |
| **Bench-Wired** | `usla_v2_floquet_kuramoto.comp` | `32 B` | `USLA-v2` Floquet-Kuramoto loop step |
| **Experimental / Legacy** | `mpo2_contract_gemv.comp`, `rms_rht_fused.comp`, `iq4_nl_gemv.comp`, `tiled_sherry_gemv.comp`, `leech24_gemv.comp`, `butterfly_orbit_cptc_gemv.comp`, `gkp_clifford_moe_v11.comp`, `cptc_trellis_gemv.comp`, `plasma_sherry_gemv.comp`, `kv_polar2_attn.comp`, `tied_embed_lmhead.comp` | `8–32 B` | Legacy v8–v11 codecs & research kernels (ABI-verified `0` mismatches) |

---

## 7. Governance, Hygiene & FDIR Invariants

- **Single Canonical AVX2 Horizontal Sum:** `HSUM_COUNT == 1` (`include/spectral/kernels/avx2_primitives.hpp`), enforced by CTest `hygiene_single_hsum`.
- **Zero Python in Repository:** `PY_COUNT == 0`, enforced by CTest `hygiene_zero_python` and `scripts/export_colab_bundle.sh`.
- **NASA `SWE-193` / `SWE-219` FDIR:** `tests/test_all.cpp` executes `12` explicit fault-injection gates (`FI-01..FI-12`: corrupted CRC32C, tampered Merkle root, truncated wire payload, NaN/Inf activation guard, VRAM over-budget rejection, Engram VRAM rejection, zero-alloc decode audit, etc.) plus `spectral-serve --fdir-self-test`.
- **Formal SMT Verification (`spectral-z3-verify`):** `7/7 UNSAT` Z3 proofs guaranteeing no integer overflow, out-of-bounds offset, or VRAM cap violation across container/allocator invariants.
