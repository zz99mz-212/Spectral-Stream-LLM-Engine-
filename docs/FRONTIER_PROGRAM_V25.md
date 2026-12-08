# Frontier Program v25 — From Per-Layer Compression to a Self-Measuring Weight Substrate

Status: living program document. Every claim below is either (a) already measured by a binary in this
repo, (b) a falsifiable experiment with an explicit falsifier, or (c) labelled as an analogy that is not
allowed to enter a receipt until it survives a null model.

This document answers the six-part brief: what a top professional would do that was not asked for, what
raw material they would start from, which methods and tools they would use, what independently shows the
result is right, which physics/mathematics directions are worth attacking, and what a genuinely dynamic,
intelligence-based architecture looks like.

---

## 0. The Premise

The repo's bottleneck is no longer "how many codecs can we write". It is **how fast can we falsify our
own numbers**. The last pre-flight run stopped 13.7 MiB over a 1536 MiB gate while every quality check
passed. That is not a quality failure; it is a **measurement-apparatus failure**: the audit was counting
592 MiB of file-backed mmap pages as working set. The first job of a frontier program is to make that
class of error impossible to repeat, then to spend the recovered headroom on real mathematics.

The program therefore has two loops:

```
inner loop:  codec/solver  ->  bytes  ->  OOS metrics  ->  KS gates
outer loop:  apparatus    ->  receipts ->  adversarial audit ->  trust
```

The outer loop is allowed to reject the inner loop. The inner loop is never allowed to grade itself.

---

## 1. What a Top Professional Would Do Here That You Did Not Ask For

1. **Rebuild the measurement apparatus before touching the model.** Profile where bytes actually live
   (VmRSS/VmHWM, smaps_rollup, page faults, heap arenas), then make every reported number reproducible
   from a clean process. Most "mystery OOMs" are accounting bugs, not algorithmic ones.
2. **Turn the failure into a permanent regression test.** A gate that failed once must fail again if
   someone reintroduces the leak. A fix without a regression test is a rumour.
3. **Separate the four axes** that are usually conflated: approximation quality (OOS cosine/KL),
   compression (serialized bytes), runtime (tok/s, MB/s), and resource envelope (RSS, VRAM, energy).
   Optimize a Pareto front, never a single scalar.
4. **Measure the worst tensor, not the average.** Mean OOS cosine hides a single layer that destroys the
   12-layer cascade. Report min, quantiles, and the identity of the worst entry.
5. **Never tune a knob against the test set.** Keep calibration (`X_calib`) and evaluation (`X_test`)
   disjoint by token id, and keep a third sealed set that is touched once per release.
6. **Cross-compiler and cross-machine parity.** GCC vs Clang, Zen+ vs a different microarchitecture,
   little-endian byte-exactness. A result that only exists on one box is a local artefact.
7. **Sanitizers and fuzzers on every parser.** GGUF, safetensors, `.sstr`, JSON, tokenizer, HTTP bodies.
   Parsers are where memory safety dies.
8. **Deterministic builds and deterministic receipts.** Same inputs, same seed, same bytes, same hash.
   Nondeterminism is a bug unless it is explicitly a randomized algorithm with a reported seed and an
   error certificate.
9. **Energy and time as first-class metrics.** Joules per baked byte and bytes per joule on the actual
   Ryzen 2700X / RX 6600 envelope. A codec that wins 0.2 dB for 10x the work is a loss.
10. **Make the Colab notebook an executable contract.** Every binary, flag, path, and endpoint it uses
    is checked against the source before the run, not after a 7-minute pre-flight.

---

## 2. The Rawest Material

What has already been digested for us: scorecard JSONs, summary tables, `kg_prior.json`, pre-flight
logs. What a professional starts from instead:

| Layer | Raw material | Why it is rawer |
|---|---|---|
| Weights | The actual safetensors shards / GGUF bytes | No preprocessing can hide a distribution error |
| Activations | Real token ids -> real embeddings -> real forward states | Synthetic activations are the classic self-deception |
| Archive | The final `.sstr` bytes re-read by an independent reader | Proves the serializer, not the writer's in-memory state |
| Process | `/proc/self/smaps_rollup`, `/proc/self/stat`, page-fault counters, `perf stat` | Shows where memory and cycles really go |
| Compiler | IR, sanitizer traces, warnings with `-Werror` | Catches UB that "works" |
| Notebook | The `.ipynb` as a program: every command, flag, path, endpoint | The run either satisfies it or dies |
| Text | Held-out human text, tokenized by the real tokenizer | Perplexity on your own prose is circular |
| Hardware | Topology, cache sizes, NUMA, memory bandwidth, thermal state | Static constants are wrong on every new machine |

Rule: **if a number cannot be traced to a raw byte buffer or a kernel counter, it does not enter a
receipt.**

---

## 3. Methods and Tools

### 3.1 Measurement
- `perf stat -e cycles,instructions,cache-misses,LLC-load-misses,page-faults,minor-faults,major-faults`
- `smaps_rollup` (Pss/Rss/Shared) instead of `VmHWM` alone; `VmHWM` is a lifetime high-water mark and
  cannot go down, which is exactly why it hid the audit's page accumulation.
- Cachegrind / Callgrind for kernel-level hot spots; `valgrind --tool=massif` for heap peaks.
- Microbenchmarks with warmup, fixed affinity (`taskset`), and median-of-N with confidence intervals.

### 3.2 Correctness
- ASan + UBSan (CMake `SPECTRAL_SANITIZER=asan_ubsan`), TSan for the thread pool, MSan where possible.
- libFuzzer/AFL++ harnesses for every byte parser, seeded with real shards and mutated `.sstr` headers.
- Property-based tests: round-trip, monotone byte budget, permutation equivariance, tamper must fail
  closed, `-0.0 == +0.0` canonical hashing.
- Z3 for small invariant proofs (bit allocation conservation, CBF invariance, Merkle/CRC consistency).

### 3.3 Mathematics
- Linear algebra: exact Householder+QL SVD, randomized range finders, Nyström, block Krylov, Stiefel
  optimization, Ledoit-Wolf covariance shrinkage.
- Probability: Marchenko-Pastur edge + Tracy-Widom confidence for rank selection; concentration
  inequalities for subsampled audits.
- Information theory: rate-distortion Lagrangian, reverse water-filling, MDL/universal coding,
  information bottleneck with side information.
- Optimization/control: Pontryagin minimum principle for bit allocation, control barrier functions for
  memory safety, Lyapunov certificates for iterative solvers, Floquet analysis for periodic algorithms.
- Geometry: Fisher-Rao / natural gradient, Wasserstein barycenters via Sinkhorn, sheaf cohomology for
  cross-module contract consistency.

### 3.4 Systems
- AVX2/FMA/BMI2/F16C kernels with `-Werror`; Vulkan 1.3 Wave32 subgroup ops on gfx1032.
- `io_uring` NVMe slabs, huge pages where justified, arena allocation, zero-allocation decode loops.
- Lock-free / work-stealing scheduling; NUMA- and cache-aware tiling (the v24 topology tuner is the
  seed of this, not the end).

---

## 4. What Independently Shows the Result Is Right

Not me, not you:

1. **Byte-exact receipts.** CRC32C per payload, SHA-256 Merkle root, canonical header hash, and a
   *separate decoder* that re-reads the archive from disk and reproduces the tensor.
2. **The Gaussian control oracle (KS-1).** On i.i.d. N(0,1), SNR_W must follow `6.0206 * R_eff + 0.5 dB`.
   Any byte-accounting leak bends that line. This is a physical calibration, not a self-grade.
3. **Strict out-of-sample splits.** Held-out token ids and held-out text; report the split hash.
4. **Baseline dominance (KS-3)** at the *same serialized byte budget*, with FP16-SVD and
   quantization/pruning both deserialized from raw bytes.
5. **Multi-layer compounding (KS-4).** `L12_cos >= 0.90`, `L12_KL <= 0.15` on real layers.
6. **Null models.** Layer-shuffle, expert-permutation, phase-randomized spectra, label-shuffle. A gain
   that survives no null is not a gain.
7. **Adversarial mutation tests.** Flip a byte, truncate, reorder, duplicate a name; the reader must
   quarantine, never silently pass.
8. **Cross-compiler / cross-machine reproduction** with recorded compiler versions and CPU model.
9. **Regression tests for the apparatus itself.** The 512 MiB archive probe must keep VmHWM bounded;
   the pre-flight parser must go red when a metric string disappears.
10. **Formal certificates where possible:** monotone energy decrease, Lipschitz bound, Lyapunov
    `lambda_max < 0`, CBF invariance, conservation of allocated bits.

---

## 5. Inventive Directions (Physics, Mathematics, and Beyond)

Each entry is written as **Claim / Experiment / Falsifier**. Analogies are allowed to inspire; they are
not allowed to name a metric until the falsifier is defeated.

### 5.1 Floquet / time-crystal driven quantization
- **Claim:** A periodic gauge cycle (alternating whitening, rotation, and Lloyd-Max updates) has a
  quasi-energy spectrum; when a discrete time-translation symmetry breaks, the optimizer escapes
  period-2 limit cycles that plain alternating minimization gets stuck in.
- **Experiment:** Measure the monodromy matrix of one full cycle; compute quasi-energies and
  Floquet multipliers. Compare distortion against random restarts at equal wall-clock and equal bytes.
- **Falsifier:** No distortion improvement over random restarts on real `ffn_gate`/`attn_output`, or
  quasi-energies show no gap.

### 5.2 Instanton / WKB tunneling for bit allocation
- **Claim:** Bit allocation on multimodal weight histograms has local minima separated by barriers; the
  WKB tunneling rate `exp(-S_inst / hbar_eff)` predicts which ones are escapable at a given budget.
- **Experiment:** Exact dynamic programming on small histograms gives the global optimum; compare a
  tunneling-inspired solver against greedy Lloyd-Max and against DP.
- **Falsifier:** No lower distortion on mixtures where DP proves a gap, or the predicted rate does not
  correlate with observed escape probability.

### 5.3 Random-matrix rank selection with Tracy-Widom confidence
- **Claim:** The number of *signal* singular values of `W` (and of `W L`) is the count above the
  Marchenko-Pastur edge plus a Tracy-Widom margin, not a hand-tuned threshold.
- **Experiment:** Permutation/rotation null models to locate the MP edge; compare selected rank to
  reverse water-filling's effective rank and to OOS-optimal rank.
- **Falsifier:** Selected rank does not beat fixed-rank on OOS cosine at equal bytes.

### 5.4 Activation-covariance state-space (Kalman + shrinkage + Nyström)
- **Claim:** The input covariance `H` is a low-rank-plus-diagonal state that can be tracked online across
  layers with Ledoit-Wolf shrinkage and a Nyström sketch, instead of a one-shot sample covariance.
- **Experiment:** Compare whitening quality (OOS KL) and bytes against full covariance, diagonal-only,
  and the current `H_cal`.
- **Falsifier:** No OOS gain at equal bytes on real `down_proj`/`ffn_gate`.

### 5.5 Sheaf cohomology for cross-module contracts
- **Claim:** Incompatible per-module contracts (shape, tier, codec, ABI) form a non-zero `H^1`
  obstruction; a sheaf consistency check catches them before a bake.
- **Experiment:** Build the cover from manifest entries, compute the coboundary on real archives, and
  inject known inconsistencies.
- **Falsifier:** It fails to detect an injected mismatch that the current asserts catch, or flags valid
  archives.

### 5.6 Optimal-transport barycenter for MoE shared bases
- **Claim:** 384 experts in one MoE layer share an input covariance; their output bases can be aligned by
  a Wasserstein barycenter rather than independent SVDs, amortizing the input basis.
- **Experiment:** Sinkhorn barycenter of expert subspaces; compare OOS at identical pool bytes against
  independent `Ridge-Q-AWSVD`. Permutation null: shuffle expert weights.
- **Falsifier:** KS-5 (`>= +1.0 dB` over independent) fails on real experts.

### 5.7 Cross-layer tensor networks (MERA / TT) with a shuffle null
- **Claim:** Depth layers are *not* rotated copies (measured `|cos| <= 0.0083`), but a tensor-train or
  MERA across layers may still capture a generative operator if the OOS metric improves.
- **Experiment:** Fit a TT/MERA across 12 real `attn_output` layers; compare to independent codecs at
  equal bytes; layer-shuffle as the null.
- **Falsifier:** No OOS gain over the shuffle null.

### 5.8 Causal do-interventions across layers
- **Claim:** Observational correlation across layers misleads; `do(layer l := compressed)` measures the
  true downstream KL contribution and gives a principled per-layer bit budget.
- **Experiment:** Intervene one layer at a time on the real 12-layer pool, measure downstream logit KL.
- **Falsifier:** The intervention ranking does not predict the greedy allocation's OOS result.

### 5.9 Pontryagin / CBF memory governor
- **Claim:** RSS and quality headroom form a control system; a control barrier function guarantees the
  1536 MiB gate is never violated while maximizing quality, with bit depth, chunk rows, and eviction as
  controls.
- **Experiment:** Log state/control at every phase; verify the invariant on replay; compare to static
  thresholds.
- **Falsifier:** The invariant is violated in a replay, or quality is lower than static tuning at the
  same peak RSS.

### 5.10 MDL / universal coding for codec selection
- **Claim:** Selecting a codec by MSE alone rewards models that memorize calibration data. Minimum
  description length (`model bits + residual bits under a universal prior`) selects honestly.
- **Experiment:** Compute two-part codes for each candidate; compare to OOS winner on real tensors.
- **Falsifier:** MDL picks a codec that is worse OOS than the MSE pick on a majority of tensors.

### 5.11 Energy / Landauer accounting
- **Claim:** Compression quality per joule is a real design axis on the 2700X; a bake that erases fewer
  bits and touches fewer pages is cheaper.
- **Experiment:** `perf stat -e power/energy-pkg/` (if RAPL is available), wall time, page faults; report
  J/byte alongside dB/byte.
- **Falsifier:** RAPL unavailable or the ranking is identical to time, in which case report it as
  time-proxy and say so.

### 5.12 Plasma / turbulence analogy (explicitly an analogy)
- **Claim:** Singular-value spectra of trained weights may exhibit a cascade with a measurable slope;
  the slope could predict compressibility per layer.
- **Experiment:** Fit power-law tails, compare to MP null; correlate slope with OOS-optimal rate.
- **Falsifier:** No correlation beyond the MP null. If it fails, it stays an analogy and never becomes a
  metric name.

### 5.13 Information bottleneck with activation side information
- **Claim:** The right objective is not `min ||W - W_hat||^2` but `I(W; W_hat) - beta I(W_hat; Y)`; the
  activation `X` is side information that changes the effective distortion metric.
- **Experiment:** Estimate mutual information with kNN/KSG estimators on held-out data; compare the
  resulting allocation to `H`-metric water-filling.
- **Falsifier:** The IB allocation is not better OOS at equal bytes.

### 5.14 Quantum-walk / block-Krylov low-rank
- **Claim:** A block Krylov subspace with Chebyshev acceleration reaches a given spectral error in fewer
  matvecs than Lanczos on clustered spectra.
- **Experiment:** Compare matvec counts and OOS quality on real matrices; report deterministic error
  bounds.
- **Falsifier:** No reduction in matvecs at the same certified error.

### 5.15 Natural gradient on the Stiefel manifold
- **Claim:** Whitening bases live on a Stiefel manifold; Fisher-Rao natural gradient converges faster and
  to a better OOS point than Euclidean gradient with re-orthogonalization.
- **Experiment:** Compare iterations-to-target and OOS KL; certificate: monotone KL under a step-size
  satisfying the Armijo condition.
- **Falsifier:** Slower or worse OOS at equal wall-clock.

---

## 6. Dynamic, Intelligence-Based Systems Architecture

The goal is not a bag of constants. It is a system that **senses, estimates, decides, verifies, and
updates**, with every decision receipted.

```
            +----------------------------- evidence bus -----------------------------+
            |  RSS/VRAM  |  OOS metrics  |  bytes  |  time  |  energy  |  hardware     |
            +------+-------------+-------------+--------+---------+----------------+
                   |             |             |        |         |
                   v             v             v        v         v
            +-----------------------------------------------------------------------+
            |                     METABOLIC GOVERNOR (MPC + CBF)                    |
            |  state:   s = [rss, vram, quality_headroom, cache_pressure, thermal]   |
            |  control: u = [bit_depth, chunk_rows, codec, threads, evict, prefetch] |
            |  model:   cost/quality surrogate updated online                         |
            |  policy:  argmax quality s.t. rss <= cap, vram <= cap, time <= budget  |
            |  proof:   CBF invariant set + Lyapunov decrease                         |
            +----------------------------------+------------------------------------+
                                               |
        +--------------------------------------+--------------------------------------+
        |                                      |                                      |
        v                                      v                                      v
  INNER SOLVER LOOP                    CONTRACT SHEAF                         RECEIPT LEDGER
  (rank, bits, whitening,              (manifest <-> archive <->             (inputs, seed, hash,
   Lloyd-Max, deflation)                runtime <-> shader ABI)                metrics, decision)
```

Four mechanisms make this real rather than a diagram:

1. **Metabolic governor (control).** A model-predictive controller over a short horizon with a control
   barrier function that is *provably* forward-invariant for the RSS cap. It may trade bit depth for
   rows, evict pages, or reduce concurrency, but it may not violate the cap. Every action is logged and
   replayable.
2. **Bandit allocator (learning).** Per-role codec selection as a contextual multi-armed bandit with
   upper confidence bounds, using *calibration* feedback only. The test set is never in the loop.
3. **Contract sheaf (consistency).** Each subsystem publishes a capability set (formats, shapes, tiers,
   flags, endpoints). A startup check computes the obstruction; non-zero means fail closed with the
   exact mismatched edge.
4. **Receipt ledger (trust).** Every bake writes a content-addressed record: inputs, seed, binary hash,
   hardware fingerprint, decisions, and the independent metrics. A result without a receipt is a draft.

The intelligence is not a language model bolted on. It is estimation + optimization + control +
verification, with uncertainty reported.

---

## 7. Execution Program (this session and next)

### P0 — Baseline (this session)
- Clean build with `-Werror`, full `test_all`: 158/158 PASS (GCC).
- Clang parity: 158/158 PASS.
- ASan + UBSan: 158/158 PASS, no reports (`-fno-sanitize-recover=all`).
- `ctest`: 10/10 PASS (test_all, ks_gate_fast, cpg_ricci_audit, pentad+mutation, z3, three hygiene gates, e2e subprocess, bundle contract).
- `micro_rd_harness --tail-only`: all KS-1..KS-5 + Wave 4/5 gates PASS on the deterministic proxy (no nomic GGUF on disk).

### P1 — Apparatus hardening (this session)
- [x] Bound audit RSS by evicting consumed `.sstr` mmap pages (CRC, Merkle, per-entry audit).
- [x] Permanent regression probe: Test 157 asserts `0/8200` archive pages resident after full verify.
- [x] Notebook contract lint: `scripts/validate_colab_notebook.sh` (binaries, marker, endpoints, parser, pre-flight tokens).
- [x] Pre-flight metrics marker/endpoint/parser mismatches found by the audit and fixed in the notebook.
- [x] Numerical stability: double-accumulated AVX2 reductions in MERA basis construction; Test 131 passes at `-O1`, `-O3`, Clang and under ASan/UBSan.
- [x] Notebook self-test assertions replayed against real-config `spectral-serve` output: `fallback=0`, `hot_path_heap_allocs=0`, `fdir recovered=true`, `faults=1`.
- [x] Real-config `spectral-serve --self-test` OOM/hang fixed: skip synthetic weight init for checkpoints with `hidden_size >= 1024`.
- [x] Heap-buffer-overflow in non-power-of-two RHT fixed with a block-diagonal orthogonal decomposition; `KvPolar2BitCache(head_dim=5120)` regression Test 158. ASan clean.

### P2 — Memory envelope
- [x] MoE sketch accumulators allocated lazily per participating thread (was one full sketch per hardware thread, ~134 MiB).
- [x] MoE FP32 batch scratch capped by a 128 MiB byte budget (was up to ~377 MiB at batch=8 for a 2304x5120 expert).
- [x] Engram streaming chunk bounded to ~8 MiB (was 65,536 rows x cols x 4 B = 1.34 GiB at cols=5120).
- [ ] Inventory the remaining working-set hot spots; free phase-scoped buffers before audit; reuse scratch.
- [ ] Add the metabolic governor with a hard RSS contract and replayable decisions.
- [ ] Target: pre-flight `layer_000` under the documented 900 MiB strict cap, then 450 MiB.

### P3 — Quality frontier
- KS-4 closed-loop sequential error-compensated calibration on 12 real layers.
- Full-covariance / Nyström whitening for wide `down_proj` with SwiGLU Jacobian weighting.
- MoE shared input basis (`V_l`) amortized across 384 experts, KS-5 gated.

### P4 — Beyond single-layer
- Cross-layer generative operator with shuffle null.
- End-to-end logit-manifold distillation (OnQ dynamic KL).
- Only if a null model is defeated does the 500:1–2000:1 frontier become a claim rather than a hope.

### Release gate
`test_all` green, sanitizers clean, notebook lint clean, KS-1..KS-5 receipts present, no threshold
raised to force a pass, and the pre-flight scorecard reproduced from a clean process.

---

## 8. Anti-Goals (What We Refuse)

- Raising a gate threshold to turn red green.
- In-sample functional cosine presented as generalization.
- Synthetic matrices that are copies of a shared base presented as real-weight evidence.
- Expert deletion counted as compression ratio.
- Omitting rANS, alignment, CSR headers, or FP16 gauge bytes from a ratio.
- Naming a metric after a physical theory before a null model is defeated.
- Tuning hyperparameters on the test set.
- Any claim whose receipt cannot be reproduced from raw bytes.

---

## 9. Immediate Engineering Note (from the last run)

The pre-flight `layer_000` failure was check 1 only:

```
Peak Process VmHWM (RSS)  1549.7 MiB  <= 1536 MiB   FAIL
```

The bake-stage peak was ~1172 MiB; the HonestAuditor's verification of the 592.85 MiB archive added the
remaining ~378 MiB as file-backed mmap pages. Those pages are not working set: they are page cache
mapped into the process. The fix evicts each entry's pages after CRC, after Merkle leaf digest, and after
each audited entry, and advises `MADV_SEQUENTIAL` on open. Empirical probe on a 512 MiB / 512-entry
archive: open + full CRC32C + Merkle verification peaks at **4.7 MiB VmHWM** instead of ~512 MiB.

This is the shape of the whole program: **the number was not wrong because the math was wrong; it was
wrong because the instrument was measuring the wrong thing.** Fix the instrument, then spend the
recovered budget on the mathematics.

### 9.2 The next instrument failure: a real-config self-test that took the host down

Running `spectral-serve --self-test --fdir-self-test --config configs/models/deepseek_v41_flash.json`
hung, then crashed. Two distinct defects:

1. `src/serve/spectral_serve.cpp` set `skip_synthetic_init` only when a `.sstr` was also supplied. With
   `--config` alone, `FullModelRunner` ran `init_compressed_weights()` for a 40-layer, 384-expert,
   `hidden=5120` checkpoint. That is a multi-hundred-GiB synthetic model; the host dies before the
   self-test starts. Fixed: skip synthetic init whenever `hidden_size >= 1024`.
2. With that fixed, ASan found a heap-buffer-overflow in `fwht_inplace_avx2`
   (`avx2_fwht.hpp:29`) via `KvPolar2BitCache::compress_vec` for `head_dim = 5120` (not a power of two).
   The scalar fallback looped butterflies past `x[n]`. Fixed with a block-diagonal orthogonal
   decomposition: largest pow2 block, recurse on the remainder. Exact inverse, norm-preserving, and
   never reads past `x[n]`.

Both are now covered: Test 158 exercises a 5120-point RHT round-trip and a live `KvPolar2BitCache` with
`head_dim=5120`, and the real-config FDIR self-test passes (`isolated=true, faults=1, recovered=true,
fdir_heap_allocs=0, max_diff=0`). This is why the program insists on **raw material**: neither bug was
visible in the scorecard; both were visible in a real process with a real config under ASan.

### 9.3 What this changes about the plan

The Colab notebook is now validated on three levels: JSON/syntax, static contract (binary names, metric
markers, endpoints, parsers), and the actual self-test path with the real config. The remaining risk is
not code correctness but **resource envelope on Colab** (RAM ceiling, Drive staging, long bake). That is
exactly the metabolic-governor work in P2.
