# Contributing to Spectral-Stream-CPP

We welcome external contributions across C++20 SIMD kernels, Vulkan 1.3 GLSL 4.60 RDNA 2 shaders, mathematical compression research, formal Z3 proofs, and real-weight benchmark verification.

---

## 1. Mandatory Contributor License Agreement (`CLA.md`)

Because Spectral-Stream-CPP is **Source-Available Dual-Licensed** ([`LICENSE`](LICENSE) `SS-SAPL v1.0` + [`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md) `SS-CRL v1.0`), every external pull request **MUST** accept the Inbound Contributor License Agreement in [`CLA.md`](CLA.md) (`SS-CLA v1.0`).

Add both trailers to the bottom of every commit message (or PR description):
```text
Signed-off-by: Your Full Legal Name <you@example.com>
CLA-Accepted: SS-CLA-1.0
```
Pull requests without a valid `CLA-Accepted: SS-CLA-1.0` attestation cannot be merged.

---

## 2. Non-Negotiable Engineering Contract

Every pull request must satisfy **all six** hard invariants:

1. **Zero Python in the Repository:** `find . -name '*.py' | wc -l` MUST be **`0`**. All codecs, bakers, benchmarks, verifiers, and tools must be pure **C++20** or **GLSL 4.60** (helper scripts must be pure POSIX/Bash).
2. **Zero Compiler Warnings Under `-Werror`:** Everything must compile cleanly via:
   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
   cmake --build build -j"$(nproc)"
   ```
   (`-std=c++20 -O3 -mavx2 -mfma -mbmi2 -mf16c -Wall -Wextra -Wpedantic -Werror`).
3. **Single Canonical AVX2 Horizontal Sum:** Never duplicate `hsum256_ps`; include [`include/spectral/kernels/avx2_primitives.hpp`](include/spectral/kernels/avx2_primitives.hpp).
4. **Zero Hot-Path Heap Allocations:** `FullModelRunnerV12::forward_token_zero_alloc` must maintain **`0` allocations/token** using `AlignedArena`.
5. **RX 6600 Hardware & Engram Tier Invariants:** Total VRAM (`VRAM_MALL_HOT + VRAM_SLAB`) must respect **`<= 7,680 MiB` (`7.5 GiB`)**, `MALL_HOT <= 32 MiB`, GLSL `LDS <= 8,192 B`, and Engram tables must NEVER enter VRAM (`0 B` VRAM).
6. **Honest Real-Weight Verification (Zero Physics-Washing):**
   - Never validate codecs on synthetic copy-cat matrices or in-sample calibration activations.
   - Always serialize to an actual `std::vector<uint8_t>`, destroy encoder state, deserialize strictly from bytes, and report exact `raw_bytes / wire_bytes`, `OOS_cos`, `OOS_SNR`, and `OOS_KL` on strictly disjoint held-out activations.

---

## 3. Mandatory Pre-PR Verification Commands

Run all commands below locally before opening a PR and paste their exact output into your PR description:

```bash
# 1. Zero-warning Release build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build -j"$(nproc)"

# 2. Full 6-suite CTest gate (test_all 129/129, ks_gate_fast, cpg_ricci_audit, z3_formal_verify, hygiene)
ctest --test-dir build --output-on-failure

# 3. Runtime & DeepSeek parity smoke tests
./build/spectral-eval --deepseek-parity
./build/spectral-bench --verify-all
./build/spectral-serve --self-test
./build/spectral-loop --lks-gate
```

### Additional Gate for New Compression Codecs
Any new compression algorithm MUST pass **Kill-Switch Gates `KS-1` (Gaussian control) and `KS-3` (beats both FP16-SVD and Uniform Quantization/Pruning by `>= +1.0 dB` OOS SNR at exact same serialized bytes)** inside `benchmarks/micro_rd_harness/` **before** being wired into `manifest.hpp`, `sstr_container.hpp`, `streaming_baker.hpp`, `full_model_runner.hpp`, or `shaders/`. See [`docs/VERIFICATION_AND_KILLSWITCHES.md`](docs/VERIFICATION_AND_KILLSWITCHES.md) for full gate definitions.

---

## 4. Where to Start Contributing

- **Architecture & Codebase Map:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **CLI Flags & Production Workflows:** [`docs/CLI_AND_WORKFLOWS.md`](docs/CLI_AND_WORKFLOWS.md)
- **Binary Wire Specs (`.sstr`, `QAW1`, `QWM1`, `ESLB`, `SLOP`):** [`docs/BINARY_FORMATS.md`](docs/BINARY_FORMATS.md)
- **Empirical Ground Truth & Kill-Switches:** [`docs/VERIFICATION_AND_KILLSWITCHES.md`](docs/VERIFICATION_AND_KILLSWITCHES.md)
- **Open Frontier Math & Physics Problems:** [`docs/FRONTIER_MATH_AND_PHYSICS.md`](docs/FRONTIER_MATH_AND_PHYSICS.md)
- **Dual-License & IP Policy:** [`docs/LICENSING_STRATEGY.md`](docs/LICENSING_STRATEGY.md)
