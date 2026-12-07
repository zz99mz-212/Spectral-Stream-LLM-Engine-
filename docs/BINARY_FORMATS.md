# Spectral-Stream-CPP v13.1 — Binary Wire Format Specifications

> Every struct size, magic tag, flag bitmask, and alignment rule below matches the compile-time `static_assert(sizeof(...))` declarations in `include/spectral/`. All multi-byte integers are **little-endian**.

---

## 1. Master Container Format: `.sstr v12` (`SSTRv012`)

Defined in [`include/spectral/io/sstr_container.hpp`](../include/spectral/io/sstr_container.hpp).

### 1.1 File Layout
```text
[0x0000] SstrFileHeaderV2 (128 B, packed, header_crc32c verified)
[0x0080] Optional embedded config.json payload (64B aligned)
[ ...  ] Tensor payload blobs (64B aligned; 4KB aligned if kEntryFlagAligned4K)
[ ...  ] Table of Contents: SstrTocEntryV2[tensor_count] (128 B each)
[ ...  ] UTF-8 String Table (full tensor names exceeding inline 44 B prefix)
```
All files are published atomically (`.tmp` -> `fsync` -> `rename`), and every reader enforces fail-closed Castagnoli CRC32C (`_mm_crc32_u64`) and canonical SHA-256 Merkle root validation (`-0.0 == +0.0` float normalization). Backward compatibility is preserved for legacy `SSTRv002..v011` and `STR2` (`LegacyStr2Header = 56 B`, `LegacyStr2Entry = 136 B`).

### 1.2 `SstrFileHeaderV2` (`128` bytes exact)

| Field | Type | Size (B) | Description |
| :--- | :--- | :---: | :--- |
| `magic` | `char[8]` | 8 | `"SSTRv012"` |
| `format_version` | `uint32_t` | 4 | `12` |
| `flags` | `uint32_t` | 4 | Bit0=`HasMerkleRoot`, Bit1=`Aligned4kSlabs`, Bit2=`HasKsReceipt`, Bit3=`EngramExternal`, Bit4=`HasStringTable`, Bit5=`HasRevdeqGroups` |
| `tensor_count` | `uint64_t` | 8 | Total entries in TOC |
| `toc_offset` / `toc_bytes` | `uint64_t` × 2 | 16 | Byte offset and size (`tensor_count * 128`) of TOC |
| `string_table_offset` / `string_table_bytes` | `uint64_t`, `uint32_t` | 12 | Full-name UTF-8 string table location |
| `config_json_bytes` / `config_json_offset` | `uint32_t`, `uint64_t` | 12 | Embedded HF `config.json` location |
| `model_config_hash` | `uint64_t` | 8 | FNV-1a 64-bit hash of model configuration |
| `total_raw_fp16_bytes` / `total_native_bytes` | `uint64_t` × 2 | 16 | Exact denominator for FP16 and native (MXFP4/FP8) ratio reporting |
| `merkle_root_sha256` | `uint8_t[32]` | 32 | Canonical SHA-256 Merkle root over all TOC entries & payload hashes |
| `header_crc32c` / `reserved` | `uint32_t` × 2 | 8 | Hardware Castagnoli CRC32C (computed with `header_crc32c = 0`) |

### 1.3 `SstrTocEntryV2` (`128` bytes exact)

| Field | Type | Size (B) | Description |
| :--- | :--- | :---: | :--- |
| `name[44]` | `char[44]` | 44 | Inline name prefix (full name in string table at `name_str_offset`, `name_str_len`) |
| `name_str_offset` / `name_str_len` | `uint32_t`, `uint16_t` | 6 | String table lookup span |
| `domain` / `proj_role` | `uint8_t` × 2 | 2 | `ModelDomain` (`TopLevel..Aligner`), `ProjRole` (`Dense..MarkovOrConf`) |
| `layer_idx` / `expert_idx` | `uint16_t` × 2 | 4 | Layer index (`0..39`+) and expert ID (`0xFFFF` if dense) |
| `name_hash` | `uint64_t` | 8 | FNV-1a 64-bit hash of full tensor name |
| `format` / `tier` | `uint8_t` × 2 | 2 | `CompressionFormat` (`0..28`), `PlacementTier` (`0..3`) |
| `entry_flags` | `uint16_t` | 2 | Bit0=`Aligned4K`, Bit1=`IsScale`, Bit2=`IsBias`, Bit3=`Metadata` |
| `rows` / `cols` / `payload_crc32c` | `uint32_t` × 3 | 12 | Logical matrix dimensions and payload Castagnoli CRC32C |
| `data_offset` / `wire_bytes` | `uint64_t` × 2 | 16 | Exact payload byte span |
| `raw_fp16_bytes` / `native_bytes` | `uint64_t` × 2 | 16 | Original FP16 & native checkpoint byte counts |
| `payload_sha256_prefix` | `uint64_t` | 8 | First 64 bits of canonical SHA-256 digest (leaf input to Merkle tree) |
| `baked_oos_cos` / `baked_oos_snr_db` | `float` × 2 | 8 | Strictly out-of-sample audit metrics recorded at bake time |

---

## 2. Compression Payload Wire Formats

### 2.1 `QAW1` v2 — Ridge-Q-AWSVD Dense Linear Codec (`CompressionFormat::QAW_V12 = 15`)
Defined in [`include/spectral/ops/spectral_linear_op.hpp`](../include/spectral/ops/spectral_linear_op.hpp). Exact header size: **`36` bytes** (`Qaw1WireHeaderV2`).

- **Magic / Version:** `"QAW1"`, `version = 2`.
- **Flags (`uint8_t`):** Bit0=`CalderaBase`, Bit1=`Rans16`, Bit2=`SmoothDiagIn`, Bit3=`SmoothDiagOut`, Bit4=`E8ModePresent`, Bit5=`QuboUsed`.
- **Fields:** `ortho_left`, `ortho_right`, `rows (M)`, `cols (N)`, `rank (r in 0..4096)`, `caldera_fmt`, `seed_left (u64)`, `seed_right (u64)`.
- **Payload:** Optional SmoothQuant input/output FP16 diagonals, optional `B_dense` CALDERA base, and bit-allocated Lloyd-Max / E8 / H-QUBO quantized $U, V$ factor streams (optionally wrapped in 16-way rANS: `Rans16Header48 = 48 B` or `Rans16BypassHeader12 = 12 B`).

### 2.2 `QWM1` / `QWE1` — Sub-QAWM v2 Shared-Basis MoE (`CompressionFormat::QAWM_MOE_V12 = 16`)
Defined in [`include/spectral/ops/spectral_moe_op.hpp`](../include/spectral/ops/spectral_moe_op.hpp).

- **`QawmLayerHeader` (`36` bytes exact):**
  - `magic = "QWM1"`, `version = 2`, `moe_mode` (`0=QAWM`, `1=Sub-QAWM`, `2=MoBE`), `proj_kind` (`0=w1`, `1=w3`, `2=w2`, `3=fused_w1_w3`), `ortho_backend`.
  - `layer_idx`, `num_experts` (`384`), `num_clusters` (`C in 1..32`), `basis_rank` (`r_in`/`r_out`), `mobe_dict_size` (`K_b`), `reserved` (v2 flags: Bit0=`JointW13Basis`, Bit1=`SwigluGauge`).
  - `out_dim (M)`, `in_dim (N)`, `seed_basis (u64)`.
- **`Qwe1ExpertHeader` (`8` bytes exact per expert):**
  - `magic = "QWE1"`, `expert_id (u16)`, `cluster_id (u8)`, `flags` (Bit0=`HasGamma`, Bit1=`HasResidualQaw1`).
- **Amortization Property:** A single shared cluster basis $V_c$ (`[r_in x N]`) is amortized across all experts in cluster $c$ (and paired across `w1`/`w3` when `JointW13Basis` is set), while each expert stores only compact quantized core coordinates + Zipf-KKT allocated optional residual.

### 2.3 `LB2J` v3 — LittleBit2 Block-Diagonal Joint-ITQ (`CompressionFormat::LITTLEBIT2_LOWRANK = 4`)
Defined in [`include/spectral/compression/littlebit2.hpp`](../include/spectral/compression/littlebit2.hpp).

- **Magic:** `"LB2J"`.
- **Used for:** High-vocabulary top embeddings (`embed.weight` `[129280 x 5120]`) and streaming row-chunked factorization (`--stream-rows 4096`).
- **v13.1 Enhancement:** For rank `r > 128`, uses parallel Block-Diagonal Orthogonal Joint-ITQ (`b = 64`) rather than $O(r^3)$ dense rotation, eliminating memory/runtime bottlenecks while preserving exact bit-level decode parity.

### 2.4 `MPO2` & `RDEQ` Frontier Tensor-Network & Recurrent Formats
- **`MPO2` (`CompressionFormat::MPO2_WHITENED = 17`):** `Mpo2WireHeader` = **`28` bytes** exact (`include/spectral/ops/tensor_network_op.hpp`). Full-rank activation-whitened EinSort + quantized MERA-MPO contraction.
- **`RDEQ` (`CompressionFormat::REVDEQ_LOOP_V12 = 18`):** `RevDeqWireHeader` = **`24` bytes** exact (`include/spectral/physics/revdeq_loop_codec.hpp`). Cross-depth RevDEQ/C-DEQ + $Z_2$-Cayley shared operators.
- **Syndrome Coset Codecs (`GOLAY_24_12_SYNDROME = 21`, `HADAMARD_32_SYNDROME = 22`):** `SyndromeWireHeader` = **`16` bytes** exact (`include/spectral/kernels/syndrome_coset_codec.hpp`); `GOLAY_COSET_TABLE = 16,384 B`, `HADAMARD32_COSET_LUT = 1,024 B`.

---

## 3. External Engram Slab Format: `ESLB` v2 / v3 (`.engram.slab`, `0 B` VRAM)

Defined in [`include/spectral/engram_cache.hpp`](../include/spectral/engram_cache.hpp). Strictly tiered to `DDR4_PINNED` and `NVME_URING_SLAB`.

- **`EngramSlabHeaderV2` (`4,096` bytes exact — 1 OS page):**
  - `magic = "ESLB"`, `version` (`2 = dense quantized`, `3 = holographic Top-K + 3-bank Count-Sketch`), `bits` (`1, 2, 4, 8`), `row_dim` (`256`), `row_stride` (`34 B` @ 1b, `66 B` @ 2b, `130 B` @ 4b, `264 B` @ 8b), `num_tables <= 32`, `total_rows`, `total_data_bytes`, `header_crc32c`.
  - Embedded array `EngramSlabTableDesc tables[32]` (`104` bytes each, 4KB-aligned `data_offset` per table for zero-copy `O_DIRECT` / `io_uring`).
- **`EngramHoloTableHeader` (`64` bytes exact, `ESLB v3` per-table payload header):**
  - `magic = "EHLO"`, `version = 3`, `row_dim`, `row_stride`, `num_rows`, `hot_count` (exact Zipf top-norm rows stored sorted for $O(\log K)$ lookup), `num_buckets`, `bank_seeds[3]` (3 independent SplitMix64 Count-Sketch banks quantized in 2-bit qFHRR).

---

## 4. Universal Spectral Loop Adapter: `SLOP` v2 (`.slop`, `CompressionFormat = 28`)

Defined in [`include/spectral/physics/spectral_loop_adapter.hpp`](../include/spectral/physics/spectral_loop_adapter.hpp).

- **`SpectralLoopHeader` (`48` bytes exact):** `magic = "SLOP"`, `version = 2`, `max_loops` (`1..8`), `flags` (`AnchorSkip`, `CayleyDamping`, `AdaptiveHalt`, `LoopCD`, `PerLayerFilm`, `Fp16Weights`, `Superposition`, `FloquetDrive`, `InstantonTunnel`, `TesseractRouter`, `LoopKvScratch`), `num_layers_total`, `window_start..window_end`, `lora_rank`, `hidden_dim`, FP16 thresholds (`halt`, `rel_delta`, `loop_cd_alpha`, `cayley_omega`), `num_cayley_bands`, `cayley_seed`, `payload_crc32c`.
- **`SpectralLoopV2ExtHeader` (`32` bytes exact):** `num_branches` (`M in {1,2,4}` natively binding DeepSeek `mHC`), `floquet_period`, `max_tunnels`, `num_stages`, `stage2_start..end`, `tunnel_rank`, `fork_rank`, `kv_scratch_rank`, `kv_scratch_window`, Kuramoto/Born-rule/Householder FP16 parameters, and `Tesseract66PlaneRouterWire` (`284` bytes exact).

---

## 5. Calibration & Trajectory Sidecar Formats

| Magic | Struct & Exact Size | Header | Purpose |
| :--- | :--- | :--- | :--- |
| `"SCALIDS1"` | `16 B` header + `uint32_t[]` | `streaming_baker.hpp` | Real BPE token IDs (`256` calib + `128` strictly disjoint held-out test) |
| `"SCALST02"` | `DualCalibStateHeader` (`32 B`) | `streaming_baker.hpp` | Closed-loop Qronos dual-stream `X_ref` (exact FP32) + `X_hat` (compressed) states |
| `"USLATRJ1"` | `UslaTrajectoryHeader` (`32 B`) | `spectral_loop_adapter.hpp` | Real middle-layer trajectories for `spectral-loop` `.slop` distillation |
| `.spectral_bundle_manifest.json` | JSON manifest | `export_colab_bundle.sh` | Immutable bundle version, `exported_epoch`, `git_commit`, and feature list for Colab auto-detection |
