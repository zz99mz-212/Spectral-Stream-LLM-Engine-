#pragma once
// Spectral-Stream-CPP v12.0 (B-16 Refactor): RDNA 2 (RX 6600 / gfx1032) Vulkan 1.3 Engine
// Audited & tuned for AMD RDNA 2 (`gfx1032`, 28 CUs, Wave32, 64 KB LDS/CU, 32 MiB Infinity Cache):
//   - `VramSlabAllocator`: <= 30 x 256 MiB DEVICE_LOCAL slabs + dedicated 24 MiB `MALL_HOT` slab,
//     strict `RX6600_SAFE_VRAM_BYTES` (7,680 MiB = 8,053,063,680 B) hard cap, exact `req.size`
//     accounting (`alloc_tracked` / `free_tracked`), fail-closed `PreparedContract::validate()`
//     rejecting any Engram placement in VRAM.
//   - Zero-copy `PcieDmaStagingRing` directly bound to persistently-mapped HOST_VISIBLE|HOST_COHERENT
//     (H2D) & HOST_VISIBLE|HOST_CACHED (D2H) DMA ring buffers.
//   - `VK_KHR_synchronization2` explicit H2D & D2H QFOT barriers (`emit_h2d_qfot_barrier`,
//     `emit_d2h_qfot_barrier`) with ZERO `vkDeviceWaitIdle()` inside decode.
//   - `VK_KHR_push_descriptor` fast zero-alloc descriptor updates (`vkCmdPushDescriptorSetKHR`)
//     with automatic descriptor-pool fallback on drivers lacking push descriptors.
//   - `500 ms` FDIR fence/timeline watchdog cleanly latching `device_lost_` for CPU fallback (`FI-10`).
//   - Full registration & dispatch support for all 17 v12.0 shaders + backward-compatible v11/v10/v9.5 APIs.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "../aligned_arena.hpp"
#include "../hardware_topology.hpp"
#include "../manifest.hpp"
#include "../tesseract/canonical_hash.hpp"
#include "../tesseract/receipts_and_authority.hpp"

#ifdef SPECTRAL_HAS_VULKAN
#include <vulkan/vulkan.h>
#endif

namespace spectral::runtime {

struct DeviceCaps {
    std::string device_name = "CPU-Only AVX2 Fallback";
    uint64_t vram_budget_bytes = 0;
    uint32_t subgroup_size = 32;           // RDNA 2 Wave32 native
    uint32_t max_shared_mem_bytes = 65536; // 64 KB LDS per CU on RDNA 2
    uint64_t min_storage_buffer_offset_alignment = 256; // VkPhysicalDeviceLimits::minStorageBufferOffsetAlignment
    uint32_t compute_units = 28;           // RX 6600 = 28 CUs
    double vram_bandwidth_gbs = 224.0;     // RX 6600 GDDR6 14 Gbps x 128-bit
    double pcie_bandwidth_gbs = 6.8;       // PCIe 3.0 x8 sustained DMA
    bool has_vulkan = false;
    bool is_physical_gpu = false;
    bool has_int8_dot = false;
    bool has_int64 = false;
    bool has_scalar_block_layout = false;
    bool has_fp16 = false;
    bool has_16bit_storage = false;
    bool has_subgroup_size_ctrl = false;
    bool has_full_subgroups = false;
    bool has_timeline_semaphore = false;
    bool has_async_transfer_queue = false;
    bool has_push_descriptor = false;
    bool has_synchronization2 = false;
    bool nogttspill_env_set = false;
};

struct VkKernelDispatchSpec {
    std::string shader_name;
    uint32_t group_x = 1;
    uint32_t group_y = 1;
    uint32_t group_z = 1;
    uint32_t push_constant_bytes = 0;
    uint32_t lds_bytes = 0;
    uint32_t vgprs_per_lane = 48;
    uint32_t wave_size = 32;
};

#ifdef SPECTRAL_HAS_VULKAN
struct GpuBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint64_t size = 0;       // Requested logical byte size
    uint64_t alloc_size = 0; // Exact VkMemoryRequirements::size accounted against VRAM cap (fixes B-16!)
    void* mapped = nullptr;
    bool device_local = false;
};

// Standalone Vulkan 1.3 Synchronization2 H2D & D2H QFOT Barriers (fixes B-16!)
static inline void emit_h2d_qfot_barrier(
    VkCommandBuffer cmd_transfer,
    VkCommandBuffer cmd_compute,
    VkBuffer        gpu_buf,
    uint64_t        offset,
    uint64_t        size,
    uint32_t        transfer_qfam,
    uint32_t        compute_qfam) noexcept
{
    VkBufferMemoryBarrier2 rel{};
    rel.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    rel.srcStageMask        = VK_PIPELINE_STAGE_2_COPY_BIT;
    rel.srcAccessMask       = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    rel.dstStageMask        = (transfer_qfam == compute_qfam) ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE;
    rel.dstAccessMask       = (transfer_qfam == compute_qfam) ? VK_ACCESS_2_SHADER_STORAGE_READ_BIT : VK_ACCESS_2_NONE;
    rel.srcQueueFamilyIndex = transfer_qfam;
    rel.dstQueueFamilyIndex = compute_qfam;
    rel.buffer              = gpu_buf;
    rel.offset              = offset;
    rel.size                = size;
    VkDependencyInfo dep_rel{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 1, &rel, 0, nullptr};
    vkCmdPipelineBarrier2(cmd_transfer, &dep_rel);

    if (transfer_qfam != compute_qfam && cmd_compute != VK_NULL_HANDLE) {
        VkBufferMemoryBarrier2 acq = rel;
        acq.srcStageMask  = VK_PIPELINE_STAGE_2_NONE;
        acq.srcAccessMask = VK_ACCESS_2_NONE;
        acq.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        acq.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        VkDependencyInfo dep_acq{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 1, &acq, 0, nullptr};
        vkCmdPipelineBarrier2(cmd_compute, &dep_acq);
    }
}

static inline void emit_d2h_qfot_barrier(
    VkCommandBuffer cmd_compute,
    VkCommandBuffer cmd_transfer,
    VkBuffer        gpu_buf,
    uint64_t        offset,
    uint64_t        size,
    uint32_t        compute_qfam,
    uint32_t        transfer_qfam) noexcept
{
    VkBufferMemoryBarrier2 rel{};
    rel.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    rel.srcStageMask        = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    rel.srcAccessMask       = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    rel.dstStageMask        = (compute_qfam == transfer_qfam) ? VK_PIPELINE_STAGE_2_COPY_BIT : VK_PIPELINE_STAGE_2_NONE;
    rel.dstAccessMask       = (compute_qfam == transfer_qfam) ? VK_ACCESS_2_TRANSFER_READ_BIT : VK_ACCESS_2_NONE;
    rel.srcQueueFamilyIndex = compute_qfam;
    rel.dstQueueFamilyIndex = transfer_qfam;
    rel.buffer              = gpu_buf;
    rel.offset              = offset;
    rel.size                = size;
    if (cmd_compute != VK_NULL_HANDLE) {
        VkDependencyInfo dep_rel{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 1, &rel, 0, nullptr};
        vkCmdPipelineBarrier2(cmd_compute, &dep_rel);
    }

    if (compute_qfam != transfer_qfam && cmd_transfer != VK_NULL_HANDLE) {
        VkBufferMemoryBarrier2 acq = rel;
        acq.srcStageMask  = VK_PIPELINE_STAGE_2_NONE;
        acq.srcAccessMask = VK_ACCESS_2_NONE;
        acq.dstStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
        acq.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        VkDependencyInfo dep_acq{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 1, &acq, 0, nullptr};
        vkCmdPipelineBarrier2(cmd_transfer, &dep_acq);
    }
}
#endif


// ============================================================================
// Phase 3 RX 6600 (gfx1032) 16-Slab 7.5 GiB VRAM & Staging Ring Architecture
//   - Slabs 0-1  : Dense Attention (wq_a/b, wkv_a/b, wo_a/b, attn_sink, RMSNorms) — 1,150 MiB (2 x 575 MiB)
//   - Slabs 2-3  : Shared MLP + Dense First-K Layers (MXFP4 / IQ4)                —   950 MiB (2 x 475 MiB)
//   - Slabs 4-9  : Routed MoE Centroids + Spectral Cores + Hot/Warm Residuals     — 3,450 MiB (6 x 575 MiB)
//   - Slab 10    : Z-VOCAB Hot Table + Cold Basis + lm_head                       —   550 MiB
//   - Slab 11    : csa2_kv_pool Compressed MLA Latent KV Cache (c_KV, k_R)        —   640 MiB
//   - Slabs 12-13: Activation Scratchpad (4-stream mHC, QKV, MoE top-k scratch)   —   256 MiB (2 x 128 MiB)
//   - Slabs 14-15: Pinned Staging Ring (HOST_VISIBLE | HOST_COHERENT H2D/D2H)     —   128 MiB (2 x  64 MiB)
//   - Total      : 7,124 MiB <= 7,500 MiB safe cap (all 16 VkBuffer handles bound & non-null)
// ============================================================================
enum class Rx6600SlabRole : uint8_t {
    DENSE_ATTENTION = 0,
    SHARED_MLP      = 1,
    ROUTED_MOE      = 2,
    ZVOCAB_LMHEAD   = 3,
    CSA2_KV_POOL    = 4,
    ACT_SCRATCHPAD  = 5,
    STAGING_RING    = 6
};

struct Rx6600SlabSpec {
    uint32_t       slab_index;
    Rx6600SlabRole role;
    uint32_t       budget_mib;
    uint32_t       descriptor_set;
    bool           host_visible;
    const char*    label;
};

static constexpr uint64_t kRx6600Safe16SlabCapMiB = 7500ULL;
static constexpr std::array<Rx6600SlabSpec, 16> kRx6600SlabLayout = {{
    { 0u, Rx6600SlabRole::DENSE_ATTENTION, 575u, 0u, false, "slab00_dense_attn_a" },
    { 1u, Rx6600SlabRole::DENSE_ATTENTION, 575u, 0u, false, "slab01_dense_attn_b" },
    { 2u, Rx6600SlabRole::SHARED_MLP,      475u, 0u, false, "slab02_shared_mlp_a" },
    { 3u, Rx6600SlabRole::SHARED_MLP,      475u, 0u, false, "slab03_shared_mlp_b" },
    { 4u, Rx6600SlabRole::ROUTED_MOE,      575u, 1u, false, "slab04_routed_moe_0" },
    { 5u, Rx6600SlabRole::ROUTED_MOE,      575u, 1u, false, "slab05_routed_moe_1" },
    { 6u, Rx6600SlabRole::ROUTED_MOE,      575u, 1u, false, "slab06_routed_moe_2" },
    { 7u, Rx6600SlabRole::ROUTED_MOE,      575u, 1u, false, "slab07_routed_moe_3" },
    { 8u, Rx6600SlabRole::ROUTED_MOE,      575u, 1u, false, "slab08_routed_moe_4" },
    { 9u, Rx6600SlabRole::ROUTED_MOE,      575u, 1u, false, "slab09_routed_moe_5" },
    {10u, Rx6600SlabRole::ZVOCAB_LMHEAD,   550u, 2u, false, "slab10_zvocab_lmhead"},
    {11u, Rx6600SlabRole::CSA2_KV_POOL,    640u, 2u, false, "slab11_csa2_kv_pool" },
    {12u, Rx6600SlabRole::ACT_SCRATCHPAD,  128u, 3u, false, "slab12_act_scratch_a"},
    {13u, Rx6600SlabRole::ACT_SCRATCHPAD,  128u, 3u, false, "slab13_act_scratch_b"},
    {14u, Rx6600SlabRole::STAGING_RING,     64u, 3u, true,  "slab14_staging_h2d"  },
    {15u, Rx6600SlabRole::STAGING_RING,     64u, 3u, true,  "slab15_staging_d2h"  }
}};

static constexpr uint64_t rx6600_total_16slab_mib() noexcept {
    uint64_t sum = 0;
    for (const auto& s : kRx6600SlabLayout) sum += s.budget_mib;
    return sum;
}
static_assert(rx6600_total_16slab_mib() == 7124ULL, "16-slab RX 6600 budget must sum to 7,124 MiB");
static_assert(rx6600_total_16slab_mib() <= kRx6600Safe16SlabCapMiB, "16-slab RX 6600 budget must be <= 7,500 MiB safe cap");

struct StorageBufferSlice {
#ifdef SPECTRAL_HAS_VULKAN
    VkBuffer     buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size   = VK_WHOLE_SIZE;
#else
    uint64_t     buffer = 0;
    uint64_t     offset = 0;
    uint64_t     size   = 0;
#endif
};

// ============================================================================
// VramSlabAllocator (B-16 Fix):
//   - <= 30 contiguous 256 MiB DEVICE_LOCAL slabs + 24 MiB MALL_HOT slab
//   - Strict RX6600_SAFE_VRAM_BYTES (7,680 MiB = 8,053,063,680 B) hard ceiling
//   - Exact req.size tracking & free-range reclamation
//   - Fail-closed PreparedContract validation (zero Engram bytes in VRAM!)
// ============================================================================
class VramSlabAllocator {
public:
    static constexpr uint64_t RX6600_CAP_BYTES = spectral::RX6600_SAFE_VRAM_BYTES; // 7,680 MiB
    static constexpr uint64_t SLAB_SIZE_BYTES  = 256ULL * 1024ULL * 1024ULL;      // 256 MiB
    static constexpr uint32_t MAX_REGULAR_SLABS = 30u;                             // <= 30 * 256 MiB = 7,680 MiB
    static constexpr uint64_t MALL_HOT_BYTES   = 24ULL * 1024ULL * 1024ULL;       // 24 MiB Infinity Cache hot slab

    struct SubAlloc {
#ifdef SPECTRAL_HAS_VULKAN
        VkBuffer buffer = VK_NULL_HANDLE;
#else
        uint64_t buffer = 0;
#endif
        uint64_t offset          = 0;
        uint64_t requested_bytes = 0;
        uint64_t aligned_bytes   = 0;
        uint32_t slab_index      = UINT32_MAX;
        bool     is_mall_hot     = false;
        bool     ok              = false;
    };

    struct Slab {
#ifdef SPECTRAL_HAS_VULKAN
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkBuffer       buffer = VK_NULL_HANDLE;
#endif
        uint64_t requested_capacity = 0;
        uint64_t req_size           = 0; // Exact VkMemoryRequirements::size
        uint64_t cursor             = 0;
        uint64_t live_bytes         = 0;
        uint32_t live_allocs        = 0;
        bool     is_mall_hot        = false;
        bool     backing_allocated  = false;
        std::vector<std::pair<uint64_t, uint64_t>> free_ranges; // [offset, length]
    };

    uint64_t total_allocated_req_bytes() const noexcept { return total_allocated_req_bytes_; }
    uint64_t total_in_use_bytes() const noexcept { return total_in_use_bytes_; }
    uint64_t mall_hot_used_bytes() const noexcept { return mall_hot_used_bytes_; }
    size_t   slab_count() const noexcept { return slabs_.size(); }
    uint32_t regular_slab_count() const noexcept { return regular_slab_count_; }

    static bool validate_contract(const spectral::PreparedContract& contract, std::string& err_out) {
        return contract.validate(err_out);
    }

    // Accounting-only tracked allocation (useful both standalone and under unit tests without VkDevice)
    bool alloc_tracked_virtual(uint64_t requested_bytes, uint64_t alignment, bool prefer_mall_hot,
                               uint64_t hw_req_granularity, SubAlloc& out) {
        out = SubAlloc{};
        if (requested_bytes == 0) return false;
        const uint64_t align_mask = std::max<uint64_t>(alignment, 256ULL) - 1ULL;
        const uint64_t aligned_sz = (requested_bytes + align_mask) & ~align_mask;

        if (try_suballocate_existing(requested_bytes, aligned_sz, align_mask, prefer_mall_hot, out)) {
            return true;
        }

        const uint64_t base_sz = prefer_mall_hot
            ? std::max(MALL_HOT_BYTES, aligned_sz)
            : std::max(SLAB_SIZE_BYTES, aligned_sz);
        const uint64_t gran = std::max<uint64_t>(hw_req_granularity, 4096ULL);
        const uint64_t req_sz = ((base_sz + gran - 1ULL) / gran) * gran;

        if (!prefer_mall_hot && regular_slab_count_ >= MAX_REGULAR_SLABS) return false;
        if (prefer_mall_hot && has_mall_hot_slab_) return false;
        if (req_sz > RX6600_CAP_BYTES || total_allocated_req_bytes_ > RX6600_CAP_BYTES - req_sz) {
            return false;
        }

        Slab s{};
        s.requested_capacity = base_sz;
        s.req_size           = req_sz;
        s.cursor             = aligned_sz;
        s.live_bytes         = aligned_sz;
        s.live_allocs        = 1u;
        s.is_mall_hot        = prefer_mall_hot;
        s.backing_allocated  = false;

        const uint32_t sidx = static_cast<uint32_t>(slabs_.size());
        slabs_.push_back(std::move(s));
        total_allocated_req_bytes_ += req_sz;
        total_in_use_bytes_ += aligned_sz;
        if (prefer_mall_hot) {
            has_mall_hot_slab_ = true;
            mall_hot_used_bytes_ += aligned_sz;
        } else {
            ++regular_slab_count_;
        }

        out.offset          = 0;
        out.requested_bytes = requested_bytes;
        out.aligned_bytes   = aligned_sz;
        out.slab_index      = sidx;
        out.is_mall_hot     = prefer_mall_hot;
        out.ok              = true;
        return true;
    }

#ifdef SPECTRAL_HAS_VULKAN
    bool alloc_tracked(
        VkDevice device,
        VkPhysicalDevice phys_dev,
        uint64_t requested_bytes,
        uint64_t alignment,
        bool prefer_mall_hot,
        SubAlloc& out)
    {
        out = SubAlloc{};
        if (device == VK_NULL_HANDLE || phys_dev == VK_NULL_HANDLE || requested_bytes == 0) return false;
        const uint64_t align_mask = std::max<uint64_t>(alignment, 256ULL) - 1ULL;
        const uint64_t aligned_sz = (requested_bytes + align_mask) & ~align_mask;

        if (try_suballocate_existing(requested_bytes, aligned_sz, align_mask, prefer_mall_hot, out)) {
            return true;
        }

        if (!prefer_mall_hot && regular_slab_count_ >= MAX_REGULAR_SLABS) return false;
        if (prefer_mall_hot && has_mall_hot_slab_) return false;

        const uint64_t new_slab_sz = prefer_mall_hot
            ? std::max(MALL_HOT_BYTES, aligned_sz)
            : std::max(SLAB_SIZE_BYTES, aligned_sz);

        if (new_slab_sz > RX6600_CAP_BYTES || total_allocated_req_bytes_ > RX6600_CAP_BYTES - new_slab_sz) {
            return false;
        }

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size  = new_slab_sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        Slab s{};
        if (vkCreateBuffer(device, &bci, nullptr, &s.buffer) != VK_SUCCESS) {
            return false;
        }

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, s.buffer, &req);

        // Enforce strict 7,680 MiB hard ceiling on EXACT hardware req.size BEFORE vkAllocateMemory!
        if (req.size > RX6600_CAP_BYTES || total_allocated_req_bytes_ > RX6600_CAP_BYTES - req.size) {
            vkDestroyBuffer(device, s.buffer, nullptr);
            return false;
        }

        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys_dev, &mp);
        uint32_t mt = UINT32_MAX;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                ((mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                mt = i;
                break;
            }
        }
        if (mt == UINT32_MAX) {
            vkDestroyBuffer(device, s.buffer, nullptr);
            return false;
        }

        VkMemoryAllocateInfo mai{};
        mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize  = req.size;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(device, &mai, nullptr, &s.memory) != VK_SUCCESS) {
            vkDestroyBuffer(device, s.buffer, nullptr);
            return false;
        }
        if (vkBindBufferMemory(device, s.buffer, s.memory, 0) != VK_SUCCESS) {
            vkFreeMemory(device, s.memory, nullptr);
            vkDestroyBuffer(device, s.buffer, nullptr);
            return false;
        }

        s.requested_capacity = new_slab_sz;
        s.req_size           = req.size;
        s.cursor             = aligned_sz;
        s.live_bytes         = aligned_sz;
        s.live_allocs        = 1u;
        s.is_mall_hot        = prefer_mall_hot;
        s.backing_allocated  = true;

        const uint32_t sidx = static_cast<uint32_t>(slabs_.size());
        const VkBuffer buf_handle = s.buffer;
        slabs_.push_back(std::move(s));
        total_allocated_req_bytes_ += req.size;
        total_in_use_bytes_ += aligned_sz;
        if (prefer_mall_hot) {
            has_mall_hot_slab_ = true;
            mall_hot_used_bytes_ += aligned_sz;
        } else {
            ++regular_slab_count_;
        }

        out.buffer          = buf_handle;
        out.offset          = 0;
        out.requested_bytes = requested_bytes;
        out.aligned_bytes   = aligned_sz;
        out.slab_index      = sidx;
        out.is_mall_hot     = prefer_mall_hot;
        out.ok              = true;
        return true;
    }

    void destroy_all(VkDevice device) {
        if (device != VK_NULL_HANDLE) {
            for (auto& s : slabs_) {
                if (s.backing_allocated) {
                    if (s.buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, s.buffer, nullptr);
                    if (s.memory != VK_NULL_HANDLE) vkFreeMemory(device, s.memory, nullptr);
                }
            }
        }
        slabs_.clear();
        total_allocated_req_bytes_ = 0;
        total_in_use_bytes_        = 0;
        mall_hot_used_bytes_       = 0;
        regular_slab_count_        = 0;
        has_mall_hot_slab_         = false;
    }
#endif

    void free_tracked(SubAlloc& sub) noexcept {
        if (!sub.ok || sub.slab_index >= slabs_.size()) return;
        Slab& s = slabs_[sub.slab_index];
        if (s.live_bytes >= sub.aligned_bytes) s.live_bytes -= sub.aligned_bytes;
        else                                   s.live_bytes = 0;
        if (total_in_use_bytes_ >= sub.aligned_bytes) total_in_use_bytes_ -= sub.aligned_bytes;
        else                                          total_in_use_bytes_ = 0;
        if (sub.is_mall_hot) {
            if (mall_hot_used_bytes_ >= sub.aligned_bytes) mall_hot_used_bytes_ -= sub.aligned_bytes;
            else                                           mall_hot_used_bytes_ = 0;
        }
        if (s.live_allocs > 0u) --s.live_allocs;
        if (s.live_allocs == 0u) {
            s.cursor = 0;
            s.free_ranges.clear();
        } else {
            s.free_ranges.emplace_back(sub.offset, sub.aligned_bytes);
        }
        sub = SubAlloc{};
    }

    void reset_virtual() noexcept {
        slabs_.clear();
        total_allocated_req_bytes_ = 0;
        total_in_use_bytes_        = 0;
        mall_hot_used_bytes_       = 0;
        regular_slab_count_        = 0;
        has_mall_hot_slab_         = false;
    }

private:
    bool try_suballocate_existing(
        uint64_t requested_bytes, uint64_t aligned_sz, uint64_t align_mask,
        bool prefer_mall_hot, SubAlloc& out)
    {
        for (uint32_t idx = 0; idx < static_cast<uint32_t>(slabs_.size()); ++idx) {
            Slab& s = slabs_[idx];
            if (s.is_mall_hot != prefer_mall_hot) continue;

            // Check reclaimed free ranges first
            for (size_t fi = 0; fi < s.free_ranges.size(); ++fi) {
                const uint64_t r_off = s.free_ranges[fi].first;
                const uint64_t r_len = s.free_ranges[fi].second;
                const uint64_t a_off = (r_off + align_mask) & ~align_mask;
                const uint64_t pad   = a_off - r_off;
                if (pad <= r_len && aligned_sz <= (r_len - pad)) {
                    const uint64_t rem = r_len - pad - aligned_sz;
                    if (rem >= 256ULL) {
                        s.free_ranges[fi] = {a_off + aligned_sz, rem};
                    } else {
                        s.free_ranges.erase(s.free_ranges.begin() + static_cast<std::ptrdiff_t>(fi));
                    }
                    s.live_bytes += aligned_sz;
                    ++s.live_allocs;
                    total_in_use_bytes_ += aligned_sz;
                    if (prefer_mall_hot) mall_hot_used_bytes_ += aligned_sz;
#ifdef SPECTRAL_HAS_VULKAN
                    out.buffer = s.buffer;
#endif
                    out.offset          = a_off;
                    out.requested_bytes = requested_bytes;
                    out.aligned_bytes   = aligned_sz;
                    out.slab_index      = idx;
                    out.is_mall_hot     = prefer_mall_hot;
                    out.ok              = true;
                    return true;
                }
            }

            // Otherwise bump cursor
            const uint64_t a_off = (s.cursor + align_mask) & ~align_mask;
            if (a_off + aligned_sz <= s.requested_capacity) {
                s.cursor = a_off + aligned_sz;
                s.live_bytes += aligned_sz;
                ++s.live_allocs;
                total_in_use_bytes_ += aligned_sz;
                if (prefer_mall_hot) mall_hot_used_bytes_ += aligned_sz;
#ifdef SPECTRAL_HAS_VULKAN
                out.buffer = s.buffer;
#endif
                out.offset          = a_off;
                out.requested_bytes = requested_bytes;
                out.aligned_bytes   = aligned_sz;
                out.slab_index      = idx;
                out.is_mall_hot     = prefer_mall_hot;
                out.ok              = true;
                return true;
            }
        }
        return false;
    }

    std::vector<Slab> slabs_;
    uint64_t total_allocated_req_bytes_ = 0;
    uint64_t total_in_use_bytes_        = 0;
    uint64_t mall_hot_used_bytes_       = 0;
    uint32_t regular_slab_count_        = 0;
    bool     has_mall_hot_slab_         = false;
};

// ============================================================================
// Zero-Copy PCIe 3.0 x8 Double-Buffered DMA Staging Ring (B-16 Fix)
//   - Binds directly to persistently-mapped Vulkan HOST_COHERENT / HOST_CACHED slots
//     (zero intermediate memcpy when Vulkan is active; falls back cleanly to AlignedVec)
// ============================================================================
class PcieDmaStagingRing {
public:
    static constexpr size_t kSlots = 2;

    explicit PcieDmaStagingRing(size_t slot_bytes = 8ULL * 1024ULL * 1024ULL)
        : slot_bytes_((slot_bytes + 63u) & ~size_t(63u)) {}

    void bind_mapped_slots(void* h2d0, void* h2d1, void* d2h0, void* d2h1) noexcept {
        mapped_h2d_[0] = static_cast<uint8_t*>(h2d0);
        mapped_h2d_[1] = static_cast<uint8_t*>(h2d1);
        mapped_d2h_[0] = static_cast<uint8_t*>(d2h0);
        mapped_d2h_[1] = static_cast<uint8_t*>(d2h1);
    }

    bool has_zero_copy_mapping() const noexcept {
        return mapped_h2d_[0] != nullptr && mapped_d2h_[0] != nullptr;
    }

    size_t acquire_write_slot() noexcept {
        size_t s = write_idx_ & 1u;
        ++write_idx_;
        return s;
    }

    uint64_t slot_timeline(size_t slot) const noexcept { return slot_timeline_[slot & 1u]; }

    uint8_t* h2d_mapped_ptr(size_t slot) noexcept {
        const size_t s = slot & 1u;
        if (mapped_h2d_[s]) return mapped_h2d_[s];
        ensure_fallback_slot(s);
        return host_slots_[s].data();
    }

    const uint8_t* d2h_mapped_ptr(size_t slot) const noexcept {
        const size_t s = slot & 1u;
        if (mapped_d2h_[s]) return mapped_d2h_[s];
        return host_slots_[s].empty() ? nullptr : host_slots_[s].data();
    }

    uint8_t* slot_ptr(size_t slot) noexcept { return h2d_mapped_ptr(slot); }
    const uint8_t* slot_ptr(size_t slot) const noexcept {
        const size_t s = slot & 1u;
        if (mapped_h2d_[s]) return mapped_h2d_[s];
        return host_slots_[s].empty() ? nullptr : host_slots_[s].data();
    }

    uint64_t stage_h2d(size_t slot, const void* src, size_t nbytes) noexcept {
        const size_t s = slot & 1u;
        const size_t cp = std::min(nbytes, slot_bytes_);
        uint8_t* dst = h2d_mapped_ptr(s);
        if (src && dst && cp > 0 && src != dst) std::memcpy(dst, src, cp);
        total_h2d_bytes_ += cp;
        slot_timeline_[s] = ++timeline_counter_;
        return slot_timeline_[s];
    }

    uint64_t record_d2h(size_t slot, void* dst, size_t nbytes) noexcept {
        const size_t s = slot & 1u;
        const size_t cp = std::min(nbytes, slot_bytes_);
        const uint8_t* src = d2h_mapped_ptr(s);
        if (dst && src && cp > 0 && dst != src) std::memcpy(dst, src, cp);
        total_d2h_bytes_ += cp;
        slot_timeline_[s] = ++timeline_counter_;
        return slot_timeline_[s];
    }

    size_t slot_bytes() const noexcept { return slot_bytes_; }
    uint64_t timeline_value() const noexcept { return timeline_counter_; }
    uint64_t total_h2d_bytes() const noexcept { return total_h2d_bytes_; }
    uint64_t total_d2h_bytes() const noexcept { return total_d2h_bytes_; }

private:
    void ensure_fallback_slot(size_t s) {
        if (host_slots_[s].size() < slot_bytes_) {
            host_slots_[s].assign(slot_bytes_, 0u);
        }
    }

    size_t slot_bytes_ = 0;
    size_t write_idx_ = 0;
    uint64_t timeline_counter_ = 0;
    uint64_t total_h2d_bytes_ = 0;
    uint64_t total_d2h_bytes_ = 0;
    std::array<uint8_t*, kSlots> mapped_h2d_{nullptr, nullptr};
    std::array<uint8_t*, kSlots> mapped_d2h_{nullptr, nullptr};
    std::array<AlignedVec<uint8_t>, kSlots> host_slots_;
    std::array<uint64_t, kSlots> slot_timeline_{};
};

class VkRdna2Context {
public:
    static constexpr uint64_t kRx6600SafeVramBytes = spectral::RX6600_SAFE_VRAM_BYTES; // 7,680 MiB
    static constexpr uint64_t kFdirFenceTimeoutNs  = 500ULL * 1000ULL * 1000ULL;       // 500 ms FDIR watchdog

    static uint64_t effective_vram_cap_bytes() noexcept {
        return std::min<uint64_t>(
            kRx6600SafeVramBytes,
            static_cast<uint64_t>(spectral::HardwareTopology::cached().derive_tuning().vram_safe_cap_mib) * 1024ULL * 1024ULL);
    }

    explicit VkRdna2Context(size_t dma_ring_slot_bytes = 4ULL * 1024ULL * 1024ULL)
        : dma_ring_(dma_ring_slot_bytes) {
        const char* radv = std::getenv("RADV_PERFTEST");
        caps_.nogttspill_env_set = (radv != nullptr && std::string(radv).find("nogttspill") != std::string::npos);
#ifdef SPECTRAL_HAS_VULKAN
        init_vulkan();
#else
        caps_.has_vulkan = false;
        caps_.device_name = "AVX2-CPU-ZenPlus-Fallback (Vulkan SDK not linked; RDNA2 SPIR-V shaders ready)";
        caps_.vram_budget_bytes = kRx6600SafeVramBytes;
#endif
    }

    ~VkRdna2Context() {
#ifdef SPECTRAL_HAS_VULKAN
        cleanup_vulkan();
#endif
    }

    VkRdna2Context(const VkRdna2Context&) = delete;
    VkRdna2Context& operator=(const VkRdna2Context&) = delete;

    const DeviceCaps& caps() const noexcept { return caps_; }
    PcieDmaStagingRing& dma_ring() noexcept { return dma_ring_; }
    const PcieDmaStagingRing& dma_ring() const noexcept { return dma_ring_; }
    VramSlabAllocator& slab_allocator() noexcept { return slab_alloc_; }
    const VramSlabAllocator& slab_allocator() const noexcept { return slab_alloc_; }

    bool is_device_lost() const noexcept { return device_lost_.load(std::memory_order_acquire); }
    const std::string& last_fdir_error() const noexcept { return last_fdir_error_; }
    void simulate_device_loss_for_test() noexcept {
        device_lost_.store(true, std::memory_order_release);
        last_fdir_error_ = "FDIR simulated VK_ERROR_DEVICE_LOST / watchdog trip";
    }
    void clear_device_loss() noexcept {
        device_lost_.store(false, std::memory_order_release);
        last_fdir_error_.clear();
    }

    bool has_physical_gpu() const noexcept {
        return caps_.has_vulkan && caps_.is_physical_gpu;
    }
    bool is_gpu_ready() const noexcept {
        return caps_.has_vulkan && caps_.is_physical_gpu && !is_device_lost();
    }
    bool has_pipeline(const std::string& name) const noexcept {
        return registered_shaders_.find(name) != registered_shaders_.end();
    }

    // Wrap-safe atomic RX 6600 7.5 GiB VRAM budget enforcement (unified with slab allocator)
    bool reserve_vram(uint64_t bytes) noexcept {
        uint64_t cur = vram_allocated_bytes_.load(std::memory_order_relaxed);
        while (true) {
            const uint64_t slab_res = slab_alloc_.total_allocated_req_bytes();
            if (bytes > kRx6600SafeVramBytes || slab_res > kRx6600SafeVramBytes ||
                cur > (kRx6600SafeVramBytes - slab_res) ||
                bytes > (kRx6600SafeVramBytes - slab_res - cur)) {
                return false;
            }
            if (vram_allocated_bytes_.compare_exchange_weak(cur, cur + bytes, std::memory_order_acq_rel)) return true;
        }
    }

    void release_vram(uint64_t bytes) noexcept {
        uint64_t cur = vram_allocated_bytes_.load(std::memory_order_relaxed);
        while (true) {
            uint64_t next = (bytes >= cur) ? 0ULL : (cur - bytes);
            if (vram_allocated_bytes_.compare_exchange_weak(cur, next, std::memory_order_acq_rel)) return;
        }
    }

    uint64_t vram_allocated_bytes() const noexcept {
        return vram_allocated_bytes_.load(std::memory_order_relaxed) + slab_alloc_.total_allocated_req_bytes();
    }

    // ========================================================================
    // Aligned Push-Constant Contracts for ALL 17 v12.0 RDNA 2 Wave32 Shaders
    // ========================================================================
    struct alignas(16) QawUnifiedPushConsts {
        uint32_t rows = 0, cols = 0, rank = 0, flags = 0;
        uint32_t v_payload_off = 0, u_payload_off = 0, alpha_off = 0, mode_desc_off = 0;
    };
    static_assert(sizeof(QawUnifiedPushConsts) == 32);

    struct alignas(16) Mpo2ContractPushConsts {
        uint32_t m1 = 0, m2 = 0, n1 = 0, n2 = 0;
        uint32_t chi = 0, stage = 0, bits_g1 = 2, bits_g2 = 2;
    };
    static_assert(sizeof(Mpo2ContractPushConsts) == 32);

    struct alignas(16) RmsRhtFusedPushConsts {
        uint32_t hidden_size = 0, rht_seed_lo = 0, rht_seed_hi = 0;
        float    eps = 1e-20f;
        uint32_t mode = 0, pow2_exp = 0, pow3_exp = 0, pow5_exp = 0;
    };
    static_assert(sizeof(RmsRhtFusedPushConsts) == 32);

    struct alignas(16) Iq4NlPushConsts {
        uint32_t rows = 0, cols = 0, batch_m = 1, pad0 = 0;
        uint32_t pad1 = 0, pad2 = 0, pad3 = 0, pad4 = 0;
    };
    static_assert(sizeof(Iq4NlPushConsts) == 32);

    struct alignas(16) TiledSherryPushConsts {
        uint32_t rows = 0, cols = 0, batch_m = 1, groups_per_row = 0;
        uint32_t use_bcos = 1, pad0 = 0, pad1 = 0, pad2 = 0;
    };
    static_assert(sizeof(TiledSherryPushConsts) == 32);

    struct alignas(16) Leech24PushConsts {
        uint32_t rows = 0, cols = 0, blocks_per_row = 0, mode = 1u;
        uint32_t batch_m = 1u, pad0 = 0, pad1 = 0, pad2 = 0;
    };
    static_assert(sizeof(Leech24PushConsts) == 32);

    struct alignas(16) ButterflyV10PushConsts {
        uint32_t rows = 0, cols = 0, expert_id = 0, left_stages = 2;
        uint32_t right_stages = 2;
        float    expert_scale = 1.0f;
        uint32_t flags = 0, pad1 = 0;
    };
    static_assert(sizeof(ButterflyV10PushConsts) == 32);

    struct alignas(16) GkpV11PushConsts {
        uint32_t rows = 0, cols = 0, blocks_per_row = 0, base_mode = 1u;
        uint32_t left_stages = 0, right_stages = 0, r_out = 0, has_tail = 0;
    };
    static_assert(sizeof(GkpV11PushConsts) == 32);

    struct alignas(16) CptcPushConsts {
        uint32_t rows = 0, cols = 0, batch_m = 1, bpw = 3;
        uint32_t state_bits = 16, row_stream_bytes = 0, groups_per_row = 0, flags = 1u;
    };
    static_assert(sizeof(CptcPushConsts) == 32);

    struct alignas(16) PlasmaSherryPushConsts {
        uint32_t rows = 0, cols = 0, debye_rank = 8, delta_nnz = 0;
        uint32_t flags = 1, seed_lo = 0, seed_hi = 0, groups_per_row = 0;
    };
    static_assert(sizeof(PlasmaSherryPushConsts) == 32);

    struct alignas(4) Csa2FlashPushConsts {
        uint32_t seq_len = 0, head_dim = 512, num_heads = 64, num_kv_heads = 1;
        float    inv_sqrt_d = 0.04419417f;
    };
    static_assert(sizeof(Csa2FlashPushConsts) == 20);

    struct alignas(16) MegaMhcPushConsts {
        uint32_t hidden_vec4 = 0, sinkhorn_iters = 20, mode = 0, hidden_dim = 0;
        float    eps = 1e-6f;
        uint32_t pad0 = 0, pad1 = 0, pad2 = 0;
    };
    static_assert(sizeof(MegaMhcPushConsts) == 32);

    struct alignas(16) UslaV2PushConsts {
        uint32_t hidden_dim = 0, num_branches = 4, num_bands = 64, pass_idx = 0;
        uint32_t floquet_period = 3;
        float    base_kappa = 0.25f;
        float    floquet_dir = 1.0f;
        uint32_t pad0 = 0;
    };
    static_assert(sizeof(UslaV2PushConsts) == 32);

    struct alignas(16) QawmMoeSwigluPushConsts {
        uint32_t out_dim = 0, in_dim = 0, basis_rank = 0, top_k = 6;
        uint32_t inter_dim = 0, flags = 0;
        float    route_scale = 1.5f;
        uint32_t pad0 = 0;
    };
    static_assert(sizeof(QawmMoeSwigluPushConsts) == 32);

    struct alignas(4) KvPolar2PushConsts {
        uint32_t seq_len = 0, head_dim = 128, num_heads = 32, num_kv_heads = 8;
        float    inv_sqrt_d = 0.08838835f;
    };
    static_assert(sizeof(KvPolar2PushConsts) == 20);

    struct alignas(4) TiedEmbedPushConsts {
        uint32_t vocab_size = 0, rank = 256;
    };
    static_assert(sizeof(TiedEmbedPushConsts) == 8);

    struct alignas(4) LittleBit2PushConsts {
        uint32_t M = 0, N = 0, rank = 0, stage = 0;
        uint32_t words_per_row = 0, has_scales = 1u, pad0 = 0, pad1 = 0;
    };
    static_assert(sizeof(LittleBit2PushConsts) == 32);

    // Phase 3 Production RDNA 2 Wave32 Push-Constant Contracts (5 new wired kernels)
    struct alignas(16) Mxfp4GemvPushConsts {
        uint32_t rows = 0, cols = 0, blocks_per_row = 0, flags = 0;
        float    alpha_scale = 1.0f;
        uint32_t pad0 = 0, pad1 = 0, pad2 = 0;
    };
    static_assert(sizeof(Mxfp4GemvPushConsts) == 32);

    struct alignas(16) MlaAbsorbedPushConsts {
        uint32_t seq_len = 0, d_c = 512, d_rope = 64, num_heads = 64;
        float    attn_scale = 0.04419417f, mscale = 1.0f;
        uint32_t flags = 1u, pad0 = 0;
    };
    static_assert(sizeof(MlaAbsorbedPushConsts) == 32);

    struct alignas(16) MhcSinkhornPushConsts {
        uint32_t hidden_dim = 0, sinkhorn_iters = 10, mode = 0, flags = 1u;
        float    eps = 1e-8f;
        uint32_t pad0 = 0, pad1 = 0, pad2 = 0;
    };
    static_assert(sizeof(MhcSinkhornPushConsts) == 32);

    struct alignas(16) EngramConvGatePushConsts {
        uint32_t hidden_dim = 0, engram_dim = 0, kernel_size = 4, num_heads = 8;
        float    eps = 1e-6f;
        uint32_t flags = 1u, pad0 = 0, pad1 = 0;
    };
    static_assert(sizeof(EngramConvGatePushConsts) == 32);

    struct alignas(16) RmsNormFusedPushConsts {
        uint32_t hidden_dim = 0, num_rows = 1, flags = 0, pad0 = 0;
        float    eps = 1e-6f;
        uint32_t pad1 = 0, pad2 = 0, pad3 = 0;
    };
    static_assert(sizeof(RmsNormFusedPushConsts) == 32);

    static void record_gpu_parity_evidence(
        tesseract::KernelEvidenceRecord& ev,
        float max_abs_diff,
        bool passed
    ) noexcept {
        ev.max_abs_diff_vs_ref = max_abs_diff;
        ev.parity_verified = passed;
        if (passed && ev.executed_backend == tesseract::ExecutedBackend::VULKAN_RDNA2 && !ev.fallback_occurred) {
            ev.maturity = tesseract::MaturityLevel::C3;
        }
    }

    // Legacy v9.5 / v10 / v11 pipeline registrations (preserved 100% for existing callers & Test 88)
    bool register_cptc_trellis_pipeline(const std::string& spv_path,
                                        tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "cptc_trellis_gemv_v95", "spectral.spirv.rdna2.v95",
            "cptc_trellis_gemv.spv:missing", spv_path, 6u, sizeof(CptcPushConsts), 1e-4f, out_evidence);
    }

    bool register_butterfly_v10_pipeline(const std::string& spv_path,
                                         tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "butterfly_orbit_cptc_gemv_v10", "spectral.spirv.rdna2.v10",
            "butterfly_orbit_cptc_gemv.spv:missing", spv_path, 6u, sizeof(ButterflyV10PushConsts), 1e-4f, out_evidence);
    }

    bool register_leech24_pipeline(const std::string& spv_path,
                                   tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "leech24_gemv_v11", "spectral.spirv.rdna2.v11.leech24",
            "leech24_gemv.spv:missing", spv_path, 5u, sizeof(Leech24PushConsts), 1e-4f, out_evidence);
    }

    bool register_gkp_v11_pipeline(const std::string& spv_path,
                                   tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "gkp_clifford_moe_v11", "spectral.spirv.rdna2.v11.gkp",
            "gkp_clifford_moe_v11.spv:missing", spv_path, 12u, sizeof(GkpV11PushConsts), 1e-4f, out_evidence);
    }

    // v12.0 Pipeline Registrations (all 17 RDNA 2 Wave32 shaders)
    bool register_qaw_unified_pipeline(const std::string& spv_path,
                                       tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "qaw_unified_gemv_v12", "spectral.spirv.rdna2.v12.qaw",
            "qaw_unified_gemv.spv:missing", spv_path, 5u, sizeof(QawUnifiedPushConsts), 1e-4f, out_evidence);
    }

    bool register_mpo2_contract_pipeline(const std::string& spv_path,
                                         tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "mpo2_contract_gemv_v12", "spectral.spirv.rdna2.v12.mpo2",
            "mpo2_contract_gemv.spv:missing", spv_path, 6u, sizeof(Mpo2ContractPushConsts), 1e-4f, out_evidence);
    }

    bool register_rms_rht_pipeline(const std::string& spv_path,
                                   tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "rms_rht_fused_v12", "spectral.spirv.rdna2.v12.rmsrht",
            "rms_rht_fused.spv:missing", spv_path, 3u, sizeof(RmsRhtFusedPushConsts), 1e-4f, out_evidence);
    }

    bool register_iq4_nl_pipeline(const std::string& spv_path,
                                  tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "iq4_nl_gemv_v12", "spectral.spirv.rdna2.v12.iq4",
            "iq4_nl_gemv.spv:missing", spv_path, 4u, sizeof(Iq4NlPushConsts), 1e-4f, out_evidence);
    }

    bool register_tiled_sherry_pipeline(const std::string& spv_path,
                                        tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "tiled_sherry_gemv_v12", "spectral.spirv.rdna2.v12.sherry",
            "tiled_sherry_gemv.spv:missing", spv_path, 6u, sizeof(TiledSherryPushConsts), 1e-4f, out_evidence);
    }

    bool register_plasma_sherry_pipeline(const std::string& spv_path,
                                         tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "plasma_sherry_gemv_v12", "spectral.spirv.rdna2.v12.plasma",
            "plasma_sherry_gemv.spv:missing", spv_path, 9u, sizeof(PlasmaSherryPushConsts), 1e-4f, out_evidence);
    }

    bool register_csa2_attn_pipeline(const std::string& spv_path,
                                     tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "csa2_fp4_attn_v12", "spectral.spirv.rdna2.v12.csa2",
            "csa2_fp4_attn.spv:missing", spv_path, 6u, sizeof(Csa2FlashPushConsts), 1e-4f, out_evidence);
    }

    bool register_mega_mhc_pipeline(const std::string& spv_path,
                                    tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "mega_mhc_v12", "spectral.spirv.rdna2.v12.mhc",
            "mega_mhc.spv:missing", spv_path, 5u, sizeof(MegaMhcPushConsts), 1e-4f, out_evidence);
    }

    bool register_usla_v2_pipeline(const std::string& spv_path,
                                   tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "usla_v2_floquet_kuramoto_v12", "spectral.spirv.rdna2.v12.usla_v2",
            "usla_v2_floquet_kuramoto.spv:missing", spv_path, 5u, sizeof(UslaV2PushConsts), 1e-4f, out_evidence);
    }

    bool register_qawm_moe_swiglu_pipeline(const std::string& spv_path,
                                           tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "qawm_moe_swiglu_fused_v12", "spectral.spirv.rdna2.v12.qawm_moe_swiglu",
            "qawm_moe_swiglu_fused.spv:missing", spv_path, 7u, sizeof(QawmMoeSwigluPushConsts), 1e-4f, out_evidence);
    }

    bool register_kv_polar2_pipeline(const std::string& spv_path,
                                     tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "kv_polar2_attn_v12", "spectral.spirv.rdna2.v12.kv_polar2",
            "kv_polar2_attn.spv:missing", spv_path, 6u, sizeof(KvPolar2PushConsts), 1e-4f, out_evidence);
    }

    bool register_tied_embed_pipeline(const std::string& spv_path,
                                      tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "tied_embed_lmhead_v12", "spectral.spirv.rdna2.v12.tied_embed",
            "tied_embed_lmhead.spv:missing", spv_path, 4u, sizeof(TiedEmbedPushConsts), 1e-4f, out_evidence);
    }

    bool register_littlebit2_joint_itq_pipeline(const std::string& spv_path,
                                                tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "littlebit2_joint_itq_gemv_v12", "spectral.spirv.rdna2.v12.littlebit2_joint_itq",
            "littlebit2_joint_itq_gemv.spv:missing", spv_path, 8u, sizeof(LittleBit2PushConsts), 1e-4f, out_evidence);
    }

    // Phase 3 Production Pipeline Registrations (1-to-1 with CMakeLists.txt SPIR-V targets)
    bool register_mxfp4_gemv_pipeline(const std::string& spv_path,
                                      tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "mxfp4_gemv", "spectral.spirv.rdna2.v16.mxfp4_gemv",
            "mxfp4_gemv.spv:missing", spv_path, 4u, sizeof(Mxfp4GemvPushConsts), 1e-4f, out_evidence);
    }

    bool register_mla_absorbed_decode_pipeline(const std::string& spv_path,
                                               tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "mla_absorbed_decode", "spectral.spirv.rdna2.v16.mla_absorbed_decode",
            "mla_absorbed_decode.spv:missing", spv_path, 6u, sizeof(MlaAbsorbedPushConsts), 1e-4f, out_evidence);
    }

    bool register_mhc_sinkhorn_pipeline(const std::string& spv_path,
                                        tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "mhc_sinkhorn", "spectral.spirv.rdna2.v16.mhc_sinkhorn",
            "mhc_sinkhorn.spv:missing", spv_path, 5u, sizeof(MhcSinkhornPushConsts), 1e-4f, out_evidence);
    }

    bool register_engram_conv_gate_pipeline(const std::string& spv_path,
                                            tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "engram_conv_gate", "spectral.spirv.rdna2.v16.engram_conv_gate",
            "engram_conv_gate.spv:missing", spv_path, 6u, sizeof(EngramConvGatePushConsts), 1e-4f, out_evidence);
    }

    bool register_rmsnorm_fused_pipeline(const std::string& spv_path,
                                         tesseract::KernelEvidenceRecord& out_evidence) {
        return register_evidenced_pipeline(
            "rmsnorm_fused", "spectral.spirv.rdna2.v16.rmsnorm_fused",
            "rmsnorm_fused.spv:missing", spv_path, 4u, sizeof(RmsNormFusedPushConsts), 1e-4f, out_evidence);
    }

    static std::string resolve_spv_path(const std::string& spv_dir, const char* stem) {
        const auto join = [&](const std::string& fname) {
            if (spv_dir.empty()) return fname;
            return (spv_dir.back() == '/') ? (spv_dir + fname) : (spv_dir + "/" + fname);
        };
        const std::string primary = join(std::string(stem) + ".spv");
        std::ifstream f_primary(primary, std::ios::binary);
        if (f_primary.good()) return primary;
        return join(std::string(stem) + ".comp.spv");
    }

    bool register_all_v12_pipelines(const std::string& spv_dir,
                                    std::vector<tesseract::KernelEvidenceRecord>* out_records = nullptr) {
        tesseract::KernelEvidenceRecord ev{};
        bool all_ok = true;
        auto rec = [&](bool ok) {
            all_ok = all_ok && ok;
            if (out_records) out_records->push_back(ev);
        };
        rec(register_qaw_unified_pipeline(resolve_spv_path(spv_dir, "qaw_unified_gemv"), ev));
        rec(register_mpo2_contract_pipeline(resolve_spv_path(spv_dir, "mpo2_contract_gemv"), ev));
        rec(register_rms_rht_pipeline(resolve_spv_path(spv_dir, "rms_rht_fused"), ev));
        rec(register_iq4_nl_pipeline(resolve_spv_path(spv_dir, "iq4_nl_gemv"), ev));
        rec(register_tiled_sherry_pipeline(resolve_spv_path(spv_dir, "tiled_sherry_gemv"), ev));
        rec(register_leech24_pipeline(resolve_spv_path(spv_dir, "leech24_gemv"), ev));
        rec(register_butterfly_v10_pipeline(resolve_spv_path(spv_dir, "butterfly_orbit_cptc_gemv"), ev));
        rec(register_gkp_v11_pipeline(resolve_spv_path(spv_dir, "gkp_clifford_moe_v11"), ev));
        rec(register_cptc_trellis_pipeline(resolve_spv_path(spv_dir, "cptc_trellis_gemv"), ev));
        rec(register_plasma_sherry_pipeline(resolve_spv_path(spv_dir, "plasma_sherry_gemv"), ev));
        rec(register_csa2_attn_pipeline(resolve_spv_path(spv_dir, "csa2_fp4_attn"), ev));
        rec(register_mega_mhc_pipeline(resolve_spv_path(spv_dir, "mega_mhc"), ev));
        rec(register_usla_v2_pipeline(resolve_spv_path(spv_dir, "usla_v2_floquet_kuramoto"), ev));
        rec(register_qawm_moe_swiglu_pipeline(resolve_spv_path(spv_dir, "qawm_moe_swiglu_fused"), ev));
        rec(register_kv_polar2_pipeline(resolve_spv_path(spv_dir, "kv_polar2_attn"), ev));
        rec(register_tied_embed_pipeline(resolve_spv_path(spv_dir, "tied_embed_lmhead"), ev));
        rec(register_littlebit2_joint_itq_pipeline(resolve_spv_path(spv_dir, "littlebit2_joint_itq_gemv"), ev));
        return all_ok;
    }

    // Registers all 22/22 wired SPIR-V compute pipelines (1-to-1 with CMakeLists.txt spectral_shaders)
    bool register_all_v16_pipelines(const std::string& spv_dir,
                                    std::vector<tesseract::KernelEvidenceRecord>* out_records = nullptr) {
        bool all_ok = register_all_v12_pipelines(spv_dir, out_records);
        tesseract::KernelEvidenceRecord ev{};
        auto rec = [&](bool ok) {
            all_ok = all_ok && ok;
            if (out_records) out_records->push_back(ev);
        };
        rec(register_mxfp4_gemv_pipeline(resolve_spv_path(spv_dir, "mxfp4_gemv"), ev));
        rec(register_mla_absorbed_decode_pipeline(resolve_spv_path(spv_dir, "mla_absorbed_decode"), ev));
        rec(register_mhc_sinkhorn_pipeline(resolve_spv_path(spv_dir, "mhc_sinkhorn"), ev));
        rec(register_engram_conv_gate_pipeline(resolve_spv_path(spv_dir, "engram_conv_gate"), ev));
        rec(register_rmsnorm_fused_pipeline(resolve_spv_path(spv_dir, "rmsnorm_fused"), ev));
        return all_ok;
    }

    bool register_evidenced_pipeline(
        const std::string& kernel_name,
        const char* hash_domain,
        const char* missing_tag,
        const std::string& spv_path,
        uint32_t num_storage_bindings,
        uint32_t push_constant_bytes,
        float parity_tol,
        tesseract::KernelEvidenceRecord& out_evidence
    ) {
        out_evidence = tesseract::KernelEvidenceRecord{};
        out_evidence.kernel_name       = kernel_name;
        out_evidence.requested_backend = tesseract::ExecutedBackend::VULKAN_RDNA2;
        out_evidence.executed_backend  = tesseract::ExecutedBackend::SCALAR_CPU_REF;
        out_evidence.fallback_occurred = true;
        out_evidence.parity_verified   = false;
        out_evidence.parity_tolerance  = parity_tol;
        out_evidence.maturity          = tesseract::MaturityLevel::C1;

        std::ifstream f(spv_path, std::ios::binary | std::ios::ate);
        if (!f) {
            const std::string_view miss(missing_tag);
            out_evidence.module_digest = tesseract::Sha256::hash_typed(
                hash_domain,
                std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(miss.data()), miss.size()));
            return false;
        }
        const auto sz = f.tellg();
        if (sz <= 0 || (sz % 4) != 0) return false;
        std::vector<uint32_t> code(static_cast<size_t>(sz) / 4);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(code.data()), sz);
        if (code[0] != 0x07230203u) return false;
        out_evidence.module_digest = tesseract::Sha256::hash_typed(
            hash_domain,
            std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(code.data()), code.size() * sizeof(uint32_t)));
        const bool ok = register_spirv_pipeline(kernel_name, spv_path, num_storage_bindings, push_constant_bytes);
        if (ok && caps_.has_vulkan && !is_device_lost()) {
            out_evidence.executed_backend  = tesseract::ExecutedBackend::VULKAN_RDNA2;
            out_evidence.fallback_occurred = false;
            out_evidence.maturity          = tesseract::MaturityLevel::C2;
        }
        return ok;
    }

    bool register_spirv_pipeline(
        const std::string& name,
        const std::string& spv_path,
        uint32_t num_storage_bindings,
        uint32_t push_constant_bytes
    ) {
        std::ifstream f(spv_path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        const auto sz = f.tellg();
        if (sz <= 0 || (sz % 4) != 0) return false;
        std::vector<uint32_t> code(static_cast<size_t>(sz) / 4);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(code.data()), sz);
        if (code[0] != 0x07230203u) return false;
#ifdef SPECTRAL_HAS_VULKAN
        return create_vk_pipeline(name, code, num_storage_bindings, push_constant_bytes);
#else
        (void)num_storage_bindings;
        (void)push_constant_bytes;
        registered_shaders_[name] = code.size() * 4;
        return true;
#endif
    }

    static VkKernelDispatchSpec plan_rdna2_gemv_dispatch(
        const std::string& shader_name,
        uint32_t rows,
        uint32_t rows_per_wg = 4,
        uint32_t lds_bytes = 4224,
        uint32_t vgprs_per_lane = 48
    ) noexcept {
        VkKernelDispatchSpec s;
        s.shader_name = shader_name;
        s.group_x = (rows + rows_per_wg - 1u) / rows_per_wg;
        s.group_y = 1;
        s.group_z = 1;
        s.lds_bytes = lds_bytes;
        s.vgprs_per_lane = vgprs_per_lane;
        s.wave_size = 32;
        return s;
    }

    static double estimate_rdna2_lds_occupancy(
        uint32_t lds_bytes_per_wg,
        uint32_t waves_per_wg = 4,
        uint32_t vgprs_per_lane = 48
    ) noexcept {
        uint32_t wg_lds  = (lds_bytes_per_wg == 0) ? 16u : std::min<uint32_t>(16u, 65536u / lds_bytes_per_wg);
        uint32_t waves_lds = std::min<uint32_t>(32u, wg_lds * waves_per_wg);
        uint32_t gran = ((std::max<uint32_t>(8u, vgprs_per_lane) + 7u) & ~7u);
        uint32_t waves_vgpr = std::min<uint32_t>(32u, 2u * (1024u / gran));
        uint32_t active_waves = std::min(waves_lds, waves_vgpr);
        return static_cast<double>(active_waves) / 32.0;
    }

    double estimate_pcie_overlap_efficiency(double cpu_moe_ms, uint64_t transfer_bytes) const noexcept {
        double dma_ms = (static_cast<double>(transfer_bytes) / (caps_.pcie_bandwidth_gbs * 1e9)) * 1000.0;
        if (dma_ms <= 1e-9) return 1.0;
        return std::min(1.0, cpu_moe_ms / dma_ms);
    }

    size_t registered_pipeline_count() const noexcept { return registered_shaders_.size(); }

#ifdef SPECTRAL_HAS_VULKAN
    // ========================================================================
    // Phase 3: 16-Slab RX 6600 7.5 GiB Allocation & Sub-Allocation Binding API
    // ========================================================================
    struct Rx6600SlabEntry {
        GpuBuffer buf{};
        uint64_t  cursor = 0;
        uint32_t  descriptor_set = 0;
        Rx6600SlabRole role = Rx6600SlabRole::DENSE_ATTENTION;
    };

    bool allocate_16_slab_pool() {
        if (device_ == VK_NULL_HANDLE || is_device_lost()) return false;
        if (all_16_slabs_bound()) return true;
        destroy_16_slab_pool();
        for (size_t i = 0; i < kRx6600SlabLayout.size(); ++i) {
            const auto& spec = kRx6600SlabLayout[i];
            const uint64_t bytes = static_cast<uint64_t>(spec.budget_mib) * 1024ULL * 1024ULL;
            const VkBufferUsageFlags usage = spec.host_visible
                ? (VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
                : (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            const VkMemoryPropertyFlags props = spec.host_visible
                ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            if (!create_buffer(bytes, usage, props, rx6600_slabs_[i].buf)) {
                last_fdir_error_ = std::string("FDIR 16-slab allocation failed on ") + spec.label;
                destroy_16_slab_pool();
                return false;
            }
            rx6600_slabs_[i].cursor = 0;
            rx6600_slabs_[i].descriptor_set = spec.descriptor_set;
            rx6600_slabs_[i].role = spec.role;
        }
        return all_16_slabs_bound();
    }

    void destroy_16_slab_pool() {
        for (auto& s : rx6600_slabs_) {
            if (s.buf.buffer != VK_NULL_HANDLE || s.buf.memory != VK_NULL_HANDLE) {
                destroy_buffer(s.buf);
            }
            s.cursor = 0;
        }
    }

    bool all_16_slabs_bound() const noexcept {
        for (const auto& s : rx6600_slabs_) {
            if (s.buf.buffer == VK_NULL_HANDLE) return false;
        }
        return true;
    }

    const GpuBuffer& rx6600_slab(size_t slab_idx) const noexcept {
        return rx6600_slabs_[slab_idx < rx6600_slabs_.size() ? slab_idx : 0u].buf;
    }

    StorageBufferSlice suballoc_from_rx6600_slab(size_t slab_idx, uint64_t bytes, uint64_t alignment = 256ULL) noexcept {
        StorageBufferSlice out{};
        if (slab_idx >= rx6600_slabs_.size() || bytes == 0) return out;
        auto& entry = rx6600_slabs_[slab_idx];
        if (entry.buf.buffer == VK_NULL_HANDLE) return out;
        const uint64_t eff_align = std::max<uint64_t>(alignment, caps_.min_storage_buffer_offset_alignment);
        const uint64_t mask = eff_align - 1ULL;
        const uint64_t aligned_off = (entry.cursor + mask) & ~mask;
        const uint64_t aligned_sz  = (bytes + mask) & ~mask;
        if (aligned_off > entry.buf.size || aligned_sz > (entry.buf.size - aligned_off)) return out;
        entry.cursor = aligned_off + aligned_sz;
        out.buffer = entry.buf.buffer;
        out.offset = aligned_off;
        out.size   = bytes;
        return out;
    }

    StorageBufferSlice make_slice(const VramSlabAllocator::SubAlloc& sub) const noexcept {
        StorageBufferSlice s{};
        if (!sub.ok || sub.buffer == VK_NULL_HANDLE) return s;
        const uint64_t align = std::max<uint64_t>(caps_.min_storage_buffer_offset_alignment, 256ULL);
        const uint64_t aligned_off = (sub.offset / align) * align;
        s.buffer = sub.buffer;
        s.offset = aligned_off;
        s.size   = (sub.aligned_bytes > 0) ? sub.aligned_bytes : sub.requested_bytes;
        return s;
    }

    static StorageBufferSlice make_slice(VkBuffer buf, VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE) noexcept {
        return StorageBufferSlice{buf, offset, size};
    }

    const GpuBuffer& h2d_staging(size_t slot) const noexcept { return h2d_staging_[slot & 1u]; }
    const GpuBuffer& d2h_staging(size_t slot) const noexcept { return d2h_staging_[slot & 1u]; }
    VkDevice vk_device() const noexcept { return device_; }
    VkPhysicalDevice vk_physical_device() const noexcept { return phys_dev_; }
    uint32_t compute_queue_family() const noexcept { return compute_family_; }
    uint32_t transfer_queue_family() const noexcept { return transfer_family_; }

    bool alloc_slab_buffer(uint64_t requested_bytes, uint64_t alignment, bool prefer_mall_hot,
                           VramSlabAllocator::SubAlloc& out) {
        if (device_ == VK_NULL_HANDLE || is_device_lost()) return false;
        const uint64_t used = vram_allocated_bytes();
        if (used >= kRx6600SafeVramBytes) return false;
        const uint64_t free_budget = kRx6600SafeVramBytes - used;
        if (requested_bytes > free_budget) return false;
        return slab_alloc_.alloc_tracked(device_, phys_dev_, requested_bytes, alignment, prefer_mall_hot, out);
    }

    void free_slab_buffer(VramSlabAllocator::SubAlloc& sub) noexcept {
        slab_alloc_.free_tracked(sub);
    }

    bool create_buffer(uint64_t size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, GpuBuffer& out) {
        if (device_ == VK_NULL_HANDLE || size == 0 || is_device_lost()) return false;
        const bool is_dev_local = (props & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = size;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device_, &bci, nullptr, &out.buffer) != VK_SUCCESS) {
            return false;
        }

        // Exact req.size tracking BEFORE vkAllocateMemory (fixes B-16!)
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, out.buffer, &req);
        if (is_dev_local && !reserve_vram(req.size)) {
            vkDestroyBuffer(device_, out.buffer, nullptr);
            out.buffer = VK_NULL_HANDLE;
            return false;
        }

        uint32_t mt = find_memory_type(req.memoryTypeBits, props);
        if (mt == UINT32_MAX) {
            vkDestroyBuffer(device_, out.buffer, nullptr);
            out.buffer = VK_NULL_HANDLE;
            if (is_dev_local) release_vram(req.size);
            return false;
        }

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(device_, &mai, nullptr, &out.memory) != VK_SUCCESS) {
            vkDestroyBuffer(device_, out.buffer, nullptr);
            out.buffer = VK_NULL_HANDLE;
            if (is_dev_local) release_vram(req.size);
            return false;
        }
        if (vkBindBufferMemory(device_, out.buffer, out.memory, 0) != VK_SUCCESS) {
            vkFreeMemory(device_, out.memory, nullptr);
            vkDestroyBuffer(device_, out.buffer, nullptr);
            out.memory = VK_NULL_HANDLE;
            out.buffer = VK_NULL_HANDLE;
            if (is_dev_local) release_vram(req.size);
            return false;
        }
        out.size = size;
        out.alloc_size = req.size;
        out.device_local = is_dev_local;
        if (props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
            if (vkMapMemory(device_, out.memory, 0, size, 0, &out.mapped) != VK_SUCCESS) {
                destroy_buffer(out);
                return false;
            }
        }
        return true;
    }

    void destroy_buffer(GpuBuffer& buf) {
        if (device_ == VK_NULL_HANDLE) return;
        if (buf.mapped && buf.memory) { vkUnmapMemory(device_, buf.memory); buf.mapped = nullptr; }
        if (buf.buffer) { vkDestroyBuffer(device_, buf.buffer, nullptr); buf.buffer = VK_NULL_HANDLE; }
        if (buf.memory) { vkFreeMemory(device_, buf.memory, nullptr); buf.memory = VK_NULL_HANDLE; }
        const uint64_t rel_bytes = (buf.alloc_size > 0) ? buf.alloc_size : buf.size;
        if (buf.device_local && rel_bytes > 0) release_vram(rel_bytes);
        buf.size = 0;
        buf.alloc_size = 0;
    }

    // 500 ms FDIR Timeline Watchdog (latches device_lost_ on timeout/VK_ERROR_DEVICE_LOST)
    bool wait_timeline(uint64_t value, uint64_t timeout_ns = kFdirFenceTimeoutNs) const {
        if (device_ == VK_NULL_HANDLE || timeline_sem_ == VK_NULL_HANDLE || is_device_lost()) return false;
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &timeline_sem_;
        wi.pValues = &value;
        const VkResult r = vkWaitSemaphores(device_, &wi, timeout_ns);
        if (r != VK_SUCCESS) {
            device_lost_.store(true, std::memory_order_release);
            last_fdir_error_ = (r == VK_TIMEOUT)
                ? "FDIR timeline watchdog timeout (>500 ms)"
                : ("FDIR Vulkan wait error: " + std::to_string(static_cast<int>(r)));
            return false;
        }
        return true;
    }

    bool wait_fence_fdir(VkFence fence, uint64_t timeout_ns = kFdirFenceTimeoutNs) const {
        if (device_ == VK_NULL_HANDLE || fence == VK_NULL_HANDLE || is_device_lost()) return false;
        const VkResult r = vkWaitForFences(device_, 1, &fence, VK_TRUE, timeout_ns);
        if (r != VK_SUCCESS) {
            device_lost_.store(true, std::memory_order_release);
            last_fdir_error_ = (r == VK_TIMEOUT)
                ? "FDIR fence watchdog timeout (>500 ms)"
                : ("FDIR Vulkan fence error: " + std::to_string(static_cast<int>(r)));
            return false;
        }
        return true;
    }

    bool invalidate_d2h_staging(size_t slot) const {
        if (device_ == VK_NULL_HANDLE) return false;
        const auto& buf = d2h_staging_[slot & 1u];
        if (buf.memory == VK_NULL_HANDLE) return false;
        VkMappedMemoryRange rng{};
        rng.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        rng.memory = buf.memory;
        rng.offset = 0;
        rng.size = VK_WHOLE_SIZE;
        return vkInvalidateMappedMemoryRanges(device_, 1, &rng) == VK_SUCCESS;
    }

    bool flush_h2d_staging(size_t slot, VkDeviceSize size = VK_WHOLE_SIZE) const {
        if (device_ == VK_NULL_HANDLE) return false;
        const auto& buf = h2d_staging_[slot & 1u];
        if (buf.memory == VK_NULL_HANDLE) return false;
        VkMappedMemoryRange rng{};
        rng.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        rng.memory = buf.memory;
        rng.offset = 0;
        rng.size = size;
        return vkFlushMappedMemoryRanges(device_, 1, &rng) == VK_SUCCESS;
    }

    // Async SDMA PCIe H2D copy + VK_KHR_synchronization2 QFOT release barrier (500 ms FDIR watchdog)
    bool submit_dma_copy(
        VkBuffer src,
        VkBuffer dst,
        VkDeviceSize size,
        uint64_t wait_val,
        uint64_t signal_val,
        bool release_to_compute = true
    ) {
        if (device_ == VK_NULL_HANDLE || transfer_cmd_pools_[0] == VK_NULL_HANDLE || size == 0 || is_device_lost()) {
            return false;
        }
        const size_t slot = transfer_slot_idx_++ & 1u;
        if (transfer_slot_timeline_[slot] > 0) {
            if (!wait_timeline(transfer_slot_timeline_[slot])) return false;
            transfer_slot_timeline_[slot] = 0;
        }
        vkResetCommandPool(device_, transfer_cmd_pools_[slot], 0);

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = transfer_cmd_pools_[slot];
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        if (vkAllocateCommandBuffers(device_, &cbai, &cb) != VK_SUCCESS) return false;

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);

        VkBufferCopy region{0, 0, size};
        vkCmdCopyBuffer(cb, src, dst, 1, &region);

        if (release_to_compute) {
            emit_h2d_qfot_barrier(cb, VK_NULL_HANDLE, dst, 0, size, transfer_family_, compute_family_);
        }
        vkEndCommandBuffer(cb);

        VkCommandBufferSubmitInfo cbsi{};
        cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        cbsi.commandBuffer = cb;
        VkSemaphoreSubmitInfo wsi{};
        wsi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        wsi.semaphore = timeline_sem_;
        wsi.value = wait_val;
        wsi.stageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        VkSemaphoreSubmitInfo ssi{};
        ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        ssi.semaphore = timeline_sem_;
        ssi.value = signal_val;
        ssi.stageMask = VK_PIPELINE_STAGE_2_COPY_BIT;

        VkSubmitInfo2 si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        si.waitSemaphoreInfoCount = (wait_val > 0) ? 1u : 0u;
        si.pWaitSemaphoreInfos = &wsi;
        si.commandBufferInfoCount = 1;
        si.pCommandBufferInfos = &cbsi;
        si.signalSemaphoreInfoCount = (signal_val > 0) ? 1u : 0u;
        si.pSignalSemaphoreInfos = &ssi;

        VkFence wait_fence = VK_NULL_HANDLE;
        if (signal_val == 0) {
            vkResetFences(device_, 1, &transfer_fence_);
            wait_fence = transfer_fence_;
        }
        const VkResult sr = vkQueueSubmit2(transfer_queue_, 1, &si, wait_fence);
        if (sr != VK_SUCCESS) {
            if (sr == VK_ERROR_DEVICE_LOST) {
                device_lost_.store(true, std::memory_order_release);
                last_fdir_error_ = "FDIR vkQueueSubmit2 VK_ERROR_DEVICE_LOST";
            } else if (last_fdir_error_.empty()) {
                last_fdir_error_ = "FDIR vkQueueSubmit2 error: " + std::to_string(static_cast<int>(sr));
            }
            return false;
        }
        if (signal_val > 0) {
            transfer_slot_timeline_[slot] = signal_val;
        } else {
            return wait_fence_fdir(transfer_fence_);
        }
        return true;
    }

    // D2H SDMA copy with explicit Compute -> Transfer QFOT acquire + HOST_READ barrier
    bool submit_d2h_copy(
        VkBuffer src_gpu,
        VkBuffer dst_d2h_staging,
        VkDeviceSize size,
        uint64_t wait_val,
        uint64_t signal_val,
        bool acquire_from_compute = true
    ) {
        if (device_ == VK_NULL_HANDLE || transfer_cmd_pools_[0] == VK_NULL_HANDLE || size == 0 || is_device_lost()) {
            return false;
        }
        const size_t slot = transfer_slot_idx_++ & 1u;
        if (transfer_slot_timeline_[slot] > 0) {
            if (!wait_timeline(transfer_slot_timeline_[slot])) return false;
            transfer_slot_timeline_[slot] = 0;
        }
        vkResetCommandPool(device_, transfer_cmd_pools_[slot], 0);

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = transfer_cmd_pools_[slot];
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        if (vkAllocateCommandBuffers(device_, &cbai, &cb) != VK_SUCCESS) return false;

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);

        if (acquire_from_compute && compute_family_ != transfer_family_) {
            emit_d2h_qfot_barrier(VK_NULL_HANDLE, cb, src_gpu, 0, size, compute_family_, transfer_family_);
        }

        VkBufferCopy region{0, 0, size};
        vkCmdCopyBuffer(cb, src_gpu, dst_d2h_staging, 1, &region);

        VkBufferMemoryBarrier2 host_bmb{};
        host_bmb.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        host_bmb.srcStageMask        = VK_PIPELINE_STAGE_2_COPY_BIT;
        host_bmb.srcAccessMask       = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        host_bmb.dstStageMask        = VK_PIPELINE_STAGE_2_HOST_BIT;
        host_bmb.dstAccessMask       = VK_ACCESS_2_HOST_READ_BIT;
        host_bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        host_bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        host_bmb.buffer              = dst_d2h_staging;
        host_bmb.offset              = 0;
        host_bmb.size                = size;
        VkDependencyInfo dep_h{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 1, &host_bmb, 0, nullptr};
        vkCmdPipelineBarrier2(cb, &dep_h);

        vkEndCommandBuffer(cb);

        VkCommandBufferSubmitInfo cbsi{};
        cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        cbsi.commandBuffer = cb;
        VkSemaphoreSubmitInfo wsi{};
        wsi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        wsi.semaphore = timeline_sem_;
        wsi.value = wait_val;
        wsi.stageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        VkSemaphoreSubmitInfo ssi{};
        ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        ssi.semaphore = timeline_sem_;
        ssi.value = signal_val;
        ssi.stageMask = VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;

        VkSubmitInfo2 si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        si.waitSemaphoreInfoCount = (wait_val > 0) ? 1u : 0u;
        si.pWaitSemaphoreInfos = &wsi;
        si.commandBufferInfoCount = 1;
        si.pCommandBufferInfos = &cbsi;
        si.signalSemaphoreInfoCount = (signal_val > 0) ? 1u : 0u;
        si.pSignalSemaphoreInfos = &ssi;

        VkFence wait_fence = VK_NULL_HANDLE;
        if (signal_val == 0) {
            vkResetFences(device_, 1, &transfer_fence_);
            wait_fence = transfer_fence_;
        }
        const VkResult sr = vkQueueSubmit2(transfer_queue_, 1, &si, wait_fence);
        if (sr != VK_SUCCESS) {
            if (sr == VK_ERROR_DEVICE_LOST) {
                device_lost_.store(true, std::memory_order_release);
                last_fdir_error_ = "FDIR vkQueueSubmit2 VK_ERROR_DEVICE_LOST";
            } else if (last_fdir_error_.empty()) {
                last_fdir_error_ = "FDIR vkQueueSubmit2 error: " + std::to_string(static_cast<int>(sr));
            }
            return false;
        }
        if (signal_val > 0) {
            transfer_slot_timeline_[slot] = signal_val;
        } else {
            return wait_fence_fdir(transfer_fence_);
        }
        return true;
    }

    // Zero-alloc single-shot compute dispatch (uses VK_KHR_push_descriptor when available,
    // plus optional H2D acquire & D2H QFOT release barriers and 500 ms FDIR fence watchdog)
    bool dispatch_compute_slices(
        const std::string& pipeline_name,
        std::span<const StorageBufferSlice> storage_slices,
        const void* push_data,
        uint32_t push_bytes,
        uint32_t gx, uint32_t gy, uint32_t gz,
        uint64_t wait_val,
        uint64_t signal_val,
        VkBuffer acquire_from_transfer_buf = VK_NULL_HANDLE,
        VkBuffer release_to_transfer_buf = VK_NULL_HANDLE,
        VkDeviceSize release_size = VK_WHOLE_SIZE
    ) {
        if (device_ == VK_NULL_HANDLE || compute_cmd_pools_[0] == VK_NULL_HANDLE) {
            if (last_fdir_error_.empty()) last_fdir_error_ = "FDIR Vulkan device unavailable (CPU AVX2 fallback)";
            return false;
        }
        if (is_device_lost()) {
            return false;
        }
        auto it = vk_pipelines_.find(pipeline_name);
        if (it == vk_pipelines_.end()) {
            last_fdir_error_ = "FDIR Vulkan pipeline not registered: " + pipeline_name;
            return false;
        }
        if (storage_slices.size() != it->second.binding_count) {
            last_fdir_error_ = "FDIR Vulkan binding count mismatch for " + pipeline_name;
            return false;
        }
        if (push_bytes > it->second.push_constant_bytes) {
            last_fdir_error_ = "FDIR Vulkan push-constant size exceeds layout for " + pipeline_name;
            return false;
        }

        const size_t slot = compute_slot_idx_++ & 1u;
        if (compute_slot_timeline_[slot] > 0) {
            if (!wait_timeline(compute_slot_timeline_[slot])) return false;
            compute_slot_timeline_[slot] = 0;
        }
        vkResetCommandPool(device_, compute_cmd_pools_[slot], 0);

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = compute_cmd_pools_[slot];
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        if (vkAllocateCommandBuffers(device_, &cbai, &cb) != VK_SUCCESS) return false;

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);

        if (acquire_from_transfer_buf != VK_NULL_HANDLE && transfer_family_ != compute_family_) {
            emit_h2d_qfot_barrier(VK_NULL_HANDLE, cb, acquire_from_transfer_buf, 0, VK_WHOLE_SIZE,
                                  transfer_family_, compute_family_);
        }

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, it->second.pipeline);
        if (!bind_storage_descriptors(cb, compute_desc_pools_[slot], slot, true, it->second, storage_slices)) {
            vkEndCommandBuffer(cb);
            return false;
        }

        if (push_data && push_bytes > 0) {
            vkCmdPushConstants(cb, it->second.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
        }
        vkCmdDispatch(cb, gx, gy, gz);

        if (release_to_transfer_buf != VK_NULL_HANDLE) {
            emit_d2h_qfot_barrier(cb, VK_NULL_HANDLE, release_to_transfer_buf, 0, release_size,
                                  compute_family_, transfer_family_);
        } else if (signal_val == 0) {
            // Synchronous dispatch: make compute writes visible to subsequent host reads
            VkMemoryBarrier2 mb{};
            mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            mb.dstStageMask  = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            VkDependencyInfo dep{};
            dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers    = &mb;
            vkCmdPipelineBarrier2(cb, &dep);
        }
        vkEndCommandBuffer(cb);

        VkCommandBufferSubmitInfo cbsi{};
        cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        cbsi.commandBuffer = cb;
        VkSemaphoreSubmitInfo wsi{};
        wsi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        wsi.semaphore = timeline_sem_;
        wsi.value = wait_val;
        wsi.stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        VkSemaphoreSubmitInfo ssi{};
        ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        ssi.semaphore = timeline_sem_;
        ssi.value = signal_val;
        ssi.stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

        VkSubmitInfo2 si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        si.waitSemaphoreInfoCount = (wait_val > 0) ? 1u : 0u;
        si.pWaitSemaphoreInfos = &wsi;
        si.commandBufferInfoCount = 1;
        si.pCommandBufferInfos = &cbsi;
        si.signalSemaphoreInfoCount = (signal_val > 0) ? 1u : 0u;
        si.pSignalSemaphoreInfos = &ssi;

        VkFence wait_fence = VK_NULL_HANDLE;
        if (signal_val == 0) {
            vkResetFences(device_, 1, &compute_fence_);
            wait_fence = compute_fence_;
        }
        const VkResult sr = vkQueueSubmit2(compute_queue_, 1, &si, wait_fence);
        if (sr != VK_SUCCESS) {
            if (sr == VK_ERROR_DEVICE_LOST) {
                device_lost_.store(true, std::memory_order_release);
                last_fdir_error_ = "FDIR vkQueueSubmit2 VK_ERROR_DEVICE_LOST";
            } else if (last_fdir_error_.empty()) {
                last_fdir_error_ = "FDIR vkQueueSubmit2 error: " + std::to_string(static_cast<int>(sr));
            }
            return false;
        }
        if (signal_val > 0) {
            compute_slot_timeline_[slot] = signal_val;
        } else {
            return wait_fence_fdir(compute_fence_);
        }
        return true;
    }

    // Zero-alloc stack-array VkBuffer span adapter (zero heap std::vector allocations per dispatch)
    bool dispatch_compute(
        const std::string& pipeline_name,
        std::span<const VkBuffer> storage_buffers,
        const void* push_data,
        uint32_t push_bytes,
        uint32_t gx, uint32_t gy, uint32_t gz,
        uint64_t wait_val,
        uint64_t signal_val,
        VkBuffer acquire_from_transfer_buf = VK_NULL_HANDLE,
        VkBuffer release_to_transfer_buf = VK_NULL_HANDLE,
        VkDeviceSize release_size = VK_WHOLE_SIZE
    ) {
        if (storage_buffers.size() > 16u) {
            last_fdir_error_ = "FDIR Vulkan storage binding count exceeds stack limit (16)";
            return false;
        }
        std::array<StorageBufferSlice, 16> slices{};
        for (size_t i = 0; i < storage_buffers.size(); ++i) {
            slices[i] = StorageBufferSlice{storage_buffers[i], 0, VK_WHOLE_SIZE};
        }
        return dispatch_compute_slices(
            pipeline_name, std::span<const StorageBufferSlice>(slices.data(), storage_buffers.size()),
            push_data, push_bytes, gx, gy, gz, wait_val, signal_val,
            acquire_from_transfer_buf, release_to_transfer_buf, release_size);
    }

    bool dispatch_compute(
        const std::string& pipeline_name,
        std::initializer_list<VkBuffer> storage_buffers,
        const void* push_data,
        uint32_t push_bytes,
        uint32_t gx, uint32_t gy, uint32_t gz,
        uint64_t wait_val,
        uint64_t signal_val,
        VkBuffer acquire_from_transfer_buf = VK_NULL_HANDLE,
        VkBuffer release_to_transfer_buf = VK_NULL_HANDLE,
        VkDeviceSize release_size = VK_WHOLE_SIZE
    ) {
        if (storage_buffers.size() > 16u) {
            last_fdir_error_ = "FDIR Vulkan storage binding count exceeds stack limit (16)";
            return false;
        }
        std::array<StorageBufferSlice, 16> slices{};
        size_t i = 0;
        for (VkBuffer b : storage_buffers) {
            slices[i++] = StorageBufferSlice{b, 0, VK_WHOLE_SIZE};
        }
        return dispatch_compute_slices(
            pipeline_name, std::span<const StorageBufferSlice>(slices.data(), i),
            push_data, push_bytes, gx, gy, gz, wait_val, signal_val,
            acquire_from_transfer_buf, release_to_transfer_buf, release_size);
    }

    // Synchronous single-shot compute dispatch helper (descriptors + command record + submit + 500ms FDIR fence wait)
    bool dispatch_compute_sync(
        const std::string& pipeline_name,
        std::span<const VkBuffer> buffers,
        const void* push_data,
        uint32_t push_bytes,
        uint32_t gx, uint32_t gy, uint32_t gz
    ) {
        return dispatch_compute(pipeline_name, buffers, push_data, push_bytes, gx, gy, gz, 0u, 0u);
    }

    // ========================================================================
    // Typed Dispatch Methods for ALL 17/17 Registered v12.0 RDNA 2 Pipelines
    // ========================================================================
    bool dispatch_qaw_unified(
        VkBuffer x_in, VkBuffer w_u32, VkBuffer meta_u32, VkBuffer c_latent, VkBuffer y_out,
        const QawUnifiedPushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const bool is_stage1 = (pc.flags & 1u) != 0u;
        const bool is_gsr    = (pc.flags & 4u) != 0u;
        const uint32_t gx = is_stage1
            ? (is_gsr ? std::max(1u, (pc.rows + 255u) / 256u) : std::max(1u, (pc.rows + 127u) / 128u))
            : std::max(1u, (pc.rank + 3u) / 4u);
        return dispatch_compute("qaw_unified_gemv_v12",
            {x_in, w_u32, meta_u32, c_latent, y_out}, &pc, sizeof(pc), gx, 1u, 1u, wait_val, signal_val);
    }

    // Single-Command-Buffer Two-Stage QAW Dispatch (1 vkQueueSubmit2 + timeline semaphore, zero double fence stall!)
    bool dispatch_qaw_unified_two_stage(
        VkBuffer x_in, VkBuffer w_u32, VkBuffer meta_u32, VkBuffer c_latent, VkBuffer y_out,
        const QawUnifiedPushConsts& pc_stage0,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        QawUnifiedPushConsts pc0 = pc_stage0;
        pc0.flags &= ~1u;
        QawUnifiedPushConsts pc1 = pc0;
        pc1.flags |= 1u;
        const bool is_gsr = (pc1.flags & 4u) != 0u;
        const uint32_t gx0 = std::max(1u, (pc0.rank + 3u) / 4u);
        const uint32_t gx1 = is_gsr ? std::max(1u, (pc1.rows + 255u) / 256u)
                                    : std::max(1u, (pc1.rows + 127u) / 128u);
        const std::array<StorageBufferSlice, 5> slices = {{
            {x_in, 0, VK_WHOLE_SIZE}, {w_u32, 0, VK_WHOLE_SIZE}, {meta_u32, 0, VK_WHOLE_SIZE},
            {c_latent, 0, VK_WHOLE_SIZE}, {y_out, 0, VK_WHOLE_SIZE}
        }};
        const uint32_t slot = static_cast<uint32_t>(batch_submit_seq_++ & 1u);
        const uint64_t eff_sig = (signal_val > 0u) ? signal_val : next_timeline_value();
        if (!begin_compute_batch(slot)) return false;
        if (!record_compute_dispatch_slices(slot, "qaw_unified_gemv_v12", slices, &pc0, sizeof(pc0), gx0, 1u, 1u)) return false;
        record_compute_barrier(slot);
        if (!record_compute_dispatch_slices(slot, "qaw_unified_gemv_v12", slices, &pc1, sizeof(pc1), gx1, 1u, 1u)) return false;
        if (!submit_compute_batch(slot, wait_val, eff_sig)) return false;
        return (signal_val > 0u) ? true : wait_timeline(eff_sig);
    }

    bool dispatch_mpo2_contract(
        VkBuffer x_in, VkBuffer g2_u32, VkBuffer g1_u32, VkBuffer meta_f32, VkBuffer t_mid, VkBuffer y_out,
        const Mpo2ContractPushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t tasks = (pc.stage == 0u) ? (pc.chi * pc.m2 * pc.n1) : (pc.m1 * pc.m2);
        const uint32_t gx = std::max(1u, (tasks + 3u) / 4u);
        return dispatch_compute("mpo2_contract_gemv_v12",
            {x_in, g2_u32, g1_u32, meta_f32, t_mid, y_out}, &pc, sizeof(pc), gx, 1u, 1u, wait_val, signal_val);
    }

    bool dispatch_rms_rht_fused(
        VkBuffer x_in, VkBuffer weight, VkBuffer y_rot,
        const RmsRhtFusedPushConsts& pc,
        uint32_t batch_rows = 1u,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        return dispatch_compute("rms_rht_fused_v12",
            {x_in, weight, y_rot}, &pc, sizeof(pc), std::max(1u, batch_rows), 1u, 1u, wait_val, signal_val);
    }

    bool dispatch_iq4_nl(
        VkBuffer packed_w, VkBuffer scales, VkBuffer x_in, VkBuffer y_out,
        const Iq4NlPushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t gx = std::max(1u, (pc.rows + 3u) / 4u);
        const uint32_t gy = std::max(1u, pc.batch_m);
        return dispatch_compute("iq4_nl_gemv_v12",
            {packed_w, scales, x_in, y_out}, &pc, sizeof(pc), gx, gy, 1u, wait_val, signal_val);
    }

    bool dispatch_tiled_sherry(
        VkBuffer packed_5bit, VkBuffer scales_f16, VkBuffer bcos_alpha, VkBuffer bcos_beta,
        VkBuffer x_in, VkBuffer y_out,
        const TiledSherryPushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t gx = std::max(1u, (pc.rows + 3u) / 4u);
        const uint32_t gy = std::max(1u, pc.batch_m);
        return dispatch_compute("tiled_sherry_gemv_v12",
            {packed_5bit, scales_f16, bcos_alpha, bcos_beta, x_in, y_out}, &pc, sizeof(pc), gx, gy, 1u, wait_val, signal_val);
    }

    bool dispatch_leech24(
        VkBuffer packed_words, VkBuffer scales_f16x2, VkBuffer golay_lut, VkBuffer x_in, VkBuffer y_out,
        const Leech24PushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t gx = std::max(1u, (pc.rows + 7u) / 8u);
        const uint32_t gy = std::max(1u, pc.batch_m);
        return dispatch_compute("leech24_gemv_v11",
            {packed_words, scales_f16x2, golay_lut, x_in, y_out}, &pc, sizeof(pc), gx, gy, 1u, wait_val, signal_val);
    }

    bool dispatch_butterfly_v10(
        VkBuffer packed_ternary, VkBuffer row_scales, VkBuffer right_u32, VkBuffer left_u32,
        VkBuffer x_in, VkBuffer y_out,
        const ButterflyV10PushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t gx = std::max(1u, (pc.rows + 127u) / 128u);
        return dispatch_compute("butterfly_orbit_cptc_gemv_v10",
            {packed_ternary, row_scales, right_u32, left_u32, x_in, y_out}, &pc, sizeof(pc), gx, 1u, 1u, wait_val, signal_val);
    }

    bool dispatch_gkp_v11(
        const std::array<VkBuffer, 12>& storage_buffers,
        const GkpV11PushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t gx = std::max(1u, (pc.rows + 15u) / 16u);
        return dispatch_compute("gkp_clifford_moe_v11", std::span<const VkBuffer>(storage_buffers), &pc, sizeof(pc), gx, 1u, 1u, wait_val, signal_val);
    }

    bool dispatch_cptc_trellis(
        VkBuffer packed_stream, VkBuffer group_scales_f16, VkBuffer row_init_packed,
        VkBuffer lut256, VkBuffer x_in, VkBuffer y_out,
        const CptcPushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t gx = std::max(1u, (pc.rows + 127u) / 128u);
        const uint32_t gy = std::max(1u, pc.batch_m);
        return dispatch_compute("cptc_trellis_gemv_v95",
            {packed_stream, group_scales_f16, row_init_packed, lut256, x_in, y_out}, &pc, sizeof(pc), gx, gy, 1u, wait_val, signal_val);
    }

    bool dispatch_plasma_sherry(
        const std::array<VkBuffer, 9>& storage_buffers,
        const PlasmaSherryPushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t gx = std::max(1u, (pc.rows + 3u) / 4u);
        return dispatch_compute("plasma_sherry_gemv_v12", std::span<const VkBuffer>(storage_buffers), &pc, sizeof(pc), gx, 1u, 1u, wait_val, signal_val);
    }

    bool dispatch_csa2_fp4_attn(
        VkBuffer q_buf, VkBuffer k_fp4, VkBuffer k_scales, VkBuffer v_fp4, VkBuffer v_scales, VkBuffer out_v,
        const Csa2FlashPushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t gx = std::max(1u, (pc.num_heads + 3u) / 4u);
        return dispatch_compute("csa2_fp4_attn_v12",
            {q_buf, k_fp4, k_scales, v_fp4, v_scales, out_v}, &pc, sizeof(pc), gx, 1u, 1u, wait_val, signal_val);
    }

    bool dispatch_mega_mhc(
        VkBuffer h_in, VkBuffer s_in, VkBuffer sub_out, VkBuffer s_out, VkBuffer mix_out,
        const MegaMhcPushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t hvec4 = (pc.hidden_vec4 > 0u) ? pc.hidden_vec4 : (pc.hidden_dim >> 2u);
        const uint32_t gx = std::max(1u, (hvec4 + 127u) / 128u);
        return dispatch_compute("mega_mhc_v12",
            {h_in, s_in, sub_out, s_out, mix_out}, &pc, sizeof(pc), gx, 1u, 1u, wait_val, signal_val);
    }

    bool dispatch_usla_v2(
        VkBuffer branches, VkBuffer floquet_angles, VkBuffer kuramoto_omega,
        VkBuffer kuramoto_kappa, VkBuffer out_r_syn_partial,
        const UslaV2PushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t pairs = pc.hidden_dim >> 1u;
        const uint32_t gx = std::max(1u, (pairs + 127u) / 128u);
        return dispatch_compute("usla_v2_floquet_kuramoto_v12",
            {branches, floquet_angles, kuramoto_omega, kuramoto_kappa, out_r_syn_partial},
            &pc, sizeof(pc), gx, 1u, 1u, wait_val, signal_val);
    }

    bool dispatch_qawm_moe_swiglu(
        VkBuffer x_in, VkBuffer basis_w, VkBuffer expert_w1, VkBuffer expert_w3,
        VkBuffer expert_w2, VkBuffer y_out, VkBuffer route_meta,
        const QawmMoeSwigluPushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t gx = std::max(1u, (pc.out_dim + 3u) / 4u);
        return dispatch_compute("qawm_moe_swiglu_fused_v12",
            {x_in, basis_w, expert_w1, expert_w3, expert_w2, y_out, route_meta},
            &pc, sizeof(pc), gx, 1u, 1u, wait_val, signal_val);
    }

    bool dispatch_kv_polar2_attn(
        VkBuffer q_rot, VkBuffer k_q2, VkBuffer k_scales, VkBuffer v_q2, VkBuffer v_scales, VkBuffer out_rot,
        const KvPolar2PushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t gx = std::max(1u, (pc.num_heads + 3u) / 4u);
        return dispatch_compute("kv_polar2_attn_v12",
            {q_rot, k_q2, k_scales, v_q2, v_scales, out_rot}, &pc, sizeof(pc), gx, 1u, 1u, wait_val, signal_val);
    }

    bool dispatch_tied_embed_lmhead(
        VkBuffer e_q2, VkBuffer e_sc, VkBuffer z_vec, VkBuffer logits,
        const TiedEmbedPushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t gx = std::max(1u, (pc.vocab_size + 31u) / 32u);
        return dispatch_compute("tied_embed_lmhead_v12",
            {e_q2, e_sc, z_vec, logits}, &pc, sizeof(pc), gx, 1u, 1u, wait_val, signal_val);
    }

    bool dispatch_littlebit2_joint_itq(
        VkBuffer x_in, VkBuffer v_bits, VkBuffer u_bits,
        VkBuffer h_f16, VkBuffer l_f16, VkBuffer g_f16,
        VkBuffer z_mid, VkBuffer y_out,
        const LittleBit2PushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        if (pc.M == 0u || pc.N == 0u || pc.rank == 0u || pc.stage > 2u) {
            last_fdir_error_ = "FDIR littlebit2_joint_itq invalid push-constant dimensions/stage";
            return false;
        }
        if (x_in == VK_NULL_HANDLE || v_bits == VK_NULL_HANDLE || u_bits == VK_NULL_HANDLE ||
            h_f16 == VK_NULL_HANDLE || l_f16 == VK_NULL_HANDLE || g_f16 == VK_NULL_HANDLE ||
            z_mid == VK_NULL_HANDLE || y_out == VK_NULL_HANDLE) {
            last_fdir_error_ = "FDIR littlebit2_joint_itq null storage buffer binding";
            return false;
        }
        LittleBit2PushConsts eff_pc = pc;
        const uint32_t min_words = (eff_pc.stage == 0u)
            ? ((eff_pc.N + 31u) >> 5u)
            : ((eff_pc.rank + 31u) >> 5u);
        if (eff_pc.words_per_row == 0u) {
            eff_pc.words_per_row = min_words;
        } else if (eff_pc.words_per_row < min_words) {
            last_fdir_error_ = "FDIR littlebit2_joint_itq words_per_row too small for active stage";
            return false;
        }
        const uint32_t rows_for_stage = (eff_pc.stage == 0u) ? eff_pc.rank : eff_pc.M;
        const uint32_t gx = std::max(1u, (rows_for_stage + 3u) / 4u);
        return dispatch_compute("littlebit2_joint_itq_gemv_v12",
            {x_in, v_bits, u_bits, h_f16, l_f16, g_f16, z_mid, y_out},
            &eff_pc, sizeof(eff_pc), gx, 1u, 1u, wait_val, signal_val);
    }


    // ========================================================================
    // Phase 3 Typed Dispatch Methods for 5 New Production RDNA 2 Kernels
    // ========================================================================
    bool dispatch_mxfp4_gemv(
        StorageBufferSlice x_in, StorageBufferSlice w_nibbles,
        StorageBufferSlice w_scales_u32, StorageBufferSlice y_out,
        const Mxfp4GemvPushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t gx = std::max(1u, (pc.rows + 3u) / 4u);
        const std::array<StorageBufferSlice, 4> slices = {{x_in, w_nibbles, w_scales_u32, y_out}};
        return dispatch_compute_slices("mxfp4_gemv", slices, &pc, sizeof(pc), gx, 1u, 1u, wait_val, signal_val);
    }

    bool dispatch_mla_absorbed_decode(
        StorageBufferSlice q_absorbed, StorageBufferSlice q_rope,
        StorageBufferSlice c_kv_cache, StorageBufferSlice k_r_cache,
        StorageBufferSlice attn_sink, StorageBufferSlice o_latent_out,
        const MlaAbsorbedPushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t gx = std::max(1u, (pc.num_heads + 3u) / 4u);
        const std::array<StorageBufferSlice, 6> slices = {{
            q_absorbed, q_rope, c_kv_cache, k_r_cache, attn_sink, o_latent_out
        }};
        return dispatch_compute_slices("mla_absorbed_decode", slices, &pc, sizeof(pc), gx, 1u, 1u, wait_val, signal_val);
    }

    bool dispatch_mhc_sinkhorn(
        StorageBufferSlice x_streams_in, StorageBufferSlice h_params,
        StorageBufferSlice sublayer_y, StorageBufferSlice x_streams_out,
        StorageBufferSlice x_pre_out,
        const MhcSinkhornPushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t gx = std::max(1u, (pc.hidden_dim + 127u) / 128u);
        const std::array<StorageBufferSlice, 5> slices = {{
            x_streams_in, h_params, sublayer_y, x_streams_out, x_pre_out
        }};
        return dispatch_compute_slices("mhc_sinkhorn", slices, &pc, sizeof(pc), gx, 1u, 1u, wait_val, signal_val);
    }

    bool dispatch_engram_conv_gate(
        StorageBufferSlice h_in, StorageBufferSlice engram_v,
        StorageBufferSlice conv_w, StorageBufferSlice gate_logits,
        StorageBufferSlice conv_state, StorageBufferSlice h_out,
        const EngramConvGatePushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t gx = std::max(1u, (pc.hidden_dim + 127u) / 128u);
        const std::array<StorageBufferSlice, 6> slices = {{
            h_in, engram_v, conv_w, gate_logits, conv_state, h_out
        }};
        return dispatch_compute_slices("engram_conv_gate", slices, &pc, sizeof(pc), gx, 1u, 1u, wait_val, signal_val);
    }

    bool dispatch_rmsnorm_fused(
        StorageBufferSlice x_in, StorageBufferSlice residual,
        StorageBufferSlice gamma, StorageBufferSlice y_out,
        const RmsNormFusedPushConsts& pc,
        uint64_t wait_val = 0u, uint64_t signal_val = 0u
    ) {
        const uint32_t gx = std::max(1u, pc.num_rows);
        const std::array<StorageBufferSlice, 4> slices = {{x_in, residual, gamma, y_out}};
        return dispatch_compute_slices("rmsnorm_fused", slices, &pc, sizeof(pc), gx, 1u, 1u, wait_val, signal_val);
    }

    uint64_t next_timeline_value() noexcept {
        return ++timeline_seq_;
    }

    // Layer Command-Buffer Batching API: record full transformer decode pass in 1 vkQueueSubmit2
    bool begin_compute_batch(uint32_t slot) {
        if (device_ == VK_NULL_HANDLE || batch_cmd_pools_[0] == VK_NULL_HANDLE || is_device_lost()) return false;
        const size_t s = slot & 1u;
        if (batch_slot_timeline_[s] > 0) {
            if (!wait_timeline(batch_slot_timeline_[s])) return false;
            batch_slot_timeline_[s] = 0;
        }
        vkResetCommandPool(device_, batch_cmd_pools_[s], 0);
        if (!caps_.has_push_descriptor && batch_desc_pools_[s]) {
            vkResetDescriptorPool(device_, batch_desc_pools_[s], 0);
        }
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = batch_cmd_pools_[s];
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(device_, &cbai, &batch_cbs_[s]) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        return vkBeginCommandBuffer(batch_cbs_[s], &bi) == VK_SUCCESS;
    }

    void record_qfot_acquire(uint32_t slot, VkBuffer buf, VkDeviceSize size = VK_WHOLE_SIZE) {
        const size_t s = slot & 1u;
        if (batch_cbs_[s] == VK_NULL_HANDLE || transfer_family_ == compute_family_) return;
        emit_h2d_qfot_barrier(VK_NULL_HANDLE, batch_cbs_[s], buf, 0, size, transfer_family_, compute_family_);
    }

    void record_qfot_d2h_release(uint32_t slot, VkBuffer buf, VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE) {
        const size_t s = slot & 1u;
        if (batch_cbs_[s] == VK_NULL_HANDLE) return;
        emit_d2h_qfot_barrier(batch_cbs_[s], VK_NULL_HANDLE, buf, offset, size, compute_family_, transfer_family_);
    }

    bool record_compute_dispatch_slices(
        uint32_t slot,
        const std::string& pipeline_name,
        std::span<const StorageBufferSlice> storage_slices,
        const void* push_data,
        uint32_t push_bytes,
        uint32_t gx, uint32_t gy, uint32_t gz
    ) {
        const size_t s = slot & 1u;
        auto it = vk_pipelines_.find(pipeline_name);
        if (it == vk_pipelines_.end() || batch_cbs_[s] == VK_NULL_HANDLE || is_device_lost()) return false;
        if (storage_slices.size() != it->second.binding_count || push_bytes > it->second.push_constant_bytes) return false;

        vkCmdBindPipeline(batch_cbs_[s], VK_PIPELINE_BIND_POINT_COMPUTE, it->second.pipeline);
        if (!bind_storage_descriptors(batch_cbs_[s], batch_desc_pools_[s], s, false, it->second, storage_slices)) {
            return false;
        }
        if (push_data && push_bytes > 0) {
            vkCmdPushConstants(batch_cbs_[s], it->second.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
        }
        vkCmdDispatch(batch_cbs_[s], gx, gy, gz);
        return true;
    }

    bool record_compute_dispatch(
        uint32_t slot,
        const std::string& pipeline_name,
        std::span<const VkBuffer> storage_buffers,
        const void* push_data,
        uint32_t push_bytes,
        uint32_t gx, uint32_t gy, uint32_t gz
    ) {
        if (storage_buffers.size() > 16u) return false;
        std::array<StorageBufferSlice, 16> slices{};
        for (size_t i = 0; i < storage_buffers.size(); ++i) {
            slices[i] = StorageBufferSlice{storage_buffers[i], 0, VK_WHOLE_SIZE};
        }
        return record_compute_dispatch_slices(
            slot, pipeline_name, std::span<const StorageBufferSlice>(slices.data(), storage_buffers.size()),
            push_data, push_bytes, gx, gy, gz);
    }

    void record_h2d_staging_copy(uint32_t slot, VkBuffer dst_gpu, VkDeviceSize dst_offset, VkDeviceSize size, VkDeviceSize src_offset = 0) {
        const size_t s = slot & 1u;
        if (batch_cbs_[s] == VK_NULL_HANDLE || h2d_staging_[s].buffer == VK_NULL_HANDLE || dst_gpu == VK_NULL_HANDLE || size == 0) return;
        VkBufferCopy region{src_offset, dst_offset, size};
        vkCmdCopyBuffer(batch_cbs_[s], h2d_staging_[s].buffer, dst_gpu, 1, &region);
        VkBufferMemoryBarrier2 bmb{};
        bmb.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        bmb.srcStageMask        = VK_PIPELINE_STAGE_2_COPY_BIT;
        bmb.srcAccessMask       = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        bmb.dstStageMask        = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        bmb.dstAccessMask       = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.buffer              = dst_gpu;
        bmb.offset              = dst_offset;
        bmb.size                = size;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 1, &bmb, 0, nullptr};
        vkCmdPipelineBarrier2(batch_cbs_[s], &dep);
    }

    void record_d2h_staging_copy(uint32_t slot, VkBuffer src_gpu, VkDeviceSize src_offset, VkDeviceSize size, VkDeviceSize dst_offset = 0) {
        const size_t s = slot & 1u;
        if (batch_cbs_[s] == VK_NULL_HANDLE || d2h_staging_[s].buffer == VK_NULL_HANDLE || src_gpu == VK_NULL_HANDLE || size == 0) return;
        VkBufferMemoryBarrier2 pre{};
        pre.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        pre.srcStageMask        = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        pre.srcAccessMask       = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        pre.dstStageMask        = VK_PIPELINE_STAGE_2_COPY_BIT;
        pre.dstAccessMask       = VK_ACCESS_2_TRANSFER_READ_BIT;
        pre.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre.buffer              = src_gpu;
        pre.offset              = src_offset;
        pre.size                = size;
        VkDependencyInfo dep_pre{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 1, &pre, 0, nullptr};
        vkCmdPipelineBarrier2(batch_cbs_[s], &dep_pre);

        VkBufferCopy region{src_offset, dst_offset, size};
        vkCmdCopyBuffer(batch_cbs_[s], src_gpu, d2h_staging_[s].buffer, 1, &region);

        VkBufferMemoryBarrier2 post{};
        post.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        post.srcStageMask        = VK_PIPELINE_STAGE_2_COPY_BIT;
        post.srcAccessMask       = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        post.dstStageMask        = VK_PIPELINE_STAGE_2_HOST_BIT;
        post.dstAccessMask       = VK_ACCESS_2_HOST_READ_BIT;
        post.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post.buffer              = d2h_staging_[s].buffer;
        post.offset              = dst_offset;
        post.size                = size;
        VkDependencyInfo dep_post{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 1, &post, 0, nullptr};
        vkCmdPipelineBarrier2(batch_cbs_[s], &dep_post);
    }

    void record_compute_barrier(uint32_t slot) {
        const size_t s = slot & 1u;
        if (batch_cbs_[s] == VK_NULL_HANDLE) return;
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(batch_cbs_[s], &dep);
    }

    bool submit_compute_batch(uint32_t slot, uint64_t wait_val, uint64_t signal_val) {
        const size_t s = slot & 1u;
        if (batch_cbs_[s] == VK_NULL_HANDLE || is_device_lost()) return false;
        if (vkEndCommandBuffer(batch_cbs_[s]) != VK_SUCCESS) return false;

        VkCommandBufferSubmitInfo cbsi{};
        cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        cbsi.commandBuffer = batch_cbs_[s];
        VkSemaphoreSubmitInfo wsi{};
        wsi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        wsi.semaphore = timeline_sem_;
        wsi.value = wait_val;
        wsi.stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        VkSemaphoreSubmitInfo ssi{};
        ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        ssi.semaphore = timeline_sem_;
        ssi.value = signal_val;
        ssi.stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

        VkSubmitInfo2 si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        si.waitSemaphoreInfoCount = (wait_val > 0) ? 1u : 0u;
        si.pWaitSemaphoreInfos = &wsi;
        si.commandBufferInfoCount = 1;
        si.pCommandBufferInfos = &cbsi;
        si.signalSemaphoreInfoCount = (signal_val > 0) ? 1u : 0u;
        si.pSignalSemaphoreInfos = &ssi;

        VkFence wait_fence = VK_NULL_HANDLE;
        if (signal_val == 0) {
            vkResetFences(device_, 1, &compute_fence_);
            wait_fence = compute_fence_;
        }
        const VkResult sr = vkQueueSubmit2(compute_queue_, 1, &si, wait_fence);
        if (sr != VK_SUCCESS) {
            if (sr == VK_ERROR_DEVICE_LOST) {
                device_lost_.store(true, std::memory_order_release);
                last_fdir_error_ = "FDIR vkQueueSubmit2 VK_ERROR_DEVICE_LOST";
            } else if (last_fdir_error_.empty()) {
                last_fdir_error_ = "FDIR vkQueueSubmit2 error: " + std::to_string(static_cast<int>(sr));
            }
            return false;
        }
        if (signal_val > 0) {
            batch_slot_timeline_[s] = signal_val;
        } else {
            return wait_fence_fdir(compute_fence_);
        }
        return true;
    }
#endif

private:
#ifdef SPECTRAL_HAS_VULKAN
    struct CompiledPipeline {
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        uint32_t binding_count = 0;
        uint32_t push_constant_bytes = 0;
        bool uses_push_desc = false;
    };

    // Phase 3 Fix: Exact sub-allocation descriptor binding {buffer, aligned_offset, size} with zero heap allocs
    bool bind_storage_descriptors(
        VkCommandBuffer cb,
        VkDescriptorPool fallback_pool,
        size_t /*slot*/,
        bool reset_fallback_pool,
        const CompiledPipeline& cp,
        std::span<const StorageBufferSlice> storage_slices)
    {
        const size_t n = storage_slices.size();
        if (n == 0) return true;
        if (n > 16u) {
            last_fdir_error_ = "FDIR Vulkan descriptor binding count exceeds 16";
            return false;
        }

        const uint64_t min_align = std::max<uint64_t>(caps_.min_storage_buffer_offset_alignment, 1ULL);
        std::array<VkDescriptorBufferInfo, 16> bis{};
        std::array<VkWriteDescriptorSet, 16> writes{};

        for (size_t i = 0; i < n; ++i) {
            const auto& sl = storage_slices[i];
            if (sl.buffer == VK_NULL_HANDLE) {
                last_fdir_error_ = "FDIR Vulkan null VkBuffer in descriptor binding " + std::to_string(i);
                return false;
            }
            if ((sl.offset % min_align) != 0u) {
                last_fdir_error_ = "FDIR Vulkan sub-allocation offset not aligned to minStorageBufferOffsetAlignment";
                return false;
            }
            bis[i] = VkDescriptorBufferInfo{sl.buffer, sl.offset, sl.size};
            writes[i] = {};
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &bis[i];
        }

        if (cp.uses_push_desc && pfn_cmd_push_desc_ != nullptr) {
            pfn_cmd_push_desc_(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cp.layout, 0,
                                static_cast<uint32_t>(n), writes.data());
            return true;
        }

        if (fallback_pool == VK_NULL_HANDLE) return false;
        if (reset_fallback_pool) vkResetDescriptorPool(device_, fallback_pool, 0);
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = fallback_pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &cp.dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(device_, &dsai, &ds) != VK_SUCCESS) return false;

        for (size_t i = 0; i < n; ++i) {
            writes[i].dstSet = ds;
        }
        vkUpdateDescriptorSets(device_, static_cast<uint32_t>(n), writes.data(), 0, nullptr);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cp.layout, 0, 1, &ds, 0, nullptr);
        return true;
    }

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_dev_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue compute_queue_ = VK_NULL_HANDLE;
    VkQueue transfer_queue_ = VK_NULL_HANDLE;
    PFN_vkCmdPushDescriptorSetKHR pfn_cmd_push_desc_ = nullptr;

    std::array<VkCommandPool, 2> compute_cmd_pools_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::array<VkDescriptorPool, 2> compute_desc_pools_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::array<uint64_t, 2> compute_slot_timeline_{0, 0};
    size_t compute_slot_idx_ = 0;

    std::array<VkCommandPool, 2> transfer_cmd_pools_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::array<uint64_t, 2> transfer_slot_timeline_{0, 0};
    size_t transfer_slot_idx_ = 0;

    std::array<VkCommandPool, 2> batch_cmd_pools_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::array<VkDescriptorPool, 2> batch_desc_pools_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::array<VkCommandBuffer, 2> batch_cbs_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::array<uint64_t, 2> batch_slot_timeline_{0, 0};

    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
    VkSemaphore timeline_sem_ = VK_NULL_HANDLE;
    VkFence compute_fence_ = VK_NULL_HANDLE;
    VkFence transfer_fence_ = VK_NULL_HANDLE;
    uint32_t compute_family_ = 0;
    uint32_t transfer_family_ = 0;
    std::array<GpuBuffer, PcieDmaStagingRing::kSlots> h2d_staging_{};
    std::array<GpuBuffer, PcieDmaStagingRing::kSlots> d2h_staging_{};
    std::array<Rx6600SlabEntry, 16> rx6600_slabs_{};
    std::atomic<uint64_t> timeline_seq_{0};
    uint64_t batch_submit_seq_ = 0;
    std::unordered_map<std::string, CompiledPipeline> vk_pipelines_;

    uint32_t find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags props) const {
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys_dev_, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((type_filter & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & props) == props)) return i;
        }
        return UINT32_MAX;
    }

    void init_vulkan() {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "Spectral-Stream-CPP v12.0";
        app.apiVersion = VK_API_VERSION_1_3;

        VkInstanceCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ci.pApplicationInfo = &app;
        if (vkCreateInstance(&ci, nullptr, &instance_) != VK_SUCCESS) return;

        uint32_t count = 0;
        vkEnumeratePhysicalDevices(instance_, &count, nullptr);
        if (count == 0) return;
        std::vector<VkPhysicalDevice> devs(count);
        vkEnumeratePhysicalDevices(instance_, &count, devs.data());

        phys_dev_ = devs[0];
        int best_rank = -1;
        for (auto d : devs) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(d, &p);
            int rank = 0;
            if (p.apiVersion >= VK_API_VERSION_1_3) {
                if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && p.vendorID == 0x1002) rank = 4; // Prefer AMD RDNA 2
                else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) rank = 3;
                else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) rank = 2;
                else rank = 1;
            }
            if (rank > best_rank) {
                best_rank = rank;
                phys_dev_ = d;
            }
        }

        uint32_t ext_count = 0;
        vkEnumerateDeviceExtensionProperties(phys_dev_, nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> exts(ext_count);
        if (ext_count > 0) vkEnumerateDeviceExtensionProperties(phys_dev_, nullptr, &ext_count, exts.data());
        bool has_push_desc = false;
        for (const auto& ep : exts) {
            if (std::strcmp(ep.extensionName, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) == 0) {
                has_push_desc = true;
                break;
            }
        }

        VkPhysicalDeviceVulkan11Features q11{};
        q11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceVulkan12Features q12{};
        q12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        q12.pNext = &q11;
        VkPhysicalDeviceVulkan13Features q13{};
        q13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        q13.pNext = &q12;
        VkPhysicalDeviceFeatures2 qf2{};
        qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        qf2.pNext = &q13;
        vkGetPhysicalDeviceFeatures2(phys_dev_, &qf2);

        VkPhysicalDeviceSubgroupSizeControlProperties sg_props{};
        sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &sg_props;
        vkGetPhysicalDeviceProperties2(phys_dev_, &p2);

        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys_dev_, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        vkGetPhysicalDeviceQueueFamilyProperties(phys_dev_, &qf_count, qfs.data());
        bool found_async_comp = false, found_sdma = false;
        for (uint32_t i = 0; i < qf_count; ++i) {
            auto fl = qfs[i].queueFlags;
            if ((fl & VK_QUEUE_COMPUTE_BIT) && !(fl & VK_QUEUE_GRAPHICS_BIT) && !found_async_comp) {
                compute_family_ = i; found_async_comp = true;
            } else if ((fl & VK_QUEUE_COMPUTE_BIT) && !found_async_comp) {
                compute_family_ = i;
            }
            if ((fl & VK_QUEUE_TRANSFER_BIT) && !(fl & VK_QUEUE_GRAPHICS_BIT) && !(fl & VK_QUEUE_COMPUTE_BIT) && !found_sdma) {
                transfer_family_ = i; found_sdma = true;
            }
        }
        if (!found_sdma) transfer_family_ = compute_family_;

        float prio = 1.0f;
        std::vector<VkDeviceQueueCreateInfo> qcis;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, compute_family_, 1, &prio};
        qcis.push_back(qci);
        if (transfer_family_ != compute_family_) {
            qci.queueFamilyIndex = transfer_family_;
            qcis.push_back(qci);
        }

        VkPhysicalDeviceVulkan11Features f11{};
        f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        f11.storageBuffer16BitAccess = q11.storageBuffer16BitAccess;

        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        f12.pNext = &f11;
        f12.shaderFloat16 = q12.shaderFloat16;
        f12.shaderInt8 = q12.shaderInt8;
        f12.storageBuffer8BitAccess = q12.storageBuffer8BitAccess;
        f12.scalarBlockLayout = q12.scalarBlockLayout;
        f12.timelineSemaphore = q12.timelineSemaphore;

        VkPhysicalDeviceVulkan13Features f13{};
        f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        f13.pNext = &f12;
        f13.subgroupSizeControl = q13.subgroupSizeControl;
        f13.computeFullSubgroups = q13.computeFullSubgroups;
        f13.synchronization2 = q13.synchronization2;
        f13.shaderIntegerDotProduct = q13.shaderIntegerDotProduct;

        VkPhysicalDeviceFeatures enabled_core{};
        enabled_core.shaderInt64 = qf2.features.shaderInt64;

        std::vector<const char*> enabled_exts;
        if (has_push_desc) enabled_exts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &f13;
        dci.queueCreateInfoCount = static_cast<uint32_t>(qcis.size());
        dci.pQueueCreateInfos = qcis.data();
        dci.enabledExtensionCount = static_cast<uint32_t>(enabled_exts.size());
        dci.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data();
        dci.pEnabledFeatures = &enabled_core;
        if (vkCreateDevice(phys_dev_, &dci, nullptr, &device_) != VK_SUCCESS) return;

        if (has_push_desc) {
            pfn_cmd_push_desc_ = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(
                vkGetDeviceProcAddr(device_, "vkCmdPushDescriptorSetKHR"));
        }

        vkGetDeviceQueue(device_, compute_family_, 0, &compute_queue_);
        vkGetDeviceQueue(device_, transfer_family_, 0, &transfer_queue_);

        for (size_t s = 0; s < 2; ++s) {
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                         VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, compute_family_};
            if (vkCreateCommandPool(device_, &cpci, nullptr, &compute_cmd_pools_[s]) != VK_SUCCESS) return;
            if (vkCreateCommandPool(device_, &cpci, nullptr, &batch_cmd_pools_[s]) != VK_SUCCESS) return;
            cpci.queueFamilyIndex = transfer_family_;
            if (vkCreateCommandPool(device_, &cpci, nullptr, &transfer_cmd_pools_[s]) != VK_SUCCESS) return;

            VkDescriptorPoolSize dps_single{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32};
            VkDescriptorPoolCreateInfo dpci_single{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr,
                                                   0, 2, 1, &dps_single};
            if (vkCreateDescriptorPool(device_, &dpci_single, nullptr, &compute_desc_pools_[s]) != VK_SUCCESS) return;

            VkDescriptorPoolSize dps_batch{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 24576};
            VkDescriptorPoolCreateInfo dpci_batch{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr,
                                                  0, 2048, 1, &dps_batch};
            if (vkCreateDescriptorPool(device_, &dpci_batch, nullptr, &batch_desc_pools_[s]) != VK_SUCCESS) return;
        }

        VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0, 0, nullptr};
        vkCreatePipelineCache(device_, &pcci, nullptr, &pipeline_cache_);

        VkSemaphoreTypeCreateInfo stci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr,
                                       VK_SEMAPHORE_TYPE_TIMELINE, 0};
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &stci, 0};
        if (vkCreateSemaphore(device_, &sci, nullptr, &timeline_sem_) != VK_SUCCESS) return;

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        if (vkCreateFence(device_, &fci, nullptr, &compute_fence_) != VK_SUCCESS) return;
        if (vkCreateFence(device_, &fci, nullptr, &transfer_fence_) != VK_SUCCESS) return;

        // Allocate zero-copy persistently-mapped PCIe DMA staging buffers
        for (size_t s = 0; s < PcieDmaStagingRing::kSlots; ++s) {
            create_buffer(dma_ring_.slot_bytes(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          h2d_staging_[s]);
            if (!create_buffer(dma_ring_.slot_bytes(), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                               d2h_staging_[s])) {
                create_buffer(dma_ring_.slot_bytes(), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                              d2h_staging_[s]);
            }
        }
        dma_ring_.bind_mapped_slots(
            h2d_staging_[0].mapped, h2d_staging_[1].mapped,
            d2h_staging_[0].mapped, d2h_staging_[1].mapped);

        caps_.has_vulkan = true;
        caps_.is_physical_gpu = (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                                 p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
        caps_.device_name = p2.properties.deviceName;
        caps_.vram_budget_bytes = kRx6600SafeVramBytes;
        caps_.max_shared_mem_bytes = p2.properties.limits.maxComputeSharedMemorySize;
        caps_.min_storage_buffer_offset_alignment = std::max<uint64_t>(p2.properties.limits.minStorageBufferOffsetAlignment, 1ULL);
        caps_.has_fp16 = (f12.shaderFloat16 == VK_TRUE);
        caps_.has_16bit_storage = (f11.storageBuffer16BitAccess == VK_TRUE);
        caps_.has_int8_dot = (f13.shaderIntegerDotProduct == VK_TRUE);
        caps_.has_int64 = (enabled_core.shaderInt64 == VK_TRUE);
        caps_.has_scalar_block_layout = (f12.scalarBlockLayout == VK_TRUE);
        caps_.has_subgroup_size_ctrl = (f13.subgroupSizeControl == VK_TRUE &&
                                        (sg_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                                        sg_props.minSubgroupSize <= 32 && sg_props.maxSubgroupSize >= 32);
        caps_.has_full_subgroups = (f13.computeFullSubgroups == VK_TRUE);
        caps_.has_timeline_semaphore = (f12.timelineSemaphore == VK_TRUE);
        caps_.has_async_transfer_queue = found_sdma;
        caps_.has_push_descriptor = (pfn_cmd_push_desc_ != nullptr);
        caps_.has_synchronization2 = (f13.synchronization2 == VK_TRUE);
    }

    bool create_vk_pipeline(
        const std::string& name,
        const std::vector<uint32_t>& code,
        uint32_t num_storage_bindings,
        uint32_t push_constant_bytes
    ) {
        if (device_ == VK_NULL_HANDLE || is_device_lost()) return false;
        if (auto it = vk_pipelines_.find(name); it != vk_pipelines_.end()) {
            if (it->second.pipeline) vkDestroyPipeline(device_, it->second.pipeline, nullptr);
            if (it->second.layout) vkDestroyPipelineLayout(device_, it->second.layout, nullptr);
            if (it->second.dsl) vkDestroyDescriptorSetLayout(device_, it->second.dsl, nullptr);
            vk_pipelines_.erase(it);
        }

        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                      code.size() * sizeof(uint32_t), code.data()};
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device_, &smci, nullptr, &mod) != VK_SUCCESS) return false;

        std::vector<VkDescriptorSetLayoutBinding> bindings(num_storage_bindings);
        for (uint32_t i = 0; i < num_storage_bindings; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        const bool use_push = caps_.has_push_descriptor && (pfn_cmd_push_desc_ != nullptr);
        VkDescriptorSetLayoutCreateInfo dslci{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
            use_push ? static_cast<VkDescriptorSetLayoutCreateFlags>(VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) : 0u,
            num_storage_bindings, bindings.data()
        };
        CompiledPipeline cp{};
        cp.binding_count = num_storage_bindings;
        cp.push_constant_bytes = push_constant_bytes;
        cp.uses_push_desc = use_push;
        if (vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &cp.dsl) != VK_SUCCESS) {
            vkDestroyShaderModule(device_, mod, nullptr);
            return false;
        }

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_constant_bytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &cp.dsl,
                                        push_constant_bytes > 0 ? 1u : 0u, push_constant_bytes > 0 ? &pcr : nullptr};
        if (vkCreatePipelineLayout(device_, &plci, nullptr, &cp.layout) != VK_SUCCESS) {
            vkDestroyDescriptorSetLayout(device_, cp.dsl, nullptr);
            vkDestroyShaderModule(device_, mod, nullptr);
            return false;
        }

        // Phase 3 Fail-Closed Wave32 Enforcement: abort pipeline creation if VK_EXT_subgroup_size_control
        // (requiredSubgroupSize = 32) is unavailable, preventing silent Wave64 cross-row corruption.
        if (!caps_.has_subgroup_size_ctrl) {
            last_fdir_error_ = "FDIR fail-closed: VK_EXT_subgroup_size_control (requiredSubgroupSize = 32 / Wave32) "
                               "unavailable on device '" + caps_.device_name + "'; aborting pipeline '" + name + "'";
            vkDestroyPipelineLayout(device_, cp.layout, nullptr);
            vkDestroyDescriptorSetLayout(device_, cp.dsl, nullptr);
            vkDestroyShaderModule(device_, mod, nullptr);
            return false;
        }

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sgci{};
        sgci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        sgci.requiredSubgroupSize = 32;

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.pNext = &sgci;
        cpci.stage.flags = caps_.has_full_subgroups
            ? static_cast<VkPipelineShaderStageCreateFlags>(VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT)
            : 0u;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = cp.layout;

        VkResult r = vkCreateComputePipelines(device_, pipeline_cache_, 1, &cpci, nullptr, &cp.pipeline);
        vkDestroyShaderModule(device_, mod, nullptr);
        if (r != VK_SUCCESS) {
            vkDestroyPipelineLayout(device_, cp.layout, nullptr);
            vkDestroyDescriptorSetLayout(device_, cp.dsl, nullptr);
            return false;
        }
        vk_pipelines_[name] = cp;
        registered_shaders_[name] = code.size() * 4;
        return true;
    }

    void cleanup_vulkan() {
        if (device_ != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device_);
            destroy_16_slab_pool();
            slab_alloc_.destroy_all(device_);
            for (size_t s = 0; s < PcieDmaStagingRing::kSlots; ++s) {
                destroy_buffer(h2d_staging_[s]);
                destroy_buffer(d2h_staging_[s]);
            }
            for (auto& kv : vk_pipelines_) {
                if (kv.second.pipeline) vkDestroyPipeline(device_, kv.second.pipeline, nullptr);
                if (kv.second.layout) vkDestroyPipelineLayout(device_, kv.second.layout, nullptr);
                if (kv.second.dsl) vkDestroyDescriptorSetLayout(device_, kv.second.dsl, nullptr);
            }
            if (compute_fence_) vkDestroyFence(device_, compute_fence_, nullptr);
            if (transfer_fence_) vkDestroyFence(device_, transfer_fence_, nullptr);
            if (timeline_sem_) vkDestroySemaphore(device_, timeline_sem_, nullptr);
            if (pipeline_cache_) vkDestroyPipelineCache(device_, pipeline_cache_, nullptr);
            for (size_t s = 0; s < 2; ++s) {
                if (batch_desc_pools_[s]) vkDestroyDescriptorPool(device_, batch_desc_pools_[s], nullptr);
                if (batch_cmd_pools_[s]) vkDestroyCommandPool(device_, batch_cmd_pools_[s], nullptr);
                if (compute_desc_pools_[s]) vkDestroyDescriptorPool(device_, compute_desc_pools_[s], nullptr);
                if (compute_cmd_pools_[s]) vkDestroyCommandPool(device_, compute_cmd_pools_[s], nullptr);
                if (transfer_cmd_pools_[s]) vkDestroyCommandPool(device_, transfer_cmd_pools_[s], nullptr);
            }
            vkDestroyDevice(device_, nullptr);
        }
        if (instance_ != VK_NULL_HANDLE) vkDestroyInstance(instance_, nullptr);
    }
#endif

    DeviceCaps caps_{};
    PcieDmaStagingRing dma_ring_;
    VramSlabAllocator slab_alloc_{};
    std::atomic<uint64_t> vram_allocated_bytes_{0};
    mutable std::atomic<bool> device_lost_{false};
    mutable std::string last_fdir_error_;
    std::unordered_map<std::string, size_t> registered_shaders_;
};

} // namespace spectral::runtime
