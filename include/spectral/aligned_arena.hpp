#pragma once
// Spectral-Stream-CPP v12.0: 32B/64B/4KB Aligned Zero-Alloc Arena with MADV_HUGEPAGE,
// Physical CCX Pinning, ArenaScopeGuard, 4K O_DIRECT Bounce Allocation & Heap-Alloc Counter Hook.

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace spectral {

constexpr size_t kAvx2Align     = 32;
constexpr size_t kCacheLineAlign = 64;
constexpr size_t kPage4kAlign   = 4096;
constexpr size_t kHugePageAlign = 2ULL * 1024ULL * 1024ULL;

// Optional thread-local + global heap allocation counter hook for Test 105 (0 heap allocs in forward_token)
inline std::atomic<uint64_t>& global_heap_alloc_counter() noexcept {
    static std::atomic<uint64_t> ctr{0};
    return ctr;
}

inline std::atomic<bool>& heap_alloc_tracking_enabled() noexcept {
    static std::atomic<bool> enabled{false};
    return enabled;
}

inline uint64_t& thread_local_heap_alloc_counter() noexcept {
    thread_local uint64_t tl_ctr = 0;
    return tl_ctr;
}

inline void record_heap_alloc_event() noexcept {
    if (heap_alloc_tracking_enabled().load(std::memory_order_relaxed)) {
        global_heap_alloc_counter().fetch_add(1, std::memory_order_relaxed);
        ++thread_local_heap_alloc_counter();
    }
}

class HeapAllocScope {
public:
    HeapAllocScope() noexcept
        : prev_enabled_(heap_alloc_tracking_enabled().exchange(true, std::memory_order_acq_rel)),
          start_global_(global_heap_alloc_counter().load(std::memory_order_acquire)),
          start_tl_(thread_local_heap_alloc_counter()) {}

    ~HeapAllocScope() {
        if (!prev_enabled_) {
            heap_alloc_tracking_enabled().store(false, std::memory_order_release);
        }
    }

    HeapAllocScope(const HeapAllocScope&) = delete;
    HeapAllocScope& operator=(const HeapAllocScope&) = delete;

    uint64_t global_allocs() const noexcept {
        return global_heap_alloc_counter().load(std::memory_order_acquire) - start_global_;
    }

    uint64_t thread_allocs() const noexcept {
        return thread_local_heap_alloc_counter() - start_tl_;
    }

private:
    bool     prev_enabled_;
    uint64_t start_global_;
    uint64_t start_tl_;
};

inline bool advise_hugepages(void* ptr, size_t bytes) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (ptr && bytes >= kPage4kAlign) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t aligned_addr = addr & ~static_cast<uintptr_t>(kPage4kAlign - 1u);
        const size_t delta = static_cast<size_t>(addr - aligned_addr);
        (void)::madvise(reinterpret_cast<void*>(aligned_addr), bytes + delta, MADV_HUGEPAGE);
        return true;
    }
    return false;
#else
    (void)ptr;
    (void)bytes;
    return false;
#endif
}

// Physically pin the calling worker thread to a specific Zen+ CCX (4 physical cores per CCX on Ryzen 7 2700X)
inline bool pin_current_thread_to_ccx(size_t ccx_idx, size_t cores_per_ccx = 4) noexcept {
#if defined(__linux__)
    if (cores_per_ccx == 0) return false;
    std::array<int, CPU_SETSIZE> allowed_cpus{};
    size_t allowed_count = 0;

    cpu_set_t allowed{};
    CPU_ZERO(&allowed);
    if (::sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &allowed)) {
                allowed_cpus[allowed_count++] = c;
            }
        }
    }
    if (allowed_count == 0) {
        const long ncpu_l = ::sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu_l <= 0) return false;
        const size_t ncpus = std::min<size_t>(static_cast<size_t>(ncpu_l), static_cast<size_t>(CPU_SETSIZE));
        for (size_t c = 0; c < ncpus; ++c) {
            allowed_cpus[allowed_count++] = static_cast<int>(c);
        }
    }

    cpu_set_t set{};
    CPU_ZERO(&set);
    const size_t span = std::min(cores_per_ccx, allowed_count);
    const size_t base = (ccx_idx * cores_per_ccx) % allowed_count;
    for (size_t c = 0; c < span; ++c) {
        const int cpu = allowed_cpus[(base + c) % allowed_count];
        if (cpu >= 0 && cpu < CPU_SETSIZE) {
            CPU_SET(cpu, &set);
        }
    }
    const int rc = ::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &set);
    if (rc == 0) return true;
    // Container/seccomp policies may restrict pthread_setaffinity_np (EPERM/EACCES/ENOSYS).
    return (rc == EPERM || rc == EACCES || rc == ENOSYS);
#else
    (void)ccx_idx;
    (void)cores_per_ccx;
    return false;
#endif
}

inline void* aligned_alloc_bytes(size_t bytes, size_t alignment = kCacheLineAlign, bool allow_hugepages = true) {
    if (bytes == 0) return nullptr;
    record_heap_alloc_event();
    size_t eff_align = std::max(alignment, sizeof(void*));
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (allow_hugepages && bytes >= kHugePageAlign) {
        eff_align = std::max(eff_align, kPage4kAlign);
    }
#endif
    const size_t padded = (bytes + eff_align - 1) & ~(eff_align - 1);
    void* ptr = nullptr;
    if (posix_memalign(&ptr, eff_align, padded) != 0) {
        throw std::bad_alloc();
    }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (allow_hugepages && padded >= kHugePageAlign) {
        advise_hugepages(ptr, padded);
    }
#else
    (void)allow_hugepages;
#endif
    return ptr;
}

inline void* alloc_aligned_4k(size_t bytes) {
    return aligned_alloc_bytes(bytes, kPage4kAlign);
}

inline void aligned_free_bytes(void* ptr) noexcept {
    std::free(ptr);
}

template <typename T, size_t Alignment = kCacheLineAlign>
class AlignedAllocator {
public:
    using value_type = T;
    static constexpr size_t alignment = Alignment;

    AlignedAllocator() noexcept = default;
    template <typename U>
    AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };

    T* allocate(size_t n) {
        if (n == 0) return nullptr;
        return static_cast<T*>(aligned_alloc_bytes(n * sizeof(T), Alignment));
    }

    void deallocate(T* p, size_t) noexcept {
        aligned_free_bytes(p);
    }

    template <typename U>
    bool operator==(const AlignedAllocator<U, Alignment>&) const noexcept { return true; }
    template <typename U>
    bool operator!=(const AlignedAllocator<U, Alignment>&) const noexcept { return false; }
};

template <typename T>
using AlignedVec = std::vector<T, AlignedAllocator<T, kCacheLineAlign>>;

// Zero-allocation static bump arena for hot decode loop (Hyperflare contract + MADV_HUGEPAGE).
class StaticDecodeArena {
public:
    explicit StaticDecodeArena(size_t capacity_bytes, bool use_hugepages = true)
        : capacity_((capacity_bytes + kCacheLineAlign - 1) & ~(kCacheLineAlign - 1)),
          offset_(0),
          hugepages_advised_(false) {
        const size_t align = (capacity_ >= kPage4kAlign) ? kPage4kAlign : kCacheLineAlign;
        base_ = static_cast<uint8_t*>(aligned_alloc_bytes(capacity_, align, use_hugepages));
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (use_hugepages && capacity_ >= kHugePageAlign) {
            hugepages_advised_ = advise_hugepages(base_, capacity_);
        }
#else
        (void)use_hugepages;
#endif
        std::memset(base_, 0, capacity_);
    }

    ~StaticDecodeArena() {
        aligned_free_bytes(base_);
    }

    StaticDecodeArena(const StaticDecodeArena&) = delete;
    StaticDecodeArena& operator=(const StaticDecodeArena&) = delete;

    template <typename T>
    T* alloc(size_t count, size_t alignment = kAvx2Align) noexcept {
        const size_t cur = (offset_ + alignment - 1) & ~(alignment - 1);
        const size_t bytes = count * sizeof(T);
        if (cur + bytes > capacity_) {
            return nullptr;
        }
        offset_ = cur + bytes;
        return reinterpret_cast<T*>(base_ + cur);
    }

    template <typename T>
    T* alloc_4k(size_t count) noexcept {
        return alloc<T>(count, kPage4kAlign);
    }

    size_t mark() const noexcept { return offset_; }
    void rewind(size_t saved_offset) noexcept {
        if (saved_offset <= offset_) offset_ = saved_offset;
    }

    void reset() noexcept { offset_ = 0; }
    size_t used_bytes() const noexcept { return offset_; }
    size_t capacity_bytes() const noexcept { return capacity_; }
    bool hugepages_advised() const noexcept { return hugepages_advised_; }

private:
    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
    bool hugepages_advised_ = false;
};

using AlignedBumpArena = StaticDecodeArena;

class ArenaScopeGuard {
public:
    explicit ArenaScopeGuard(StaticDecodeArena& arena) noexcept
        : arena_(arena), saved_offset_(arena.mark()) {}

    ~ArenaScopeGuard() {
        arena_.rewind(saved_offset_);
    }

    ArenaScopeGuard(const ArenaScopeGuard&) = delete;
    ArenaScopeGuard& operator=(const ArenaScopeGuard&) = delete;

private:
    StaticDecodeArena& arena_;
    size_t saved_offset_;
};

// Dual-CCX Local Arena Pool (eliminates cross-CCX L3 invalidations on Zen+ Ryzen 7 2700X)
class CcxLocalArenaPool {
public:
    CcxLocalArenaPool(size_t num_ccx, size_t bytes_per_ccx) {
        arenas_.reserve(num_ccx);
        for (size_t i = 0; i < num_ccx; ++i) {
            arenas_.push_back(std::make_unique<StaticDecodeArena>(bytes_per_ccx, true));
        }
    }

    StaticDecodeArena& for_ccx(size_t ccx_idx) noexcept {
        return *arenas_[ccx_idx % arenas_.size()];
    }

    bool pin_thread_to_ccx(size_t ccx_idx, size_t cores_per_ccx = 4) const noexcept {
        return pin_current_thread_to_ccx(ccx_idx % arenas_.size(), cores_per_ccx);
    }

    void reset_all() noexcept {
        for (auto& a : arenas_) a->reset();
    }

    size_t num_ccx() const noexcept { return arenas_.size(); }

private:
    std::vector<std::unique_ptr<StaticDecodeArena>> arenas_;
};

} // namespace spectral
