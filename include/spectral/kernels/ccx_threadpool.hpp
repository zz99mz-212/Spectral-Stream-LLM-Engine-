#pragma once
// Spectral-Stream-CPP v18.0 — True Zen+ 4+4 CCX-Aware Zero-Alloc Thread Pool
// Features:
//   - Parses Linux sysfs `/sys/devices/system/cpu/cpuN/cache/index3/id` & `thread_siblings_list`
//     to separate physical cores per L3 CCX (Ryzen 7 2700X: CCX0={0..3}, CCX1={4..7}) before SMT siblings.
//   - Keeps physical-core-only pinning as default on bare-metal AMD Zen+ (Ryzen 7 2700X).
//   - Auto-enables all logical vCPUs (skips SMT dedup) when `SPECTRAL_ALLOW_SMT=1` or when
//     `/proc/cpuinfo` contains the `hypervisor` flag (VM/Colab Xeon container detection).
//   - Honors `SPECTRAL_THREADS` environment override and supports runtime `configure()` / `set_thread_count()`.
//   - Atomic `num_threads_` and `num_ccx0_workers_` for race-free concurrent queries & dispatch.
//   - Thread-verified affinity restoration (records `saved_main_thread_` via `pthread_self()` so
//     destructor/configure on a different thread never corrupts another thread's affinity mask).
//   - Strict Zen+ CCX L3 domain work partitioning (cores 0..3 vs 4..7) with `alignas(64)` per-CCX
//     work queues to eliminate Infinity Fabric false sharing.
//   - `alignas(64)` sense-reversing spin-then-futex barriers (`std::atomic<int>` + C++20
//     `wait()`/`notify_all()` lowering to `FUTEX_WAIT_PRIVATE`/`FUTEX_WAKE_PRIVATE`).

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

namespace spectral::kernels {

struct ZenCcxTopology {
    std::vector<int> allowed_cpus;
    std::vector<int> ccx0_phys_cpus; // Physical cores on L3 CCX 0 (plus SMT siblings when allow_smt=true)
    std::vector<int> ccx1_phys_cpus; // Physical cores on L3 CCX 1+ (plus SMT siblings when allow_smt=true)
    std::vector<int> smt_siblings;   // Secondary SMT threads (when allow_smt=false)
    std::vector<int> ordered_cpus;   // CCX0 -> CCX1+ -> SMT siblings (no duplicates)
    bool sysfs_detected = false;
    bool hypervisor_detected = false;
    bool allow_smt = false;

    static int parse_min_sibling(const std::string& s, int fallback) noexcept {
        int min_id = -1;
        int cur = 0;
        bool in_num = false;
        for (size_t i = 0; i <= s.size(); ++i) {
            if (i < s.size() && s[i] >= '0' && s[i] <= '9') {
                if (cur < 1000000) cur = cur * 10 + (s[i] - '0');
                in_num = true;
            } else if (in_num) {
                if (min_id < 0 || cur < min_id) min_id = cur;
                cur = 0;
                in_num = false;
            }
        }
        return (min_id >= 0) ? min_id : fallback;
    }

    static bool detect_hypervisor_flag() {
#ifdef __linux__
        std::ifstream f("/proc/cpuinfo");
        if (!f) return false;
        std::string line;
        while (std::getline(f, line)) {
            const size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            if (line.compare(0, 5, "flags") != 0) continue;
            std::istringstream iss(line.substr(colon + 1));
            std::string tok;
            while (iss >> tok) {
                if (tok == "hypervisor") return true;
            }
            break;
        }
#endif
        return false;
    }

    static bool env_allow_smt_override(bool& value_out) noexcept {
        const char* env = std::getenv("SPECTRAL_ALLOW_SMT");
        if (!env || env[0] == '\0') return false;
        if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 ||
            std::strcmp(env, "TRUE") == 0 || std::strcmp(env, "yes") == 0 ||
            std::strcmp(env, "YES") == 0 || std::strcmp(env, "on") == 0 ||
            std::strcmp(env, "ON") == 0) {
            value_out = true;
            return true;
        }
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
            std::strcmp(env, "FALSE") == 0 || std::strcmp(env, "no") == 0 ||
            std::strcmp(env, "NO") == 0 || std::strcmp(env, "off") == 0 ||
            std::strcmp(env, "OFF") == 0) {
            value_out = false;
            return true;
        }
        return false;
    }

    static bool allow_smt_detected() {
        bool env_val = false;
        if (env_allow_smt_override(env_val)) return env_val;
        return detect_hypervisor_flag();
    }

    static size_t requested_threads_from_env() noexcept {
        const char* env = std::getenv("SPECTRAL_THREADS");
        if (!env || env[0] == '\0') return 0;
        char* end = nullptr;
        const unsigned long long v = std::strtoull(env, &end, 10);
        if (end == env || (end && *end != '\0') || v == 0ULL) return 0;
        return static_cast<size_t>(v);
    }

    static ZenCcxTopology detect_from_sysfs(int allow_smt_override = -1) {
        ZenCcxTopology topo;
        topo.hypervisor_detected = detect_hypervisor_flag();
        topo.allow_smt = (allow_smt_override >= 0) ? (allow_smt_override != 0) : allow_smt_detected();
#ifdef __linux__
        cpu_set_t mask;
        CPU_ZERO(&mask);
        if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
            for (int c = 0; c < CPU_SETSIZE; ++c) {
                if (CPU_ISSET(c, &mask)) topo.allowed_cpus.push_back(c);
            }
        }
#endif
        if (topo.allowed_cpus.empty()) {
            const unsigned hc = std::max(1u, std::thread::hardware_concurrency());
            for (unsigned c = 0; c < hc; ++c) topo.allowed_cpus.push_back(static_cast<int>(c));
        }

#ifdef __linux__
        std::map<int, std::vector<int>> l3_to_primary;
        std::map<int, std::vector<int>> l3_to_smt;
        std::set<int> l3_ids;
        bool saw_index3 = false;
        bool saw_siblings = false;

        for (int c : topo.allowed_cpus) {
            int min_sib = c;
            {
                std::ifstream fs("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
                std::string line;
                if (fs && std::getline(fs, line) && !line.empty()) {
                    min_sib = parse_min_sibling(line, c);
                    saw_siblings = true;
                }
            }
            const bool is_secondary_smt = (c != min_sib);
            if (is_secondary_smt && !topo.allow_smt) {
                topo.smt_siblings.push_back(c);
                continue;
            }
            int l3_id = 0;
            {
                std::ifstream fl("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache/index3/id");
                if (fl && (fl >> l3_id)) {
                    saw_index3 = true;
                } else {
                    std::ifstream fp("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/physical_package_id");
                    if (fp) fp >> l3_id;
                }
            }
            l3_ids.insert(l3_id);
            if (is_secondary_smt) {
                l3_to_smt[l3_id].push_back(c);
            } else {
                l3_to_primary[l3_id].push_back(c);
            }
        }

        topo.sysfs_detected = (saw_index3 || saw_siblings);
        if (!l3_ids.empty()) {
            auto it = l3_ids.begin();
            const int first_l3 = *it;
            for (int c : l3_to_primary[first_l3]) topo.ccx0_phys_cpus.push_back(c);
            for (int c : l3_to_smt[first_l3])     topo.ccx0_phys_cpus.push_back(c);
            ++it;
            for (; it != l3_ids.end(); ++it) {
                for (int c : l3_to_primary[*it]) topo.ccx1_phys_cpus.push_back(c);
                for (int c : l3_to_smt[*it])     topo.ccx1_phys_cpus.push_back(c);
            }
        } else {
            topo.ccx0_phys_cpus = topo.allowed_cpus;
        }
#else
        topo.ccx0_phys_cpus = topo.allowed_cpus;
#endif
        for (int c : topo.ccx0_phys_cpus) topo.ordered_cpus.push_back(c);
        for (int c : topo.ccx1_phys_cpus) topo.ordered_cpus.push_back(c);
        for (int c : topo.smt_siblings)   topo.ordered_cpus.push_back(c);
        return topo;
    }
};

// Cache-line-isolated sense-reversing spin-then-futex barrier.
// Uses C++20 `std::atomic<int>::wait()` / `notify_all()` which lowers directly to
// Linux `FUTEX_WAIT_PRIVATE` / `FUTEX_WAKE_PRIVATE` with zero heap allocations.
struct alignas(64) CcxSenseBarrier {
    alignas(64) std::atomic<int> arrived{0};
    alignas(64) std::atomic<int> sense{0};
    alignas(64) std::atomic<int> waiters{0};

    void reset() noexcept {
        arrived.store(0, std::memory_order_release);
        sense.store(0, std::memory_order_release);
        waiters.store(0, std::memory_order_release);
    }

    void arrive_and_wait(int participants, int& local_sense, uint32_t spin_iters = 512u) noexcept {
        if (participants <= 1) return;
        const int target_sense = local_sense ^ 1;
        local_sense = target_sense;

        if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == participants) {
            arrived.store(0, std::memory_order_relaxed);
            sense.store(target_sense, std::memory_order_seq_cst);
            if (waiters.load(std::memory_order_seq_cst) > 0) {
                sense.notify_all();
            }
            return;
        }

        // Short spin phase to absorb Zen+ intra-/inter-CCX wakeup jitter before futex sleep
        for (uint32_t s = 0; s < spin_iters; ++s) {
            if (sense.load(std::memory_order_acquire) == target_sense) return;
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
        }

        // Futex sleep phase (Dekker seq_cst protocol prevents lost wakeups)
        while (sense.load(std::memory_order_acquire) != target_sense) {
            waiters.fetch_add(1, std::memory_order_seq_cst);
            const int cur = sense.load(std::memory_order_seq_cst);
            if (cur != target_sense) {
                sense.wait(cur, std::memory_order_acquire);
            }
            waiters.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
};

// Cache-line-isolated per-CCX work queue (CCX0: cores 0..3, CCX1: cores 4..7)
// Eliminates Infinity Fabric cache-line ping-pong between CCX0 and CCX1 workers.
struct alignas(64) CcxWorkQueue {
    alignas(64) std::atomic<size_t> next_item{0};
    size_t end_item = 0;
    size_t workers_in_ccx = 0;
};

class CCXThreadPool {
public:
    explicit CCXThreadPool(size_t num_threads = 0)
        : topo_(ZenCcxTopology::detect_from_sysfs()),
          allow_smt_(topo_.allow_smt),
          num_threads_(1),
          num_ccx0_workers_(1),
          stop_(false),
          epoch_(0),
          sleeping_workers_(0),
          active_workers_(1),
          main_sense_(0)
    {
        init_workers_locked(num_threads);
    }

    CCXThreadPool(size_t num_threads, bool allow_smt)
        : topo_(ZenCcxTopology::detect_from_sysfs(allow_smt ? 1 : 0)),
          allow_smt_(allow_smt),
          num_threads_(1),
          num_ccx0_workers_(1),
          stop_(false),
          epoch_(0),
          sleeping_workers_(0),
          active_workers_(1),
          main_sense_(0)
    {
        init_workers_locked(num_threads);
    }

    ~CCXThreadPool() {
        shutdown_workers_locked();
    }

    CCXThreadPool(const CCXThreadPool&) = delete;
    CCXThreadPool& operator=(const CCXThreadPool&) = delete;

    size_t num_threads() const noexcept { return num_threads_.load(std::memory_order_acquire); }
    size_t num_ccx0_workers() const noexcept { return num_ccx0_workers_.load(std::memory_order_acquire); }
    bool allow_smt() const noexcept { return allow_smt_.load(std::memory_order_acquire); }
    const ZenCcxTopology& topology() const noexcept { return topo_; }

    static bool allow_smt_detected() { return ZenCcxTopology::allow_smt_detected(); }
    static bool hypervisor_detected() { return ZenCcxTopology::detect_hypervisor_flag(); }
    static size_t requested_threads() noexcept { return ZenCcxTopology::requested_threads_from_env(); }

    void configure(size_t num_threads, bool allow_smt) {
        if (active_pool_tl() == this) return;
        std::lock_guard<std::mutex> dispatch_lock(dispatch_mtx_);
        shutdown_workers_locked();
        topo_ = ZenCcxTopology::detect_from_sysfs(allow_smt ? 1 : 0);
        allow_smt_.store(allow_smt, std::memory_order_release);
        stop_.store(false, std::memory_order_release);
        epoch_.store(0, std::memory_order_release);
        sleeping_workers_.store(0, std::memory_order_release);
        active_workers_.store(1, std::memory_order_release);
        join_barrier_.reset();
        main_sense_ = 0;
        for (auto& q : queues_) {
            q.next_item.store(0, std::memory_order_release);
            q.end_item = 0;
            q.workers_in_ccx = 0;
        }
        init_workers_locked(num_threads);
    }

    void set_thread_count(size_t num_threads) {
        configure(num_threads, allow_smt_.load(std::memory_order_acquire));
    }

    // Legacy & zero-alloc 3-arg parallel_for: fn(begin, end, tid)
    template <typename Fn>
    void parallel_for(size_t count, Fn&& fn) noexcept {
        parallel_for_adaptive(count, SIZE_MAX, std::forward<Fn>(fn));
    }

    // Adaptive 1-CCX (<= 128 KB) vs 2-CCX (> 128 KB) 3-arg zero-alloc parallel_for
    template <typename Fn>
    void parallel_for_adaptive(size_t count, size_t working_set_bytes, Fn&& fn) noexcept {
        if (count == 0) return;
        const size_t nt = num_threads_.load(std::memory_order_acquire);
        if (nt <= 1 || count <= 1 || active_pool_tl() == this) {
            fn(0, count, 0);
            return;
        }
        struct Ctx { std::remove_reference_t<Fn>* f; };
        Ctx ctx{std::addressof(fn)};
        auto tramp = +[](void* raw, size_t lo, size_t hi, size_t tid) noexcept {
            (*static_cast<Ctx*>(raw)->f)(lo, hi, tid);
        };
        const size_t ccx0_w = num_ccx0_workers_.load(std::memory_order_acquire);
        const size_t active = (working_set_bytes <= 131072ULL)
                            ? std::min(ccx0_w, count)
                            : std::min(nt, count);
        dispatch_raw(0, count, std::max<size_t>(1, active), tramp, &ctx);
    }

    // Zero-alloc 2-arg parallel_for over [begin, end): fn(lo, hi)
    template <typename Fn>
    void parallel_for_zero_alloc(size_t begin, size_t end, size_t working_set_bytes, Fn&& fn) noexcept {
        if (end <= begin) return;
        const size_t count = end - begin;
        const size_t nt = num_threads_.load(std::memory_order_acquire);
        if (nt <= 1 || count <= 1 || active_pool_tl() == this) {
            fn(begin, end);
            return;
        }
        struct Ctx { std::remove_reference_t<Fn>* f; size_t base; };
        Ctx ctx{std::addressof(fn), begin};
        auto tramp = +[](void* raw, size_t lo, size_t hi, size_t) noexcept {
            auto* c = static_cast<Ctx*>(raw);
            (*c->f)(c->base + lo, c->base + hi);
        };
        const size_t ccx0_w = num_ccx0_workers_.load(std::memory_order_acquire);
        const size_t active = (working_set_bytes <= 131072ULL)
                            ? std::min(ccx0_w, count)
                            : std::min(nt, count);
        dispatch_raw(0, count, std::max<size_t>(1, active), tramp, &ctx);
    }

    static CCXThreadPool& global() {
        static CCXThreadPool pool;
        return pool;
    }

private:
    using TrampolineFn = void (*)(void*, size_t, size_t, size_t) noexcept;

    void init_workers_locked(size_t num_threads) {
        const size_t env_threads = ZenCcxTopology::requested_threads_from_env();
        const size_t phys_count = topo_.ccx0_phys_cpus.size() + topo_.ccx1_phys_cpus.size();
        const bool smt = allow_smt_.load(std::memory_order_acquire);
        size_t nt = 1;
        if (num_threads > 0) {
            nt = num_threads;
        } else if (env_threads > 0) {
            nt = env_threads;
        } else if (smt) {
            nt = std::max<size_t>(1, topo_.allowed_cpus.size());
        } else if (phys_count > 0) {
            nt = phys_count;
        } else {
            nt = std::max<size_t>(1, topo_.allowed_cpus.size());
        }

        size_t ccx0_w = 1;
        if (!topo_.ccx0_phys_cpus.empty()) {
            ccx0_w = std::min(nt, topo_.ccx0_phys_cpus.size());
        } else {
            // Zen+ Ryzen 7 2700X default: 4 cores per CCX (cores 0..3 vs 4..7)
            ccx0_w = std::min<size_t>(nt, 4u);
        }

        num_threads_.store(nt, std::memory_order_release);
        num_ccx0_workers_.store(ccx0_w, std::memory_order_release);

        if (nt > 1) {
            workers_.reserve(nt - 1);
            for (size_t t = 1; t < nt; ++t) {
                workers_.emplace_back([this, t]() { worker_loop(t); });
#ifdef __linux__
                if (!topo_.ordered_cpus.empty()) {
                    const int cpu = topo_.ordered_cpus[t % topo_.ordered_cpus.size()];
                    if (cpu >= 0 && cpu < CPU_SETSIZE) {
                        cpu_set_t cpuset;
                        CPU_ZERO(&cpuset);
                        CPU_SET(cpu, &cpuset);
                        (void)pthread_setaffinity_np(workers_.back().native_handle(), sizeof(cpu_set_t), &cpuset);
                    }
                }
#endif
            }
#ifdef __linux__
            // Save original calling-thread affinity + thread identity before pinning tid=0 to CCX0 core 0
            if (!topo_.ordered_cpus.empty()) {
                const int cpu0 = topo_.ordered_cpus[0];
                if (cpu0 >= 0 && cpu0 < CPU_SETSIZE) {
                    if (!has_saved_main_affinity_) {
                        CPU_ZERO(&saved_main_affinity_);
                        if (sched_getaffinity(0, sizeof(saved_main_affinity_), &saved_main_affinity_) == 0) {
                            saved_main_thread_ = pthread_self();
                            has_saved_main_affinity_ = true;
                        }
                    }
                    cpu_set_t cpuset0;
                    CPU_ZERO(&cpuset0);
                    CPU_SET(cpu0, &cpuset0);
                    (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset0);
                }
            }
#endif
        }
    }

    void shutdown_workers_locked() noexcept {
        if (!workers_.empty()) {
            stop_.store(true, std::memory_order_release);
            const int next_ep = static_cast<int>(static_cast<uint32_t>(epoch_.load(std::memory_order_relaxed)) + 1u);
            epoch_.store(next_ep, std::memory_order_seq_cst);
            epoch_.notify_all();
            for (auto& w : workers_) {
                if (w.joinable()) w.join();
            }
            workers_.clear();
        }
#ifdef __linux__
        // Only restore saved affinity if we are on the exact same thread that was pinned!
        if (has_saved_main_affinity_) {
            if (pthread_equal(pthread_self(), saved_main_thread_)) {
                (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &saved_main_affinity_);
            }
            has_saved_main_affinity_ = false;
        }
#endif
    }

    static const CCXThreadPool*& active_pool_tl() noexcept {
        thread_local const CCXThreadPool* active = nullptr;
        return active;
    }

    void dispatch_raw(size_t /*begin*/, size_t count, size_t active, TrampolineFn tramp, void* ctx) noexcept {
        if (active <= 1) {
            tramp(ctx, 0, count, 0);
            return;
        }
        std::lock_guard<std::mutex> dispatch_lock(dispatch_mtx_);
        const size_t total_pool_threads = workers_.size() + 1;
        const size_t eff_active = std::min(active, total_pool_threads);
        if (eff_active <= 1) {
            tramp(ctx, 0, count, 0);
            return;
        }

        const size_t ccx0_cap = std::max<size_t>(1, num_ccx0_workers_.load(std::memory_order_acquire));
        trampoline_ = tramp;
        ctx_        = ctx;
        active_workers_.store(eff_active, std::memory_order_release);

        // Partition work strictly by Zen+ CCX L3 domain (CCX0 cores 0..3 vs CCX1 cores 4..7)
        if (eff_active <= ccx0_cap) {
            queues_[0].next_item.store(0, std::memory_order_relaxed);
            queues_[0].end_item = count;
            queues_[0].workers_in_ccx = eff_active;
            queues_[1].next_item.store(count, std::memory_order_relaxed);
            queues_[1].end_item = count;
            queues_[1].workers_in_ccx = 0;
        } else {
            const size_t ccx0_active = ccx0_cap;
            const size_t ccx1_active = eff_active - ccx0_active;
            const size_t split = (count * ccx0_active) / eff_active;
            queues_[0].next_item.store(0, std::memory_order_relaxed);
            queues_[0].end_item = split;
            queues_[0].workers_in_ccx = ccx0_active;
            queues_[1].next_item.store(split, std::memory_order_relaxed);
            queues_[1].end_item = count;
            queues_[1].workers_in_ccx = ccx1_active;
        }

        const int next_ep = static_cast<int>(static_cast<uint32_t>(epoch_.load(std::memory_order_relaxed)) + 1u);
        epoch_.store(next_ep, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            epoch_.notify_all();
        }

        {
            const CCXThreadPool* prev = active_pool_tl();
            active_pool_tl() = this;
            struct Guard { const CCXThreadPool* p; ~Guard() { active_pool_tl() = p; } } guard{prev};
            run_ccx_work_loop(0, eff_active, ccx0_cap);
        }

        // Sense-reversing spin-then-futex barrier guarantees all workers have finished before ctx_ is destroyed
        join_barrier_.arrive_and_wait(static_cast<int>(total_pool_threads), main_sense_);
        ctx_ = nullptr;
        trampoline_ = nullptr;
    }

    void drain_queue(CcxWorkQueue& q, size_t tid, size_t denom_workers) noexcept {
        const size_t end = q.end_item;
        const TrampolineFn tramp = trampoline_;
        void* const ctx = ctx_;
        const size_t div = std::max<size_t>(1u, denom_workers * 2u);
        while (true) {
            const size_t cur = q.next_item.load(std::memory_order_relaxed);
            if (cur >= end) break;
            const size_t rem = end - cur;
            const size_t take = std::max<size_t>(1u, rem / div);
            const size_t lo = q.next_item.fetch_add(take, std::memory_order_acq_rel);
            if (lo >= end) break;
            const size_t hi = std::min(lo + take, end);
            tramp(ctx, lo, hi, tid);
        }
    }

    void run_ccx_work_loop(size_t tid, size_t active, size_t ccx0_cap) noexcept {
        const size_t my_ccx = (tid < ccx0_cap) ? 0u : 1u;
        // Phase 1: Drain local CCX queue exclusively (zero Infinity Fabric atomic contention)
        drain_queue(queues_[my_ccx], tid, std::max<size_t>(1u, queues_[my_ccx].workers_in_ccx));
        // Phase 2: Tail-steal from peer CCX only if both CCXs are active and peer still has work
        if (active > ccx0_cap) {
            const size_t peer_ccx = my_ccx ^ 1u;
            if (queues_[peer_ccx].next_item.load(std::memory_order_relaxed) < queues_[peer_ccx].end_item) {
                drain_queue(queues_[peer_ccx], tid, active);
            }
        }
    }

    void worker_loop(size_t tid) {
        int seen_epoch = 0;
        int local_sense = 0;
        const int total_pool_threads = static_cast<int>(num_threads_.load(std::memory_order_acquire));
        while (true) {
            int cur = epoch_.load(std::memory_order_acquire);
            if (cur == seen_epoch) {
                // 15 us spin window before C++20 futex wait
                const auto spin_start = std::chrono::steady_clock::now();
                while (cur == seen_epoch) {
                    for (int k = 0; k < 64; ++k) {
#if defined(__x86_64__) || defined(_M_X64)
                        __builtin_ia32_pause();
#endif
                    }
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen_epoch) break;
                    const auto elapsed = std::chrono::steady_clock::now() - spin_start;
                    if (elapsed >= std::chrono::microseconds(15)) break;
                }
                while (cur == seen_epoch) {
                    sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                    cur = epoch_.load(std::memory_order_seq_cst);
                    if (cur == seen_epoch) {
                        epoch_.wait(seen_epoch, std::memory_order_acquire);
                        cur = epoch_.load(std::memory_order_acquire);
                    }
                    sleeping_workers_.fetch_sub(1, std::memory_order_acq_rel);
                }
            }
            if (stop_.load(std::memory_order_acquire)) break;
            seen_epoch = cur;
            const size_t active = active_workers_.load(std::memory_order_acquire);
            const size_t ccx0_cap = std::max<size_t>(1, num_ccx0_workers_.load(std::memory_order_acquire));
            if (tid < active) {
                const CCXThreadPool* prev = active_pool_tl();
                active_pool_tl() = this;
                struct Guard { const CCXThreadPool* p; ~Guard() { active_pool_tl() = p; } } guard{prev};
                run_ccx_work_loop(tid, active, ccx0_cap);
            }
            // EVERY worker participates in the sense-reversing barrier so no stale worker can
            // overlap with a subsequent dispatch_raw() or dereference a destroyed stack ctx.
            join_barrier_.arrive_and_wait(total_pool_threads, local_sense);
        }
    }

    ZenCcxTopology topo_;
    std::atomic<bool> allow_smt_;
    std::atomic<size_t> num_threads_;
    std::atomic<size_t> num_ccx0_workers_;
    alignas(64) std::atomic<bool> stop_;
    alignas(64) std::atomic<int> epoch_;
    alignas(64) std::atomic<int> sleeping_workers_;
    alignas(64) std::atomic<size_t> active_workers_;
    alignas(64) std::mutex dispatch_mtx_;
    TrampolineFn trampoline_ = nullptr;
    void* ctx_ = nullptr;
    int main_sense_ = 0;
    alignas(64) CcxSenseBarrier join_barrier_;
    alignas(64) std::array<CcxWorkQueue, 2> queues_{};
    std::vector<std::thread> workers_;
#ifdef __linux__
    cpu_set_t saved_main_affinity_{};
    pthread_t saved_main_thread_{};
    bool has_saved_main_affinity_ = false;
#endif
};

} // namespace spectral::kernels

namespace spectral {
using spectral::kernels::ZenCcxTopology;
using spectral::kernels::CcxSenseBarrier;
using spectral::kernels::CcxWorkQueue;
using spectral::kernels::CCXThreadPool;
} // namespace spectral
