#pragma once
// Spectral-Stream-CPP v16.x (Phase 5): Zero-Copy TokenRingV1, SpscTicketLaneV1,
// 16-Spoke Deficit Round Robin (DRR) VOQ Scheduler, Page-Coalescing Batch Planner,
// FairAdmissionGateV1 RAII Capacity Guard, and WholePathSloTracker.
// Zero external dependencies; C++20 lock-free cache-line-aligned primitives.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace spectral::runtime {

// ============================================================================
// 1. Zero-Copy 16-Byte TokenFrameV1 & 64-Slot Strict-FIFO TokenRingV1
//    4 frames per 64-byte cache line; never drops or reorders frames.
// ============================================================================
struct alignas(16) TokenFrameV1 {
    static constexpr uint32_t kFlagNone      = 0u;
    static constexpr uint32_t kFlagEos       = 1u << 0;
    static constexpr uint32_t kFlagReasoning = 1u << 1;
    static constexpr uint32_t kFlagToolCall  = 1u << 2;
    static constexpr uint32_t kFlagCongMark  = 1u << 3;
    static constexpr uint32_t kFlagFinal     = 1u << 4;

    uint32_t token_id = 0u;
    uint32_t seq_no   = 0u;
    uint32_t flags    = kFlagNone;
    uint32_t aux      = 0u;
};

static_assert(sizeof(TokenFrameV1) == 16, "TokenFrameV1 must be exactly 16 bytes (4 frames per 64B cache line)");
static_assert(sizeof(TokenFrameV1) * 4 == 64, "4 TokenFrameV1 frames must fit exactly in one 64B cache line");

struct DrainReceiptSnapshotV1 {
    uint64_t frames_pushed       = 0u;
    uint64_t frames_drained      = 0u;
    uint64_t bytes_sent          = 0u;
    uint64_t cong_marks          = 0u;
    uint64_t last_seq_no         = 0u;
    bool     client_disconnected = false;
    bool     deadline_exceeded   = false;
    bool     completed           = false;
};

struct alignas(64) DrainReceiptV1 {
    std::atomic<uint64_t> frames_pushed{0u};
    std::atomic<uint64_t> frames_drained{0u};
    std::atomic<uint64_t> bytes_sent{0u};
    std::atomic<uint64_t> cong_marks{0u};
    std::atomic<uint64_t> last_seq_no{0u};
    std::atomic<bool>     client_disconnected{false};
    std::atomic<bool>     deadline_exceeded{false};
    std::atomic<bool>     completed{false};

    void reset() noexcept {
        frames_pushed.store(0u, std::memory_order_relaxed);
        frames_drained.store(0u, std::memory_order_relaxed);
        bytes_sent.store(0u, std::memory_order_relaxed);
        cong_marks.store(0u, std::memory_order_relaxed);
        last_seq_no.store(0u, std::memory_order_relaxed);
        client_disconnected.store(false, std::memory_order_relaxed);
        deadline_exceeded.store(false, std::memory_order_relaxed);
        completed.store(false, std::memory_order_relaxed);
    }

    DrainReceiptSnapshotV1 snapshot() const noexcept {
        DrainReceiptSnapshotV1 s;
        s.frames_pushed       = frames_pushed.load(std::memory_order_acquire);
        s.frames_drained      = frames_drained.load(std::memory_order_acquire);
        s.bytes_sent          = bytes_sent.load(std::memory_order_acquire);
        s.cong_marks          = cong_marks.load(std::memory_order_acquire);
        s.last_seq_no         = last_seq_no.load(std::memory_order_acquire);
        s.client_disconnected = client_disconnected.load(std::memory_order_acquire);
        s.deadline_exceeded   = deadline_exceeded.load(std::memory_order_acquire);
        s.completed           = completed.load(std::memory_order_acquire);
        return s;
    }
};

class alignas(64) TokenRingV1 {
public:
    static constexpr size_t kSlots         = 64u;
    static constexpr size_t kMask          = kSlots - 1u;
    static constexpr size_t kHighWatermark = 48u; // 75% sliding-window congestion mark
    static constexpr size_t kLowWatermark  = 16u; // 25% hysteresis clear

    static_assert((kSlots & (kSlots - 1u)) == 0u, "kSlots must be a power of two");

    TokenRingV1() noexcept = default;
    TokenRingV1(const TokenRingV1&) = delete;
    TokenRingV1& operator=(const TokenRingV1&) = delete;

    void reset() noexcept {
        head_.store(0u, std::memory_order_relaxed);
        tail_.store(0u, std::memory_order_relaxed);
        cong_mark_.store(false, std::memory_order_relaxed);
        closed_.store(false, std::memory_order_relaxed);
        receipt_.reset();
    }

    // Strict-FIFO zero-drop push: returns false if ring is full or closed.
    bool try_push(TokenFrameV1 frame) noexcept {
        if (closed_.load(std::memory_order_acquire)) return false;
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        const uint64_t h = head_.load(std::memory_order_acquire);
        const uint64_t used = t - h;
        if (used >= kSlots) {
            cong_mark_.store(true, std::memory_order_release);
            receipt_.cong_marks.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (used + 1u >= kHighWatermark) {
            cong_mark_.store(true, std::memory_order_release);
            frame.flags |= TokenFrameV1::kFlagCongMark;
            receipt_.cong_marks.fetch_add(1u, std::memory_order_relaxed);
        }
        slots_[t & kMask] = frame;
        tail_.store(t + 1u, std::memory_order_release);
        receipt_.frames_pushed.fetch_add(1u, std::memory_order_relaxed);
        receipt_.last_seq_no.store(frame.seq_no, std::memory_order_release);
        return true;
    }

    // Backpressure-aware blocking push respecting a hard wall-clock deadline.
    bool push_until(const TokenFrameV1& frame,
                    std::chrono::steady_clock::time_point deadline) noexcept {
        while (!try_push(frame)) {
            if (closed_.load(std::memory_order_acquire) ||
                receipt_.client_disconnected.load(std::memory_order_acquire)) {
                return false;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                receipt_.deadline_exceeded.store(true, std::memory_order_release);
                return false;
            }
            std::this_thread::yield();
        }
        return true;
    }

    // Strict-FIFO pop: returns false if empty.
    bool try_pop(TokenFrameV1& out) noexcept {
        const uint64_t h = head_.load(std::memory_order_relaxed);
        const uint64_t t = tail_.load(std::memory_order_acquire);
        if (h == t) return false;
        out = slots_[h & kMask];
        head_.store(h + 1u, std::memory_order_release);
        receipt_.frames_drained.fetch_add(1u, std::memory_order_relaxed);
        const uint64_t remaining = t - (h + 1u);
        if (remaining <= kLowWatermark && cong_mark_.load(std::memory_order_relaxed)) {
            cong_mark_.store(false, std::memory_order_release);
        }
        return true;
    }

    // Drain up to max_n frames in strict FIFO order.
    size_t drain_batch(TokenFrameV1* out, size_t max_n) noexcept {
        if (!out || max_n == 0u) return 0u;
        size_t n = 0u;
        while (n < max_n && try_pop(out[n])) {
            ++n;
        }
        return n;
    }

    void record_bytes_sent(uint64_t bytes) noexcept {
        receipt_.bytes_sent.fetch_add(bytes, std::memory_order_relaxed);
    }

    void mark_client_disconnected() noexcept {
        receipt_.client_disconnected.store(true, std::memory_order_release);
        closed_.store(true, std::memory_order_release);
    }

    void mark_deadline_exceeded() noexcept {
        receipt_.deadline_exceeded.store(true, std::memory_order_release);
        closed_.store(true, std::memory_order_release);
    }

    void mark_completed() noexcept {
        receipt_.completed.store(true, std::memory_order_release);
        closed_.store(true, std::memory_order_release);
    }

    void close() noexcept {
        closed_.store(true, std::memory_order_release);
    }

    bool is_closed() const noexcept {
        return closed_.load(std::memory_order_acquire);
    }

    bool cong_mark() const noexcept {
        return cong_mark_.load(std::memory_order_acquire);
    }

    size_t size() const noexcept {
        const uint64_t t = tail_.load(std::memory_order_acquire);
        const uint64_t h = head_.load(std::memory_order_acquire);
        return static_cast<size_t>(t - h);
    }

    bool empty() const noexcept { return size() == 0u; }
    bool full() const noexcept { return size() >= kSlots; }

    const DrainReceiptV1& receipt() const noexcept { return receipt_; }
    DrainReceiptSnapshotV1 receipt_snapshot() const noexcept { return receipt_.snapshot(); }

private:
    alignas(64) std::array<TokenFrameV1, kSlots> slots_{};
    alignas(64) std::atomic<uint64_t> head_{0u};
    alignas(64) std::atomic<uint64_t> tail_{0u};
    alignas(64) std::atomic<bool> cong_mark_{false};
    alignas(64) std::atomic<bool> closed_{false};
    DrainReceiptV1 receipt_{};
};

static_assert(alignof(TokenRingV1) == 64, "TokenRingV1 must be 64-byte cache-line aligned");

// ============================================================================
// 2. Prefix Cache Key & RequestTicketV1 + Lock-Free SpscTicketLaneV1 (80% Threshold)
// ============================================================================
inline uint64_t prefix_cache_key_v1(std::string_view prompt) noexcept {
    // 64-bit FNV-1a + SplitMix64 finalizer for low-collision prefix grouping
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : prompt) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

struct RequestTicketV1 {
    uint64_t ticket_id    = 0u;
    uint64_t prefix_hash  = 0u;
    uint64_t arrival_ns   = 0u;
    int      client_fd    = -1;
    uint32_t spoke_id     = 0u;
    uint32_t cost_tokens  = 16u;
    uint32_t shared_pages = 0u;
    uint32_t unique_pages = 1u;
};

template <size_t Capacity = 64u>
class alignas(64) SpscTicketLaneV1 {
public:
    static constexpr size_t kCapacity             = Capacity;
    static constexpr size_t kMask                 = Capacity - 1u;
    static constexpr size_t kPressureThresholdPct = 80u;
    static constexpr size_t kPressureThreshold    = (Capacity * kPressureThresholdPct + 99u) / 100u;

    static_assert(Capacity >= 2u && (Capacity & (Capacity - 1u)) == 0u,
                  "SpscTicketLaneV1 Capacity must be a power of two >= 2");

    SpscTicketLaneV1() noexcept = default;
    SpscTicketLaneV1(const SpscTicketLaneV1&) = delete;
    SpscTicketLaneV1& operator=(const SpscTicketLaneV1&) = delete;

    bool try_enqueue(const RequestTicketV1& ticket) noexcept {
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        const uint64_t h = head_.load(std::memory_order_acquire);
        if ((t - h) >= kCapacity) return false;
        ring_[t & kMask] = ticket;
        tail_.store(t + 1u, std::memory_order_release);
        return true;
    }

    bool try_dequeue(RequestTicketV1& out) noexcept {
        const uint64_t h = head_.load(std::memory_order_relaxed);
        const uint64_t t = tail_.load(std::memory_order_acquire);
        if (h == t) return false;
        out = ring_[h & kMask];
        head_.store(h + 1u, std::memory_order_release);
        return true;
    }

    size_t size() const noexcept {
        const uint64_t t = tail_.load(std::memory_order_acquire);
        const uint64_t h = head_.load(std::memory_order_acquire);
        return static_cast<size_t>(t - h);
    }

    constexpr size_t capacity() const noexcept { return kCapacity; }
    bool empty() const noexcept { return size() == 0u; }
    bool full() const noexcept { return size() >= kCapacity; }

    // Returns true once occupancy reaches >= 80% pressure threshold.
    bool is_under_pressure() const noexcept {
        return size() * 100u >= kCapacity * kPressureThresholdPct;
    }

    uint32_t occupancy_pct() const noexcept {
        return static_cast<uint32_t>((size() * 100u) / kCapacity);
    }

private:
    alignas(64) std::array<RequestTicketV1, kCapacity> ring_{};
    alignas(64) std::atomic<uint64_t> head_{0u};
    alignas(64) std::atomic<uint64_t> tail_{0u};
};

static_assert(alignof(SpscTicketLaneV1<64>) == 64, "SpscTicketLaneV1 must be 64-byte aligned");

// ============================================================================
// 3. FairAdmissionGateV1 RAII Capacity Guard (503 Service Unavailable Backpressure)
// ============================================================================
class alignas(64) FairAdmissionGateV1 {
public:
    class Lease {
    public:
        Lease() noexcept = default;
        explicit Lease(FairAdmissionGateV1* gate) noexcept : gate_(gate) {}
        ~Lease() noexcept { release(); }

        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;

        Lease(Lease&& other) noexcept : gate_(other.gate_) {
            other.gate_ = nullptr;
        }
        Lease& operator=(Lease&& other) noexcept {
            if (this != &other) {
                release();
                gate_ = other.gate_;
                other.gate_ = nullptr;
            }
            return *this;
        }

        explicit operator bool() const noexcept { return gate_ != nullptr; }
        bool valid() const noexcept { return gate_ != nullptr; }

        void release() noexcept {
            if (gate_) {
                gate_->release_slot();
                gate_ = nullptr;
            }
        }

    private:
        FairAdmissionGateV1* gate_ = nullptr;
    };

    explicit FairAdmissionGateV1(size_t max_capacity = 64u) noexcept
        : max_capacity_(std::max<size_t>(1u, max_capacity)) {}

    FairAdmissionGateV1(const FairAdmissionGateV1&) = delete;
    FairAdmissionGateV1& operator=(const FairAdmissionGateV1&) = delete;

    Lease try_acquire() noexcept {
        size_t cur = active_.load(std::memory_order_acquire);
        while (true) {
            if (cur >= max_capacity_) {
                rejected_503_.fetch_add(1u, std::memory_order_relaxed);
                return Lease{};
            }
            if (active_.compare_exchange_weak(cur, cur + 1u,
                                              std::memory_order_acq_rel,
                                              std::memory_order_acquire)) {
                admitted_.fetch_add(1u, std::memory_order_relaxed);
                return Lease{this};
            }
        }
    }

    size_t in_flight() const noexcept { return active_.load(std::memory_order_acquire); }
    size_t capacity() const noexcept { return max_capacity_; }
    uint64_t total_admitted() const noexcept { return admitted_.load(std::memory_order_relaxed); }
    uint64_t total_rejected_503() const noexcept { return rejected_503_.load(std::memory_order_relaxed); }

private:
    friend class Lease;
    void release_slot() noexcept {
        active_.fetch_sub(1u, std::memory_order_acq_rel);
    }

    size_t max_capacity_ = 64u;
    alignas(64) std::atomic<size_t> active_{0u};
    std::atomic<uint64_t> admitted_{0u};
    std::atomic<uint64_t> rejected_503_{0u};
};

// ============================================================================
// 4. Oldest-Group-First PageCoalescingPlanner
//    Counts shared KV/weight pages ONCE per compatible prefix group.
// ============================================================================
struct CoalescedBatchV1 {
    std::vector<RequestTicketV1> tickets;
    uint64_t primary_prefix_hash   = 0u;
    uint32_t total_effective_pages = 0u;
    uint32_t saved_shared_pages    = 0u;
};

class PageCoalescingPlanner {
public:
    static CoalescedBatchV1 plan(const std::vector<RequestTicketV1>& pending,
                                 uint32_t max_page_budget,
                                 size_t max_batch_size) {
        CoalescedBatchV1 out;
        if (pending.empty() || max_batch_size == 0u || max_page_budget == 0u) return out;

        struct Group {
            uint64_t prefix_hash = 0u;
            uint64_t oldest_ns   = UINT64_MAX;
            std::vector<size_t> indices;
        };

        std::unordered_map<uint64_t, size_t> group_map;
        std::vector<Group> groups;
        groups.reserve(pending.size());

        for (size_t i = 0; i < pending.size(); ++i) {
            const uint64_t key = pending[i].prefix_hash;
            auto it = group_map.find(key);
            if (it == group_map.end()) {
                const size_t gid = groups.size();
                group_map.emplace(key, gid);
                groups.push_back(Group{key, pending[i].arrival_ns, {i}});
            } else {
                auto& g = groups[it->second];
                if (pending[i].arrival_ns < g.oldest_ns) g.oldest_ns = pending[i].arrival_ns;
                g.indices.push_back(i);
            }
        }

        // Oldest-group-first ordering (zero head-of-line starvation)
        std::sort(groups.begin(), groups.end(), [](const Group& a, const Group& b) {
            if (a.oldest_ns != b.oldest_ns) return a.oldest_ns < b.oldest_ns;
            return a.prefix_hash < b.prefix_hash;
        });

        for (auto& g : groups) {
            std::sort(g.indices.begin(), g.indices.end(), [&](size_t ia, size_t ib) {
                return pending[ia].arrival_ns < pending[ib].arrival_ns;
            });

            uint32_t group_shared_charged = 0u;
            for (size_t idx : g.indices) {
                if (out.tickets.size() >= max_batch_size) break;
                const auto& tk = pending[idx];
                // Shared pages are counted ONCE for the group; subsequent compatible
                // tickets in the same group only pay their unique pages (plus any delta
                // if their shared_pages exceeds what was already accounted for).
                const uint32_t marginal_shared = (tk.shared_pages > group_shared_charged)
                    ? (tk.shared_pages - group_shared_charged) : 0u;
                const uint32_t saved = tk.shared_pages - marginal_shared;
                const uint32_t marginal_pages = marginal_shared + tk.unique_pages;

                if (out.total_effective_pages + marginal_pages > max_page_budget) {
                    continue;
                }
                if (out.tickets.empty()) {
                    out.primary_prefix_hash = g.prefix_hash;
                }
                group_shared_charged = std::max(group_shared_charged, tk.shared_pages);
                out.total_effective_pages += marginal_pages;
                out.saved_shared_pages += saved;
                out.tickets.push_back(tk);
            }
            if (out.tickets.size() >= max_batch_size) break;
        }
        return out;
    }
};

// ============================================================================
// 5. 16-Spoke Deficit Round Robin Virtual Output Queue (DRR-VOQ) Scheduler
//    Eliminates head-of-line blocking across concurrent clients/tenants.
// ============================================================================
class DrrVoqSchedulerV1 {
public:
    static constexpr size_t   kNumSpokes           = 16u;
    static constexpr int64_t  kDefaultQuantum      = 64;
    static constexpr size_t   kDefaultMaxPerSpoke  = 64u;

    struct SpokeStats {
        uint64_t enqueued   = 0u;
        uint64_t dispatched = 0u;
        uint64_t dropped    = 0u;
        size_t   depth      = 0u;
    };

    explicit DrrVoqSchedulerV1(int64_t quantum = kDefaultQuantum,
                               size_t max_per_spoke = kDefaultMaxPerSpoke)
        : quantum_(std::max<int64_t>(1, quantum)),
          max_per_spoke_(std::max<size_t>(1u, max_per_spoke)) {}

    bool enqueue(uint32_t spoke_id, RequestTicketV1 ticket) {
        std::lock_guard<std::mutex> lk(mtx_);
        const size_t s = static_cast<size_t>(spoke_id) % kNumSpokes;
        auto& sp = spokes_[s];
        if (sp.queue.size() >= max_per_spoke_) {
            ++sp.dropped;
            return false;
        }
        ticket.spoke_id = static_cast<uint32_t>(s);
        if (ticket.cost_tokens == 0u) ticket.cost_tokens = 1u;
        const bool was_empty = sp.queue.empty();
        sp.queue.push_back(ticket);
        ++sp.enqueued;
        ++total_queued_;
        if (was_empty) {
            sp.deficit = 0;
            active_ring_.push_back(s);
        }
        return true;
    }

    bool dequeue_next(RequestTicketV1& out) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (total_queued_ == 0u || active_ring_.empty()) return false;

        // Standard DRR: rotate through active spokes, crediting quantum_ per visit.
        // Loop bound prevents livelock even if a single ticket has large cost_tokens.
        size_t guard = 0u;
        constexpr size_t kMaxIters = 1024u;
        while (!active_ring_.empty() && guard++ < kMaxIters) {
            const size_t s = active_ring_.front();
            active_ring_.pop_front();
            auto& sp = spokes_[s];
            if (sp.queue.empty()) {
                sp.deficit = 0;
                continue;
            }
            sp.deficit += quantum_;
            const int64_t cost = static_cast<int64_t>(std::max<uint32_t>(1u, sp.queue.front().cost_tokens));
            if (cost <= sp.deficit) {
                out = sp.queue.front();
                sp.queue.pop_front();
                sp.deficit -= cost;
                ++sp.dispatched;
                --total_queued_;
                if (!sp.queue.empty()) {
                    active_ring_.push_back(s);
                } else {
                    sp.deficit = 0; // Idle spoke does not hoard deficit credits
                }
                return true;
            }
            // Not enough credit yet; re-queue spoke at back of active ring
            active_ring_.push_back(s);
        }

        // Fallback if a single ticket cost exceeded kMaxIters * quantum_:
        // dispatch front of active_ring_ to guarantee forward progress.
        if (!active_ring_.empty()) {
            const size_t s = active_ring_.front();
            active_ring_.pop_front();
            auto& sp = spokes_[s];
            if (!sp.queue.empty()) {
                out = sp.queue.front();
                sp.queue.pop_front();
                sp.deficit = 0;
                ++sp.dispatched;
                --total_queued_;
                if (!sp.queue.empty()) active_ring_.push_back(s);
                return true;
            }
        }
        return false;
    }

    // Pop up to max_batch_size tickets via DRR then coalesce by prefix cache key.
    CoalescedBatchV1 dequeue_coalesced_batch(uint32_t max_page_budget, size_t max_batch_size) {
        std::vector<RequestTicketV1> candidates;
        candidates.reserve(max_batch_size);
        RequestTicketV1 tk{};
        while (candidates.size() < max_batch_size && dequeue_next(tk)) {
            candidates.push_back(tk);
        }
        return PageCoalescingPlanner::plan(candidates, max_page_budget, max_batch_size);
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return total_queued_;
    }

    size_t active_spokes() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return active_ring_.size();
    }

    SpokeStats spoke_stats(uint32_t spoke_id) const {
        std::lock_guard<std::mutex> lk(mtx_);
        const auto& sp = spokes_[static_cast<size_t>(spoke_id) % kNumSpokes];
        return SpokeStats{sp.enqueued, sp.dispatched, sp.dropped, sp.queue.size()};
    }

private:
    struct Spoke {
        std::deque<RequestTicketV1> queue;
        int64_t  deficit    = 0;
        uint64_t enqueued   = 0u;
        uint64_t dispatched = 0u;
        uint64_t dropped    = 0u;
    };

    mutable std::mutex mtx_;
    std::array<Spoke, kNumSpokes> spokes_{};
    std::deque<size_t> active_ring_;
    int64_t quantum_       = kDefaultQuantum;
    size_t  max_per_spoke_ = kDefaultMaxPerSpoke;
    size_t  total_queued_  = 0u;
};

// ============================================================================
// 6. WholePathSloTracker — Lock-Free End-to-End Request Latency & SLO Monitor
// ============================================================================
struct SloSnapshotV1 {
    uint64_t requests_tracked = 0u;
    uint64_t ttft_violations  = 0u;
    uint64_t total_violations = 0u;
    uint64_t last_ttft_us     = 0u;
    uint64_t last_total_us    = 0u;
    uint64_t max_ttft_us      = 0u;
    uint64_t max_total_us     = 0u;
};

class alignas(64) WholePathSloTracker {
public:
    explicit WholePathSloTracker(uint64_t ttft_slo_us = 2'000'000u,
                                 uint64_t total_slo_us = 30'000'000u) noexcept
        : ttft_slo_us_(ttft_slo_us), total_slo_us_(total_slo_us) {}

    void record(uint64_t ttft_us, uint64_t total_us) noexcept {
        requests_tracked_.fetch_add(1u, std::memory_order_relaxed);
        last_ttft_us_.store(ttft_us, std::memory_order_relaxed);
        last_total_us_.store(total_us, std::memory_order_relaxed);
        if (ttft_us > ttft_slo_us_) {
            ttft_violations_.fetch_add(1u, std::memory_order_relaxed);
        }
        if (total_us > total_slo_us_) {
            total_violations_.fetch_add(1u, std::memory_order_relaxed);
        }
        update_max(max_ttft_us_, ttft_us);
        update_max(max_total_us_, total_us);
    }

    SloSnapshotV1 snapshot() const noexcept {
        SloSnapshotV1 s;
        s.requests_tracked = requests_tracked_.load(std::memory_order_relaxed);
        s.ttft_violations  = ttft_violations_.load(std::memory_order_relaxed);
        s.total_violations = total_violations_.load(std::memory_order_relaxed);
        s.last_ttft_us     = last_ttft_us_.load(std::memory_order_relaxed);
        s.last_total_us    = last_total_us_.load(std::memory_order_relaxed);
        s.max_ttft_us      = max_ttft_us_.load(std::memory_order_relaxed);
        s.max_total_us     = max_total_us_.load(std::memory_order_relaxed);
        return s;
    }

private:
    static void update_max(std::atomic<uint64_t>& target, uint64_t val) noexcept {
        uint64_t prev = target.load(std::memory_order_relaxed);
        while (val > prev &&
               !target.compare_exchange_weak(prev, val, std::memory_order_relaxed, std::memory_order_relaxed)) {
        }
    }

    uint64_t ttft_slo_us_  = 2'000'000u;
    uint64_t total_slo_us_ = 30'000'000u;
    std::atomic<uint64_t> requests_tracked_{0u};
    std::atomic<uint64_t> ttft_violations_{0u};
    std::atomic<uint64_t> total_violations_{0u};
    std::atomic<uint64_t> last_ttft_us_{0u};
    std::atomic<uint64_t> last_total_us_{0u};
    std::atomic<uint64_t> max_ttft_us_{0u};
    std::atomic<uint64_t> max_total_us_{0u};
};

} // namespace spectral::runtime
