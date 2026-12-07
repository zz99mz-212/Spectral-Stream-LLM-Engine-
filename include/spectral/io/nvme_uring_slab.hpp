#pragma once
// Spectral-Stream-CPP v12.0 (B-12 Fix): Raw `<linux/io_uring.h>` Batched NVMe Slab Reader + FDIR
// Zero external userspace uring library dependency:
//   - Direct Linux syscalls (`SYS_io_uring_setup`, `SYS_io_uring_enter`, `SYS_io_uring_register`)
//   - True 4096 B-aligned `O_DIRECT` bounce buffers + portable `preadv` fallback (tmpfs/overlayfs safe)
//   - Single-syscall `submit_batch(24)` returning value-type `SlabCompletion` tokens (zero dangling ptrs)
//   - Deterministic `EIO` / partial-read retry-once + FDIR isolation (`FI-09`)

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#include <vector>

#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/syscall.h>
#endif

#include "../aligned_arena.hpp"

namespace spectral::io {

struct PrefetchTicket {
    uint64_t row_id = 0;
    uint64_t file_offset = 0;
    size_t length = 0;
    uint8_t* dst = nullptr;
    bool completed = false;
};

struct SlabBatchReq {
    uint64_t row_id = 0;
    uint64_t file_offset = 0;
    size_t   length = 0;
    uint8_t* dst = nullptr;
    uint64_t user_tag = 0;
};

struct SlabCompletion {
    uint64_t row_id = 0;
    uint64_t user_tag = 0;
    ssize_t  bytes_read = 0;
    int      err_no = 0;
    bool     ok = false;
    bool     retried = false;
    bool     fdir_isolated = false;
};

class NvmeUringSlab {
public:
    static constexpr size_t kPageAlign       = 4096u;
    static constexpr size_t kMaxBatchSize    = 24u;
    static constexpr size_t kBounceBytes     = 8192u; // Covers 2x 4KB sectors for unaligned 264B/513B reads
    static constexpr size_t kBouncePoolBytes = kMaxBatchSize * kBounceBytes;
    static_assert((kBounceBytes % kPageAlign) == 0u, "kBounceBytes must be 4096-byte page aligned");

    // Allocate a 4096-byte page-aligned slab buffer with MADV_HUGEPAGE hint for direct NVMe / RAM tiering.
    static void* alloc_slab_buffer(size_t bytes) {
        if (bytes == 0u) return nullptr;
        const size_t aligned_bytes = (bytes + kPageAlign - 1u) & ~(kPageAlign - 1u);
        void* ptr = aligned_alloc_bytes(aligned_bytes, kPageAlign, true);
        if (ptr) {
            advise_hugepages(ptr, aligned_bytes);
        }
        return ptr;
    }

    static void free_slab_buffer(void* ptr) noexcept {
        aligned_free_bytes(ptr);
    }

    explicit NvmeUringSlab(const std::string& path = "", bool use_sqpoll = false, unsigned queue_depth = 64)
        : path_(path),
          use_sqpoll_(use_sqpoll),
          queue_depth_(std::max<unsigned>(queue_depth, 32u))
    {
        bounce_pool_ = static_cast<uint8_t*>(aligned_alloc_bytes(kBouncePoolBytes, kPageAlign, true));
        hugepage_hint_applied_ = advise_hugepages(bounce_pool_, kBouncePoolBytes);
        std::memset(bounce_pool_, 0, kBouncePoolBytes);
        for (size_t i = 0; i < kMaxBatchSize; ++i) {
            bounce_bufs_[i] = bounce_pool_ + i * kBounceBytes;
        }

        if (!path_.empty()) {
            const int flags = O_RDONLY;
#ifdef O_DIRECT
            fd_ = ::open(path_.c_str(), flags | O_DIRECT);
            if (fd_ >= 0) {
                o_direct_ = true;
                buffered_fd_ = ::open(path_.c_str(), flags);
            } else {
                fd_ = ::open(path_.c_str(), flags);
            }
#else
            fd_ = ::open(path_.c_str(), flags);
#endif
            if (fd_ >= 0) {
                struct stat st{};
                if (::fstat(fd_, &st) == 0 && st.st_size >= 0) {
                    file_size_ = static_cast<uint64_t>(st.st_size);
                }
            }
        }

#if defined(__linux__) && defined(SYS_io_uring_setup) && defined(SYS_io_uring_enter)
        if (fd_ >= 0) {
            init_raw_io_uring();
        }
#endif
    }

    ~NvmeUringSlab() {
#if defined(__linux__)
        cleanup_raw_io_uring();
#endif
        if (buffered_fd_ >= 0) ::close(buffered_fd_);
        if (fd_ >= 0) ::close(fd_);
        for (size_t i = 0; i < kMaxBatchSize; ++i) {
            bounce_bufs_[i] = nullptr;
        }
        aligned_free_bytes(bounce_pool_);
        bounce_pool_ = nullptr;
    }

    NvmeUringSlab(const NvmeUringSlab&) = delete;
    NvmeUringSlab& operator=(const NvmeUringSlab&) = delete;

    bool is_open() const noexcept { return fd_ >= 0; }
    bool is_uring_active() const noexcept { return uring_ready_; }
    bool is_o_direct() const noexcept { return o_direct_; }
    bool hugepage_hint_applied() const noexcept { return hugepage_hint_applied_; }
    bool bounce_buffers_page_aligned() const noexcept {
        if (!bounce_pool_ || (reinterpret_cast<uintptr_t>(bounce_pool_) & (kPageAlign - 1u)) != 0u) return false;
        for (size_t i = 0; i < kMaxBatchSize; ++i) {
            if (!bounce_bufs_[i] || (reinterpret_cast<uintptr_t>(bounce_bufs_[i]) & (kPageAlign - 1u)) != 0u) {
                return false;
            }
        }
        return true;
    }
    uint64_t file_size() const noexcept { return file_size_; }
    uint64_t completed_reads() const noexcept { return completed_; }
    uint64_t retry_count() const noexcept { return retry_count_; }
    uint64_t fdir_fault_count() const noexcept { return fdir_fault_count_; }
    bool is_row_isolated(uint64_t row_id) const noexcept {
        for (uint64_t id : isolated_rows_) {
            if (id == row_id) return true;
        }
        return false;
    }

    // Fault-injection hook for SWE-193 FI-09 verification (EIO & partial-read retry/FDIR)
    struct FaultSpec {
        uint64_t row_id = 0;
        int      err_no = EIO;
        size_t   partial_bytes = 0; // If > 0 and err_no == 0: simulate short read on first attempt
        uint32_t remaining_hits = 1; // 1 => transient (recovers on retry); >= 2 => persistent (FDIR isolate)
    };

    void inject_fault(uint64_t row_id, int err_no, size_t partial_bytes = 0, uint32_t hits = 1) {
        injected_faults_.push_back(FaultSpec{row_id, err_no, partial_bytes, hits});
    }

    void clear_faults() noexcept { injected_faults_.clear(); }

    // Value-type batched submission (up to 24 requests in a single SYS_io_uring_enter!)
    size_t submit_batch(const SlabBatchReq* reqs, size_t count, SlabCompletion* out_completions) {
        if (!reqs || !out_completions || count == 0 || fd_ < 0) return 0;

        size_t done_total = 0;
        for (size_t base = 0; base < count; base += kMaxBatchSize) {
            const size_t chunk = std::min<size_t>(kMaxBatchSize, count - base);
            done_total += submit_batch_chunk(reqs + base, chunk, out_completions + base);
        }
        return done_total;
    }

    std::vector<SlabCompletion> submit_batch(const std::vector<SlabBatchReq>& reqs) {
        std::vector<SlabCompletion> out(reqs.size());
        if (!reqs.empty()) {
            submit_batch(reqs.data(), reqs.size(), out.data());
        }
        return out;
    }

    // Backward-compatible single-ticket prefetch (Test 34 & Test 87)
    bool submit_prefetch(PrefetchTicket& ticket) {
        if (fd_ < 0 || !ticket.dst || ticket.length == 0) return false;
        pending_tickets_.push_back(&ticket);
        return true;
    }

    size_t poll_completions() {
        if (pending_tickets_.empty()) return 0;
        size_t reaped = 0;
        std::array<SlabBatchReq, kMaxBatchSize> reqs{};
        std::array<SlabCompletion, kMaxBatchSize> comps{};

        for (size_t base = 0; base < pending_tickets_.size(); base += kMaxBatchSize) {
            const size_t chunk = std::min<size_t>(kMaxBatchSize, pending_tickets_.size() - base);
            for (size_t i = 0; i < chunk; ++i) {
                PrefetchTicket* tk = pending_tickets_[base + i];
                reqs[i] = SlabBatchReq{tk->row_id, tk->file_offset, tk->length, tk->dst, static_cast<uint64_t>(i)};
            }
            submit_batch_chunk(reqs.data(), chunk, comps.data());
            for (size_t i = 0; i < chunk; ++i) {
                pending_tickets_[base + i]->completed = comps[i].ok;
                if (comps[i].ok) ++reaped;
            }
        }
        pending_tickets_.clear();
        return reaped;
    }

private:
    struct BouncePlan {
        int      use_fd = -1;
        uint64_t read_off = 0;
        size_t   read_len = 0;
        size_t   head_pad = 0;
        uint8_t* read_dst = nullptr;
        bool     uses_bounce = false;
    };

    static inline bool is_4k_aligned(const void* ptr, uint64_t off, size_t len) noexcept {
        return ((reinterpret_cast<uintptr_t>(ptr) & (kPageAlign - 1u)) == 0u) &&
               ((off & (kPageAlign - 1u)) == 0u) &&
               ((len & (kPageAlign - 1u)) == 0u);
    }

    BouncePlan make_plan(const SlabBatchReq& req, size_t slot_idx) const noexcept {
        BouncePlan p{};
        if (o_direct_ && is_4k_aligned(req.dst, req.file_offset, req.length)) {
            p.use_fd = fd_;
            p.read_off = req.file_offset;
            p.read_len = req.length;
            p.read_dst = req.dst;
            p.uses_bounce = false;
            return p;
        }
        if (o_direct_ && bounce_bufs_[slot_idx] != nullptr) {
            const uint64_t aligned_off = req.file_offset & ~uint64_t(kPageAlign - 1u);
            const size_t head_pad = static_cast<size_t>(req.file_offset - aligned_off);
            const size_t aligned_len = (head_pad + req.length + kPageAlign - 1u) & ~(kPageAlign - 1u);
            if (aligned_len <= kBounceBytes) {
                p.use_fd = fd_;
                p.read_off = aligned_off;
                p.read_len = aligned_len;
                p.head_pad = head_pad;
                p.read_dst = bounce_bufs_[slot_idx];
                p.uses_bounce = true;
                return p;
            }
        }
        p.use_fd = (buffered_fd_ >= 0) ? buffered_fd_ : fd_;
        p.read_off = req.file_offset;
        p.read_len = req.length;
        p.read_dst = req.dst;
        p.uses_bounce = false;
        return p;
    }

    bool consume_fault(uint64_t row_id, int& out_err, size_t& out_partial) noexcept {
        for (auto it = injected_faults_.begin(); it != injected_faults_.end(); ++it) {
            if (it->row_id == row_id && it->remaining_hits > 0u) {
                out_err = it->err_no;
                out_partial = it->partial_bytes;
                --it->remaining_hits;
                if (it->remaining_hits == 0u) injected_faults_.erase(it);
                return true;
            }
        }
        return false;
    }

    // Linux VFS/io_uring safe single-transfer ceiling (2 GiB - 4 KiB, 4KB-aligned, <= UINT32_MAX)
    static constexpr size_t kMaxSingleReadChunk = 0x7FFFF000u;

    // Portable 4KB-aligned / buffered preadv helper (handles >2 GiB / >4 GiB chunking & partial reads!)
    ssize_t preadv_exact(int use_fd, uint8_t* dst, size_t len, uint64_t off, int& err_out) noexcept {
        size_t got = 0;
        err_out = 0;
        while (got < len) {
            const size_t step = std::min<size_t>(len - got, kMaxSingleReadChunk);
            struct iovec iov{dst + got, step};
            const ssize_t n = ::preadv(use_fd, &iov, 1, static_cast<off_t>(off + got));
            if (n > 0) {
                got += static_cast<size_t>(n);
                continue;
            }
            if (n == 0) break; // EOF
            if (errno == EINTR) continue;
            err_out = errno;
            return -1;
        }
        return static_cast<ssize_t>(got);
    }

    void finalize_copy(const SlabBatchReq& req, const BouncePlan& plan, ssize_t raw_res,
                       SlabCompletion& comp) noexcept {
        if (plan.uses_bounce) {
            const ssize_t avail = raw_res - static_cast<ssize_t>(plan.head_pad);
            const size_t copy_n = (avail > 0)
                ? std::min<size_t>(req.length, static_cast<size_t>(avail))
                : 0u;
            if (copy_n > 0) {
                std::memcpy(req.dst, plan.read_dst + plan.head_pad, copy_n);
            }
            if (copy_n < req.length) {
                std::memset(req.dst + copy_n, 0, req.length - copy_n);
            }
            comp.bytes_read = static_cast<ssize_t>(copy_n);
            comp.ok = (copy_n > 0 || req.length == 0);
        } else {
            const size_t copy_n = (raw_res > 0)
                ? std::min<size_t>(req.length, static_cast<size_t>(raw_res))
                : 0u;
            if (copy_n < req.length) {
                std::memset(req.dst + copy_n, 0, req.length - copy_n);
            }
            comp.bytes_read = static_cast<ssize_t>(copy_n);
            comp.ok = (req.length == 0u) ||
                      (copy_n == req.length) ||
                      (copy_n > 0u && file_size_ > 0u && req.file_offset + copy_n >= file_size_);
        }
    }

    size_t submit_batch_chunk(const SlabBatchReq* reqs, size_t chunk, SlabCompletion* out) {
        std::array<BouncePlan, kMaxBatchSize> plans{};
        std::array<ssize_t, kMaxBatchSize> raw_res{};
        std::array<int, kMaxBatchSize> raw_err{};

        for (size_t i = 0; i < chunk; ++i) {
            out[i] = SlabCompletion{};
            out[i].row_id = reqs[i].row_id;
            out[i].user_tag = reqs[i].user_tag;
            plans[i] = make_plan(reqs[i], i);
            raw_res[i] = -1;
            raw_err[i] = 0;
        }

        bool used_uring = false;
#if defined(__linux__) && defined(SYS_io_uring_enter)
        if (uring_ready_) {
            used_uring = execute_uring_chunk(reqs, plans.data(), chunk, raw_res.data(), raw_err.data());
        }
#endif
        if (!used_uring) {
            for (size_t i = 0; i < chunk; ++i) {
                if (!reqs[i].dst || reqs[i].length == 0) {
                    raw_res[i] = 0;
                    continue;
                }
                int err = 0;
                ssize_t n = preadv_exact(plans[i].use_fd, plans[i].read_dst, plans[i].read_len, plans[i].read_off, err);
                if (n < 0 && (err == EINVAL || err == EOPNOTSUPP) && plans[i].use_fd == fd_ && buffered_fd_ >= 0) {
                    // Filesystem does not support O_DIRECT (e.g. tmpfs/overlayfs): switch plan to buffered preadv
                    o_direct_ = false;
                    plans[i].use_fd = buffered_fd_;
                    plans[i].read_off = reqs[i].file_offset;
                    plans[i].read_len = reqs[i].length;
                    plans[i].head_pad = 0;
                    plans[i].read_dst = reqs[i].dst;
                    plans[i].uses_bounce = false;
                    n = preadv_exact(plans[i].use_fd, plans[i].read_dst, plans[i].read_len, plans[i].read_off, err);
                }
                raw_res[i] = n;
                raw_err[i] = err;
            }
        }

        // Apply fault-injection & EIO / partial-read retry-once + FDIR isolation (FI-09)
        size_t ok_count = 0;
        for (size_t i = 0; i < chunk; ++i) {
            if (!reqs[i].dst || reqs[i].length == 0) {
                out[i].ok = false;
                out[i].err_no = EINVAL;
                continue;
            }

            // O_DIRECT filesystem rejection under io_uring (EINVAL/EOPNOTSUPP -> buffered fallback)
            if (raw_res[i] < 0 && (raw_err[i] == EINVAL || raw_err[i] == EOPNOTSUPP) && buffered_fd_ >= 0) {
                o_direct_ = false;
                plans[i].use_fd = buffered_fd_;
                plans[i].read_off = reqs[i].file_offset;
                plans[i].read_len = reqs[i].length;
                plans[i].head_pad = 0;
                plans[i].read_dst = reqs[i].dst;
                plans[i].uses_bounce = false;
                raw_res[i] = preadv_exact(plans[i].use_fd, plans[i].read_dst, plans[i].read_len, plans[i].read_off, raw_err[i]);
            }

            int inj_err = 0;
            size_t inj_partial = 0;
            if (consume_fault(reqs[i].row_id, inj_err, inj_partial)) {
                if (inj_err != 0) {
                    raw_res[i] = -1;
                    raw_err[i] = inj_err;
                } else if (inj_partial > 0 && inj_partial < plans[i].read_len) {
                    raw_res[i] = static_cast<ssize_t>(inj_partial);
                    raw_err[i] = 0;
                }
            }

            const bool is_eof_ok = (raw_res[i] >= 0) &&
                (static_cast<size_t>(raw_res[i]) >= plans[i].read_len ||
                 (file_size_ > 0 && plans[i].read_off + static_cast<uint64_t>(raw_res[i]) >= file_size_));

            if (raw_res[i] < 0 || !is_eof_ok) {
                // Retry ONCE (EIO or partial read continuation)
                out[i].retried = true;
                ++retry_count_;

                int retry_inj_err = 0;
                size_t retry_inj_partial = 0;
                if (consume_fault(reqs[i].row_id, retry_inj_err, retry_inj_partial)) {
                    if (retry_inj_err != 0) {
                        raw_res[i] = -1;
                        raw_err[i] = retry_inj_err;
                    } else {
                        raw_res[i] = static_cast<ssize_t>(retry_inj_partial);
                        raw_err[i] = 0;
                    }
                } else {
                    const size_t start_off = (raw_res[i] > 0 && !plans[i].uses_bounce)
                        ? static_cast<size_t>(raw_res[i])
                        : 0u;
                    const int retry_fd = (buffered_fd_ >= 0 && raw_err[i] == EIO) ? buffered_fd_ : plans[i].use_fd;
                    int rerr = 0;
                    const ssize_t rn = preadv_exact(
                        retry_fd,
                        plans[i].read_dst + start_off,
                        plans[i].read_len - start_off,
                        plans[i].read_off + start_off,
                        rerr);
                    if (rn >= 0) {
                        raw_res[i] = static_cast<ssize_t>(start_off) + rn;
                        raw_err[i] = 0;
                    } else {
                        raw_res[i] = -1;
                        raw_err[i] = rerr;
                    }
                }
            }

            if (raw_res[i] < 0) {
                out[i].ok = false;
                out[i].err_no = raw_err[i] ? raw_err[i] : EIO;
                out[i].bytes_read = 0;
                out[i].fdir_isolated = true;
                ++fdir_fault_count_;
                isolated_rows_.push_back(reqs[i].row_id);
                std::memset(reqs[i].dst, 0, reqs[i].length);
                continue;
            }

            finalize_copy(reqs[i], plans[i], raw_res[i], out[i]);
            if (out[i].ok) {
                ++completed_;
                ++ok_count;
            } else {
                out[i].err_no = out[i].err_no ? out[i].err_no : EIO;
                out[i].fdir_isolated = true;
                ++fdir_fault_count_;
                isolated_rows_.push_back(reqs[i].row_id);
            }
        }
        return ok_count;
    }

#if defined(__linux__)
    static inline int sys_io_uring_setup(unsigned entries, struct io_uring_params* p) noexcept {
        return static_cast<int>(::syscall(SYS_io_uring_setup, entries, p));
    }
    static inline int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) noexcept {
        return static_cast<int>(::syscall(SYS_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0));
    }
    static inline int sys_io_uring_register(int fd, unsigned opcode, const void* arg, unsigned nr_args) noexcept {
        return static_cast<int>(::syscall(SYS_io_uring_register, fd, opcode, arg, nr_args));
    }

    void init_raw_io_uring() noexcept {
        struct io_uring_params params{};
        if (use_sqpoll_) {
            params.flags = IORING_SETUP_SQPOLL;
            params.sq_thread_idle = 2000;
        }
        ring_fd_ = sys_io_uring_setup(queue_depth_, &params);
        if (ring_fd_ < 0 && use_sqpoll_) {
            std::memset(&params, 0, sizeof(params));
            ring_fd_ = sys_io_uring_setup(queue_depth_, &params);
        }
        if (ring_fd_ < 0) return;

        sq_ring_sz_ = params.sq_off.array + params.sq_entries * sizeof(uint32_t);
        cq_ring_sz_ = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);
        single_mmap_ = (params.features & IORING_FEAT_SINGLE_MMAP) != 0u;
        if (single_mmap_) {
            sq_ring_sz_ = cq_ring_sz_ = std::max(sq_ring_sz_, cq_ring_sz_);
        }

        sq_ring_ptr_ = ::mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE,
                              MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
        if (sq_ring_ptr_ == MAP_FAILED) {
            sq_ring_ptr_ = nullptr;
            cleanup_raw_io_uring();
            return;
        }

        if (single_mmap_) {
            cq_ring_ptr_ = sq_ring_ptr_;
        } else {
            cq_ring_ptr_ = ::mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE,
                                  MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
            if (cq_ring_ptr_ == MAP_FAILED) {
                cq_ring_ptr_ = nullptr;
                cleanup_raw_io_uring();
                return;
            }
        }

        sqes_sz_ = params.sq_entries * sizeof(struct io_uring_sqe);
        sqes_ptr_ = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES));
        if (sqes_ptr_ == MAP_FAILED) {
            sqes_ptr_ = nullptr;
            cleanup_raw_io_uring();
            return;
        }

        auto* sq_base = static_cast<uint8_t*>(sq_ring_ptr_);
        auto* cq_base = static_cast<uint8_t*>(cq_ring_ptr_);
        sq_head_  = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.head);
        sq_tail_  = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.tail);
        sq_mask_  = *reinterpret_cast<uint32_t*>(sq_base + params.sq_off.ring_mask);
        sq_flags_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.flags);
        sq_array_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.array);

        cq_head_ = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.head);
        cq_tail_ = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.tail);
        cq_mask_ = *reinterpret_cast<uint32_t*>(cq_base + params.cq_off.ring_mask);
        cqes_    = reinterpret_cast<struct io_uring_cqe*>(cq_base + params.cq_off.cqes);

        // Register bounce buffers & slab fd via SYS_io_uring_register (best-effort)
        std::array<struct iovec, kMaxBatchSize> iovs{};
        for (size_t i = 0; i < kMaxBatchSize; ++i) {
            iovs[i].iov_base = bounce_bufs_[i];
            iovs[i].iov_len = kBounceBytes;
        }
        if (sys_io_uring_register(ring_fd_, IORING_REGISTER_BUFFERS, iovs.data(), static_cast<unsigned>(kMaxBatchSize)) == 0) {
            buffers_registered_ = true;
        }
        if (fd_ >= 0) {
            const int32_t reg_fd = fd_;
            if (sys_io_uring_register(ring_fd_, IORING_REGISTER_FILES, &reg_fd, 1u) == 0) {
                files_registered_ = true;
            }
        }
        uring_ready_ = true;
    }

    void cleanup_raw_io_uring() noexcept {
        if (ring_fd_ >= 0) {
            if (buffers_registered_) {
                (void)sys_io_uring_register(ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0);
                buffers_registered_ = false;
            }
            if (files_registered_) {
                (void)sys_io_uring_register(ring_fd_, IORING_UNREGISTER_FILES, nullptr, 0);
                files_registered_ = false;
            }
        }
        if (sqes_ptr_) {
            ::munmap(sqes_ptr_, sqes_sz_);
            sqes_ptr_ = nullptr;
        }
        if (cq_ring_ptr_ && cq_ring_ptr_ != sq_ring_ptr_) {
            ::munmap(cq_ring_ptr_, cq_ring_sz_);
        }
        cq_ring_ptr_ = nullptr;
        if (sq_ring_ptr_) {
            ::munmap(sq_ring_ptr_, sq_ring_sz_);
            sq_ring_ptr_ = nullptr;
        }
        if (ring_fd_ >= 0) {
            ::close(ring_fd_);
            ring_fd_ = -1;
        }
        uring_ready_ = false;
    }

    // Chunked io_uring read for transfers exceeding kMaxSingleReadChunk (0x7FFFF000u)
    // to prevent 32-bit sqe->len truncation on >4 GiB slab reads.
    bool execute_uring_oversized_plan(
        const BouncePlan& plan,
        size_t slot_idx,
        ssize_t& res_out,
        int& err_out) noexcept
    {
        size_t done = 0;
        res_out = 0;
        err_out = 0;
        while (done < plan.read_len) {
            const size_t step = std::min<size_t>(plan.read_len - done, kMaxSingleReadChunk);
            uint32_t tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
            const uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            if (((sq_mask_ + 1u) - (tail - head)) < 1u) return false;

            const uint32_t idx = tail & sq_mask_;
            struct io_uring_sqe* sqe = &sqes_ptr_[idx];
            std::memset(sqe, 0, sizeof(*sqe));
            if (plan.uses_bounce && buffers_registered_) {
                sqe->opcode = IORING_OP_READ_FIXED;
                sqe->buf_index = static_cast<uint16_t>(slot_idx);
            } else {
                sqe->opcode = IORING_OP_READ;
            }
            sqe->fd = (files_registered_ && plan.use_fd == fd_) ? 0 : plan.use_fd;
            if (files_registered_ && plan.use_fd == fd_) sqe->flags |= IOSQE_FIXED_FILE;
            sqe->addr = reinterpret_cast<uint64_t>(plan.read_dst + done);
            sqe->len  = static_cast<uint32_t>(step);
            sqe->off  = plan.read_off + static_cast<uint64_t>(done);
            sqe->user_data = static_cast<uint64_t>(slot_idx);
            sq_array_[idx] = idx;
            __atomic_store_n(sq_tail_, tail + 1u, __ATOMIC_RELEASE);

            unsigned enter_flags = IORING_ENTER_GETEVENTS;
            if (use_sqpoll_ && (__atomic_load_n(sq_flags_, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP)) {
                enter_flags |= IORING_ENTER_SQ_WAKEUP;
            }
            int ret = 0;
            do {
                ret = sys_io_uring_enter(ring_fd_, 1u, 1u, enter_flags);
            } while (ret < 0 && errno == EINTR);
            if (ret < 0) return false;

            uint32_t c_head = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
            while (c_head == __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE)) {
                int w = sys_io_uring_enter(ring_fd_, 0u, 1u, IORING_ENTER_GETEVENTS);
                if (w < 0 && errno != EINTR) return false;
            }
            const struct io_uring_cqe* cqe = &cqes_[c_head & cq_mask_];
            const int32_t cqe_res = cqe->res;
            __atomic_store_n(cq_head_, c_head + 1u, __ATOMIC_RELEASE);

            if (cqe_res < 0) {
                res_out = -1;
                err_out = -cqe_res;
                return true;
            }
            if (cqe_res == 0) break; // EOF
            done += static_cast<size_t>(cqe_res);
            if (static_cast<size_t>(cqe_res) < step) break; // Short read
        }
        res_out = static_cast<ssize_t>(done);
        err_out = 0;
        return true;
    }

    bool execute_uring_chunk(
        const SlabBatchReq* reqs,
        const BouncePlan* plans,
        size_t chunk,
        ssize_t* raw_res,
        int* raw_err) noexcept
    {
        // If any request exceeds kMaxSingleReadChunk (0x7FFFF000u), process requests
        // via chunked io_uring submissions so sqe->len never truncates >4 GiB sizes.
        bool has_oversized = false;
        for (size_t i = 0; i < chunk; ++i) {
            if (reqs[i].dst && reqs[i].length > 0 && plans[i].read_len > kMaxSingleReadChunk) {
                has_oversized = true;
                break;
            }
        }
        if (has_oversized) {
            for (size_t i = 0; i < chunk; ++i) {
                if (!reqs[i].dst || reqs[i].length == 0) {
                    raw_res[i] = 0;
                    raw_err[i] = 0;
                    continue;
                }
                if (!execute_uring_oversized_plan(plans[i], i, raw_res[i], raw_err[i])) {
                    return false;
                }
            }
            return true;
        }

        uint32_t tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
        const uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        const uint32_t free_slots = (sq_mask_ + 1u) - (tail - head);
        if (free_slots < chunk) return false;

        for (size_t i = 0; i < chunk; ++i) {
            const uint32_t idx = tail & sq_mask_;
            struct io_uring_sqe* sqe = &sqes_ptr_[idx];
            std::memset(sqe, 0, sizeof(*sqe));
            if (!reqs[i].dst || reqs[i].length == 0) {
                sqe->opcode = IORING_OP_NOP;
            } else if (plans[i].uses_bounce && buffers_registered_) {
                sqe->opcode = IORING_OP_READ_FIXED;
                sqe->buf_index = static_cast<uint16_t>(i);
                sqe->fd = (files_registered_ && plans[i].use_fd == fd_) ? 0 : plans[i].use_fd;
                if (files_registered_ && plans[i].use_fd == fd_) sqe->flags |= IOSQE_FIXED_FILE;
                sqe->addr = reinterpret_cast<uint64_t>(plans[i].read_dst);
                sqe->len = static_cast<uint32_t>(plans[i].read_len);
                sqe->off = plans[i].read_off;
            } else {
                sqe->opcode = IORING_OP_READ;
                sqe->fd = (files_registered_ && plans[i].use_fd == fd_) ? 0 : plans[i].use_fd;
                if (files_registered_ && plans[i].use_fd == fd_) sqe->flags |= IOSQE_FIXED_FILE;
                sqe->addr = reinterpret_cast<uint64_t>(plans[i].read_dst);
                sqe->len = static_cast<uint32_t>(plans[i].read_len);
                sqe->off = plans[i].read_off;
            }
            sqe->user_data = static_cast<uint64_t>(i);
            sq_array_[idx] = idx;
            ++tail;
        }
        __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);

        unsigned enter_flags = IORING_ENTER_GETEVENTS;
        if (use_sqpoll_ && (__atomic_load_n(sq_flags_, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP)) {
            enter_flags |= IORING_ENTER_SQ_WAKEUP;
        }

        // Submit ALL `chunk` requests in ONE syscall and wait for `chunk` completions
        int ret = 0;
        do {
            ret = sys_io_uring_enter(ring_fd_, static_cast<unsigned>(chunk), static_cast<unsigned>(chunk), enter_flags);
        } while (ret < 0 && errno == EINTR);
        if (ret < 0) return false;

        size_t reaped = 0;
        uint32_t c_head = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
        while (reaped < chunk) {
            const uint32_t c_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            if (c_head == c_tail) {
                int w = sys_io_uring_enter(ring_fd_, 0, static_cast<unsigned>(chunk - reaped), IORING_ENTER_GETEVENTS);
                if (w < 0 && errno != EINTR) break;
                continue;
            }
            while (c_head != c_tail && reaped < chunk) {
                const struct io_uring_cqe* cqe = &cqes_[c_head & cq_mask_];
                const uint64_t slot = cqe->user_data;
                if (slot < chunk) {
                    if (cqe->res >= 0) {
                        raw_res[slot] = static_cast<ssize_t>(cqe->res);
                        raw_err[slot] = 0;
                    } else {
                        raw_res[slot] = -1;
                        raw_err[slot] = -cqe->res;
                    }
                }
                ++c_head;
                ++reaped;
            }
            __atomic_store_n(cq_head_, c_head, __ATOMIC_RELEASE);
        }
        return reaped == chunk;
    }
#endif

    std::string path_;
    bool use_sqpoll_ = false;
    unsigned queue_depth_ = 64;
    int fd_ = -1;
    int buffered_fd_ = -1;
    uint64_t file_size_ = 0;
    bool o_direct_ = false;
    bool uring_ready_ = false;
    uint64_t completed_ = 0;
    uint64_t retry_count_ = 0;
    uint64_t fdir_fault_count_ = 0;

    uint8_t* bounce_pool_ = nullptr;
    bool hugepage_hint_applied_ = false;
    std::array<uint8_t*, kMaxBatchSize> bounce_bufs_{};
    std::vector<PrefetchTicket*> pending_tickets_;
    std::vector<FaultSpec> injected_faults_;
    std::vector<uint64_t> isolated_rows_;

#if defined(__linux__)
    int ring_fd_ = -1;
    bool single_mmap_ = false;
    bool buffers_registered_ = false;
    bool files_registered_ = false;
    void* sq_ring_ptr_ = nullptr;
    void* cq_ring_ptr_ = nullptr;
    struct io_uring_sqe* sqes_ptr_ = nullptr;
    size_t sq_ring_sz_ = 0;
    size_t cq_ring_sz_ = 0;
    size_t sqes_sz_ = 0;
    uint32_t* sq_head_ = nullptr;
    uint32_t* sq_tail_ = nullptr;
    uint32_t  sq_mask_ = 0;
    uint32_t* sq_flags_ = nullptr;
    uint32_t* sq_array_ = nullptr;
    uint32_t* cq_head_ = nullptr;
    uint32_t* cq_tail_ = nullptr;
    uint32_t  cq_mask_ = 0;
    struct io_uring_cqe* cqes_ = nullptr;
#endif
};

} // namespace spectral::io
