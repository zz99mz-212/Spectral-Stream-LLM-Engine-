#pragma once
// Spectral-Stream-CPP — Dynamic Hardware Topology & Cache-Aware Auto-Tuner
// Pure C++20, zero Python, zero external dependencies, zero warnings under -Wall -Wextra -Wpedantic -Werror.
// Probes Linux sysfs/procfs/drm topology with deterministic safe fallbacks and pure synthetic-testable
// tuning derivation (L1d/L2/L3 CCX, RAM, GPU VRAM, ISA feature flags).

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>

namespace spectral {

struct DerivedTuningProfile {
    uint32_t avx2_gemv_tile_rows         = 64u;
    uint32_t l2_panel_cols               = 1024u;
    uint32_t baker_stream_rows           = 4096u;
    uint64_t engram_dram_budget_bytes    = 0ULL;
    uint32_t loop_recommended_max_passes = 3u;
    uint32_t loop_recommended_branches   = 4u;
    uint32_t vram_safe_cap_mib           = 7500u;
    uint64_t l3_per_ccx_bytes_ref        = 8ULL * 1024ULL * 1024ULL;

    // Computes max rank r (clamped to [16u, 256u], rounded down to multiple of 8)
    // so that 3 * r * hidden_dim * 2 bytes fits within 50% of l3_per_ccx_bytes_ref.
    uint32_t loop_l3_max_rank(uint32_t hidden_dim) const noexcept {
        if (hidden_dim == 0u) return 16u;
        const uint64_t budget_bytes = l3_per_ccx_bytes_ref / 2ULL;
        const uint64_t bytes_per_rank = 6ULL * static_cast<uint64_t>(hidden_dim);
        const uint64_t raw_rank = budget_bytes / bytes_per_rank;
        const uint32_t clamped = static_cast<uint32_t>(std::clamp<uint64_t>(raw_rank, 16ULL, 256ULL));
        return (clamped / 8u) * 8u;
    }
};

namespace hw_detail {

inline std::string trim_copy(const std::string& s) {
    size_t b = 0u;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b])) != 0) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1u])) != 0) --e;
    return s.substr(b, e - b);
}

inline bool read_first_line(const std::string& path, std::string& out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    if (!std::getline(ifs, out)) return false;
    out = trim_copy(out);
    return !out.empty();
}

inline uint64_t parse_size_bytes(const std::string& raw) noexcept {
    if (raw.empty()) return 0ULL;
    size_t idx = 0u;
    uint64_t val = 0ULL;
    while (idx < raw.size() && std::isdigit(static_cast<unsigned char>(raw[idx])) != 0) {
        val = val * 10ULL + static_cast<uint64_t>(raw[idx] - '0');
        ++idx;
    }
    if (idx == 0u) return 0ULL;
    while (idx < raw.size() && std::isspace(static_cast<unsigned char>(raw[idx])) != 0) ++idx;
    if (idx < raw.size()) {
        const char u = static_cast<char>(std::toupper(static_cast<unsigned char>(raw[idx])));
        if (u == 'K') return val * 1024ULL;
        if (u == 'M') return val * 1024ULL * 1024ULL;
        if (u == 'G') return val * 1024ULL * 1024ULL * 1024ULL;
    }
    return val;
}

inline uint32_t count_cpu_list(const std::string& list_str) noexcept {
    if (list_str.empty()) return 0u;
    uint32_t total = 0u;
    size_t pos = 0u;
    while (pos < list_str.size()) {
        size_t comma = list_str.find(',', pos);
        if (comma == std::string::npos) comma = list_str.size();
        const std::string tok = list_str.substr(pos, comma - pos);
        const size_t dash = tok.find('-');
        if (dash == std::string::npos) {
            if (!tok.empty() && std::isdigit(static_cast<unsigned char>(tok[0])) != 0) {
                ++total;
            }
        } else {
            const uint64_t lo = parse_size_bytes(tok.substr(0u, dash));
            const uint64_t hi = parse_size_bytes(tok.substr(dash + 1u));
            if (hi >= lo) {
                total += static_cast<uint32_t>(hi - lo + 1ULL);
            }
        }
        pos = (comma < list_str.size()) ? (comma + 1u) : list_str.size();
    }
    return total;
}

} // namespace hw_detail

struct HardwareTopology {
    std::string cpu_brand            = "Unknown CPU";
    uint32_t    physical_cores       = 4u;
    uint32_t    logical_threads      = 8u;
    uint32_t    ccx_count            = 1u;
    uint64_t    l1d_bytes            = 32ULL * 1024ULL;
    uint64_t    l2_bytes             = 512ULL * 1024ULL;
    uint64_t    l3_per_ccx_bytes     = 8ULL * 1024ULL * 1024ULL;
    uint64_t    l3_total_bytes       = 8ULL * 1024ULL * 1024ULL;
    uint32_t    cache_line_bytes     = 64u;
    uint64_t    ram_total_bytes      = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    uint64_t    ram_available_bytes  = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    uint64_t    gpu_vram_bytes       = 0ULL;
    uint32_t    gpu_mall_mib         = 32u;
    bool        has_avx2             = false;
    bool        has_fma              = false;
    bool        has_bmi2             = false;
    bool        has_f16c             = false;
    bool        has_avx512f          = false;
    bool        is_hypervisor        = false;
    bool        sysfs_cache_detected = false;
    bool        drm_vram_detected    = false;

    static HardwareTopology detect() {
        HardwareTopology t{};

        const unsigned hw_conc = std::thread::hardware_concurrency();
        t.logical_threads = (hw_conc > 0u) ? static_cast<uint32_t>(hw_conc) : 1u;
        t.physical_cores  = std::max<uint32_t>(1u, t.logical_threads / 2u);

        // Compile-time ISA baseline (refined by /proc/cpuinfo flags on Linux)
#if defined(__AVX2__)
        t.has_avx2 = true;
#endif
#if defined(__FMA__)
        t.has_fma = true;
#endif
#if defined(__BMI2__)
        t.has_bmi2 = true;
#endif
#if defined(__F16C__)
        t.has_f16c = true;
#endif
#if defined(__AVX512F__)
        t.has_avx512f = true;
#endif

#if defined(__linux__)
        // 1. Probe /proc/cpuinfo for brand, physical core topology, and runtime ISA flags
        {
            std::ifstream ifs("/proc/cpuinfo");
            if (ifs.is_open()) {
                std::string line;
                bool brand_set = false;
                bool flags_set = false;
                uint32_t reported_cpu_cores = 0u;
                int cur_phys_id = -1;
                int cur_core_id = -1;
                std::unordered_set<uint64_t> unique_cores;

                auto flush_core = [&]() {
                    if (cur_phys_id >= 0 && cur_core_id >= 0) {
                        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(cur_phys_id)) << 32u) |
                                             static_cast<uint64_t>(static_cast<uint32_t>(cur_core_id));
                        unique_cores.insert(key);
                    }
                    cur_phys_id = -1;
                    cur_core_id = -1;
                };

                while (std::getline(ifs, line)) {
                    if (line.empty()) {
                        flush_core();
                        continue;
                    }
                    const size_t colon = line.find(':');
                    if (colon == std::string::npos) continue;
                    const std::string key = hw_detail::trim_copy(line.substr(0u, colon));
                    const std::string val = hw_detail::trim_copy(line.substr(colon + 1u));

                    if (!brand_set && key == "model name" && !val.empty()) {
                        t.cpu_brand = val;
                        brand_set = true;
                    } else if (key == "cpu cores" && reported_cpu_cores == 0u) {
                        const uint64_t v = hw_detail::parse_size_bytes(val);
                        if (v > 0ULL && v <= 4096ULL) reported_cpu_cores = static_cast<uint32_t>(v);
                    } else if (key == "physical id") {
                        cur_phys_id = static_cast<int>(hw_detail::parse_size_bytes(val));
                    } else if (key == "core id") {
                        cur_core_id = static_cast<int>(hw_detail::parse_size_bytes(val));
                    } else if (!flags_set && key == "flags") {
                        std::istringstream fss(val);
                        std::string fl;
                        t.has_avx2 = false;
                        t.has_fma = false;
                        t.has_bmi2 = false;
                        t.has_f16c = false;
                        t.has_avx512f = false;
                        t.is_hypervisor = false;
                        while (fss >> fl) {
                            if (fl == "avx2")            t.has_avx2 = true;
                            else if (fl == "fma")        t.has_fma = true;
                            else if (fl == "bmi2")       t.has_bmi2 = true;
                            else if (fl == "f16c")       t.has_f16c = true;
                            else if (fl == "avx512f")    t.has_avx512f = true;
                            else if (fl == "hypervisor") t.is_hypervisor = true;
                        }
                        flags_set = true;
                    }
                }
                flush_core();

                if (!unique_cores.empty()) {
                    t.physical_cores = static_cast<uint32_t>(unique_cores.size());
                } else if (reported_cpu_cores > 0u) {
                    t.physical_cores = reported_cpu_cores;
                }
            }
        }

        // 2. Probe /sys/devices/system/cpu/cpu0/cache/index{0..3}
        {
            uint32_t l3_shared_cpus = 0u;
            bool got_l1d = false, got_l2 = false, got_l3 = false;
            for (uint32_t idx = 0u; idx <= 3u; ++idx) {
                const std::string base = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(idx);
                std::string level_s, type_s, size_s, line_s, shared_s;
                if (!hw_detail::read_first_line(base + "/level", level_s)) continue;
                (void)hw_detail::read_first_line(base + "/type", type_s);
                if (!hw_detail::read_first_line(base + "/size", size_s)) continue;

                const uint64_t lvl = hw_detail::parse_size_bytes(level_s);
                const uint64_t sz  = hw_detail::parse_size_bytes(size_s);
                if (sz == 0ULL) continue;

                if (hw_detail::read_first_line(base + "/coherency_line_size", line_s)) {
                    const uint64_t cl = hw_detail::parse_size_bytes(line_s);
                    if (cl >= 16ULL && cl <= 256ULL) {
                        t.cache_line_bytes = static_cast<uint32_t>(cl);
                    }
                }

                if (lvl == 1ULL && (type_s == "Data" || type_s == "Unified")) {
                    t.l1d_bytes = sz;
                    got_l1d = true;
                } else if (lvl == 2ULL) {
                    t.l2_bytes = sz;
                    got_l2 = true;
                } else if (lvl == 3ULL) {
                    t.l3_per_ccx_bytes = sz;
                    got_l3 = true;
                    if (hw_detail::read_first_line(base + "/shared_cpu_list", shared_s)) {
                        l3_shared_cpus = hw_detail::count_cpu_list(shared_s);
                    }
                }
            }
            if (got_l1d || got_l2 || got_l3) {
                t.sysfs_cache_detected = true;
            }
            if (got_l3 && l3_shared_cpus > 0u) {
                t.ccx_count = std::max<uint32_t>(1u, (t.logical_threads + l3_shared_cpus - 1u) / l3_shared_cpus);
            } else {
                t.ccx_count = 1u;
            }
            t.l3_total_bytes = t.l3_per_ccx_bytes * static_cast<uint64_t>(t.ccx_count);
        }

        // 3. Probe /proc/meminfo
        {
            std::ifstream ifs("/proc/meminfo");
            if (ifs.is_open()) {
                std::string line;
                uint64_t mem_tot_bytes = 0ULL;
                uint64_t mem_avail_bytes = 0ULL;
                while (std::getline(ifs, line)) {
                    if (line.rfind("MemTotal:", 0u) == 0u) {
                        mem_tot_bytes = hw_detail::parse_size_bytes(hw_detail::trim_copy(line.substr(9u)));
                    } else if (line.rfind("MemAvailable:", 0u) == 0u) {
                        mem_avail_bytes = hw_detail::parse_size_bytes(hw_detail::trim_copy(line.substr(13u)));
                    }
                }
                if (mem_tot_bytes > 0ULL) {
                    t.ram_total_bytes = mem_tot_bytes;
                }
                if (mem_avail_bytes > 0ULL) {
                    t.ram_available_bytes = std::min<uint64_t>(t.ram_total_bytes, mem_avail_bytes);
                } else {
                    t.ram_available_bytes = t.ram_total_bytes / 2ULL;
                }
            }
        }

        // 4. Probe /sys/class/drm/card*/device/mem_info_vram_total
        {
            namespace fs = std::filesystem;
            std::error_code ec;
            const fs::path drm_dir("/sys/class/drm");
            if (fs::exists(drm_dir, ec) && fs::is_directory(drm_dir, ec)) {
                uint64_t max_vram = 0ULL;
                for (const auto& entry : fs::directory_iterator(drm_dir, ec)) {
                    if (ec) break;
                    const std::string name = entry.path().filename().string();
                    if (name.rfind("card", 0u) != 0u || name.find('-') != std::string::npos) continue;
                    std::string vram_s;
                    const std::string vram_path = (entry.path() / "device" / "mem_info_vram_total").string();
                    if (hw_detail::read_first_line(vram_path, vram_s)) {
                        const uint64_t v = hw_detail::parse_size_bytes(vram_s);
                        if (v > max_vram) max_vram = v;
                    }
                }
                if (max_vram > 0ULL) {
                    t.gpu_vram_bytes = max_vram;
                    t.drm_vram_detected = true;
                }
            }
        }
#endif

        // Enforce safe non-zero fallbacks
        if (t.physical_cores == 0u)     t.physical_cores = 1u;
        if (t.logical_threads == 0u)    t.logical_threads = t.physical_cores;
        if (t.ccx_count == 0u)          t.ccx_count = 1u;
        if (t.l1d_bytes == 0ULL)        t.l1d_bytes = 32ULL * 1024ULL;
        if (t.l2_bytes == 0ULL)         t.l2_bytes = 512ULL * 1024ULL;
        if (t.l3_per_ccx_bytes == 0ULL) t.l3_per_ccx_bytes = 8ULL * 1024ULL * 1024ULL;
        if (t.l3_total_bytes == 0ULL)   t.l3_total_bytes = t.l3_per_ccx_bytes * static_cast<uint64_t>(t.ccx_count);
        if (t.cache_line_bytes == 0u)   t.cache_line_bytes = 64u;
        if (t.ram_total_bytes == 0ULL)  t.ram_total_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
        if (t.ram_available_bytes == 0ULL || t.ram_available_bytes > t.ram_total_bytes) {
            t.ram_available_bytes = t.ram_total_bytes / 2ULL;
        }
        return t;
    }

    static const HardwareTopology& cached() {
        static const HardwareTopology instance = detect();
        return instance;
    }

    DerivedTuningProfile derive_tuning() const noexcept {
        DerivedTuningProfile p{};

        // 1. AVX2 GEMV tile rows (multiple of 8) from L1d
        const uint64_t l1d_kib = l1d_bytes / 1024ULL;
        const uint64_t tile_clamped = std::clamp<uint64_t>(l1d_kib * 2ULL, 16ULL, 128ULL);
        p.avx2_gemv_tile_rows = static_cast<uint32_t>((tile_clamped / 8ULL) * 8ULL);

        // 2. L2 panel columns (multiple of 64) from L2
        const uint64_t panel_clamped = std::clamp<uint64_t>(l2_bytes / 512ULL, 256ULL, 4096ULL);
        p.l2_panel_cols = static_cast<uint32_t>((panel_clamped / 64ULL) * 64ULL);

        // 3. Baker streaming row chunk height from total RAM
        const uint64_t ram_total_mib = ram_total_bytes / (1024ULL * 1024ULL);
        if (ram_total_mib < 16384ULL) {
            p.baker_stream_rows = 2048u;
        } else if (ram_total_mib < 49152ULL) {
            p.baker_stream_rows = 4096u;
        } else {
            p.baker_stream_rows = 8192u;
        }

        // 4. Engram DRAM budget: min(56 GiB, 65% of safe_pinned_dram_bytes), safe_pinned = 85% of ram_total
        constexpr uint64_t kMaxEngramDramBytes = 56ULL * 1024ULL * 1024ULL * 1024ULL;
        const uint64_t safe_pinned_dram_bytes = (ram_total_bytes / 100ULL) * 85ULL;
        const uint64_t engram_share_bytes = (safe_pinned_dram_bytes / 100ULL) * 65ULL;
        p.engram_dram_budget_bytes = std::min<uint64_t>(kMaxEngramDramBytes, engram_share_bytes);

        // 5. Loop adapter recommended max passes & branches
        const double l3_per_ccx_mib = static_cast<double>(l3_per_ccx_bytes) / (1024.0 * 1024.0);
        if (l3_per_ccx_mib < 6.0) {
            p.loop_recommended_max_passes = 2u;
        } else if (l3_per_ccx_mib < 24.0) {
            p.loop_recommended_max_passes = 3u;
        } else {
            p.loop_recommended_max_passes = 4u;
        }
        p.loop_recommended_branches = (physical_cores < 6u) ? 2u : 4u;

        // 6. Safe VRAM cap in MiB
        if (drm_vram_detected && gpu_vram_bytes > 0ULL) {
            const uint64_t vram_mib = gpu_vram_bytes / (1024ULL * 1024ULL);
            const uint64_t detected_vram_safe_mib = (vram_mib > 512ULL)
                ? (vram_mib - 512ULL)
                : std::max<uint64_t>(256ULL, (vram_mib * 90ULL) / 100ULL);
            p.vram_safe_cap_mib = static_cast<uint32_t>(std::min<uint64_t>(7680ULL, detected_vram_safe_mib));
        } else {
            p.vram_safe_cap_mib = 7500u;
        }

        // 7. Reference L3-per-CCX bytes for loop_l3_max_rank()
        p.l3_per_ccx_bytes_ref = (l3_per_ccx_bytes > 0ULL) ? l3_per_ccx_bytes : (8ULL * 1024ULL * 1024ULL);
        return p;
    }

    std::string summary_line() const {
        std::ostringstream oss;
        const double ram_gib = static_cast<double>(ram_total_bytes) / (1024.0 * 1024.0 * 1024.0);
        const double l3_ccx_mib = static_cast<double>(l3_per_ccx_bytes) / (1024.0 * 1024.0);
        const double l3_tot_mib = static_cast<double>(l3_total_bytes) / (1024.0 * 1024.0);
        oss << cpu_brand
            << " (" << physical_cores << "C/" << logical_threads << "T, " << ccx_count << " CCX)"
            << " | L1d=" << (l1d_bytes / 1024ULL) << "KiB"
            << " L2=" << (l2_bytes / 1024ULL) << "KiB"
            << " L3=" << std::fixed << std::setprecision(1) << l3_ccx_mib << "MiB/CCX (" << l3_tot_mib << "MiB)"
            << " | RAM=" << std::setprecision(1) << ram_gib << "GiB";
        if (drm_vram_detected && gpu_vram_bytes > 0ULL) {
            oss << " | VRAM=" << (gpu_vram_bytes / (1024ULL * 1024ULL)) << "MiB";
        }
        oss << " | ISA=";
        bool any_isa = false;
        auto add_isa = [&](bool flag, const char* name) {
            if (!flag) return;
            if (any_isa) oss << "+";
            oss << name;
            any_isa = true;
        };
        add_isa(has_avx2, "AVX2");
        add_isa(has_fma, "FMA");
        add_isa(has_bmi2, "BMI2");
        add_isa(has_f16c, "F16C");
        add_isa(has_avx512f, "AVX512F");
        if (!any_isa) oss << "SCALAR";
        if (is_hypervisor) oss << " [VM]";
        return oss.str();
    }
};

} // namespace spectral
