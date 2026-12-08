// Spectral-Stream-CPP — Anti-Smokescreen Subprocess End-to-End CLI Pipeline Test
// Pure C++20 (Zero Python). Executes the ACTUAL compiled production binaries as child processes:
//   1. spectral-eval --pentad --kg-gan -> emits SHA-256 certified kg_prior.json v2
//   2. Writes a real multi-role .safetensors shard on disk (norm + dense + MoE)
//   3. spectral-bake --kg-prior <valid> -> bakes real .sstr archive
//   4. spectral-bake --audit <out.sstr> -> verifies CRC32C + Merkle archive integrity
//   5. Tampers 1 digit of target_bpw in kg_prior.json (keeping 64-char hex intact)
//      and invokes spectral-bake --kg-prior <tampered> -> MUST fail closed (exit != 0)!

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

static bool write_mini_safetensors(const std::filesystem::path& path) {
    struct TensorSpec {
        std::string           name;
        std::vector<uint64_t> shape;
        std::vector<float>    data;
    };

    auto make_vals = [](size_t n, uint32_t seed) {
        std::vector<float> v(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            v[i] = (static_cast<float>(s & 0xFFFFu) / 32768.0f - 1.0f) * 0.08f;
        }
        return v;
    };

    std::vector<TensorSpec> specs;
    // Norm [64], Dense attn [64x64], Shared MLP [64x64], 4 Routed MoE experts [32x64]
    specs.push_back({"layers.0.attn_norm.weight", {64}, make_vals(64, 101u)});
    specs.push_back({"layers.0.attn.wq_a.weight", {64, 64}, make_vals(64 * 64, 202u)});
    specs.push_back({"layers.0.attn.wo.weight",   {64, 64}, make_vals(64 * 64, 303u)});
    specs.push_back({"layers.0.ffn.shared_experts.w1.weight", {64, 64}, make_vals(64 * 64, 404u)});
    for (uint32_t e = 0u; e < 4u; ++e) {
        specs.push_back({"layers.0.ffn.experts." + std::to_string(e) + ".w1.weight", {32, 64}, make_vals(32 * 64, 500u + e)});
        specs.push_back({"layers.0.ffn.experts." + std::to_string(e) + ".w3.weight", {32, 64}, make_vals(32 * 64, 600u + e)});
        specs.push_back({"layers.0.ffn.experts." + std::to_string(e) + ".w2.weight", {64, 32}, make_vals(64 * 32, 700u + e)});
    }

    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0u;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& sp = specs[i];
        const uint64_t nbytes = static_cast<uint64_t>(sp.data.size()) * sizeof(float);
        if (i > 0u) hdr << ",";
        hdr << "\"" << sp.name << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t d = 0; d < sp.shape.size(); ++d) {
            if (d > 0u) hdr << ",";
            hdr << sp.shape[d];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + nbytes) << "]}";
        off += nbytes;
    }
    hdr << "}";
    std::string hdr_s = hdr.str();
    while ((hdr_s.size() % 8u) != 0u) hdr_s.push_back(' ');

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    const uint64_t hlen = static_cast<uint64_t>(hdr_s.size());
    ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    ofs.write(hdr_s.data(), static_cast<std::streamsize>(hdr_s.size()));
    for (const auto& sp : specs) {
        ofs.write(reinterpret_cast<const char*>(sp.data.data()),
                  static_cast<std::streamsize>(sp.data.size() * sizeof(float)));
    }
    return ofs.good();
}

static bool write_4layer_safetensors(const std::filesystem::path& path) {
    struct TensorSpec {
        std::string           name;
        std::vector<uint64_t> shape;
        std::vector<float>    data;
    };

    auto make_vals = [](size_t n, uint32_t seed) {
        std::vector<float> v(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            v[i] = (static_cast<float>(s & 0xFFFFu) / 32768.0f - 1.0f) * 0.12f;
        }
        return v;
    };

    std::vector<TensorSpec> specs;
    // 7 layers (0..6) so layer 3 is an interior layer (!is_boundary_layer(3, 7)),
    // and [128x64] = 8192 > 4096 so dense projections are genuinely compressed (not ExactNorm)!
    for (uint32_t l = 0u; l < 7u; ++l) {
        const std::string pfx = "layers." + std::to_string(l) + ".";
        specs.push_back({pfx + "attn_norm.weight", {64}, make_vals(64, 1000u + l * 100u)});
        specs.push_back({pfx + "attn.wq_a.weight", {128, 64}, make_vals(128 * 64, 1100u + l * 100u)});
        specs.push_back({pfx + "attn.wo.weight",   {64, 128}, make_vals(64 * 128, 1200u + l * 100u)});
        specs.push_back({pfx + "ffn.shared_experts.w1.weight", {128, 64}, make_vals(128 * 64, 1300u + l * 100u)});
        for (uint32_t e = 0u; e < 2u; ++e) {
            specs.push_back({pfx + "ffn.experts." + std::to_string(e) + ".w1.weight", {32, 64}, make_vals(32 * 64, 1400u + l * 100u + e)});
            specs.push_back({pfx + "ffn.experts." + std::to_string(e) + ".w3.weight", {32, 64}, make_vals(32 * 64, 1500u + l * 100u + e)});
            specs.push_back({pfx + "ffn.experts." + std::to_string(e) + ".w2.weight", {64, 32}, make_vals(64 * 32, 1600u + l * 100u + e)});
        }
    }

    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0u;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& sp = specs[i];
        const uint64_t nbytes = static_cast<uint64_t>(sp.data.size()) * sizeof(float);
        if (i > 0u) hdr << ",";
        hdr << "\"" << sp.name << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t d = 0; d < sp.shape.size(); ++d) {
            if (d > 0u) hdr << ",";
            hdr << sp.shape[d];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + nbytes) << "]}";
        off += nbytes;
    }
    hdr << "}";
    std::string hdr_s = hdr.str();
    while ((hdr_s.size() % 8u) != 0u) hdr_s.push_back(' ');

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    const uint64_t hlen = static_cast<uint64_t>(hdr_s.size());
    ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    ofs.write(hdr_s.data(), static_cast<std::streamsize>(hdr_s.size()));
    for (const auto& sp : specs) {
        ofs.write(reinterpret_cast<const char*>(sp.data.data()),
                  static_cast<std::streamsize>(sp.data.size() * sizeof(float)));
    }
    return ofs.good();
}

static double extract_json_num(const std::string& js, const std::string& key, double fallback = -1.0) {
    const size_t pos = js.find("\"" + key + "\"");
    if (pos == std::string::npos) return fallback;
    const size_t col = js.find(':', pos);
    if (col == std::string::npos) return fallback;
    try {
        return std::stod(js.substr(col + 1u));
    } catch (...) {
        return fallback;
    }
}

static std::string read_file_str(const std::filesystem::path& p) {
    std::ifstream ifs(p);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static int run_cmd(const std::string& cmd) {
    return std::system(cmd.c_str());
}

} // namespace

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    const std::string build_dir = (argc >= 2) ? argv[1] : "./build";
    const std::string repo_dir  = (argc >= 3) ? argv[2] : ".";

    const fs::path work = "/tmp/spectral_e2e_subprocess_test";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work, ec);

    const std::string eval_bin = (fs::path(build_dir) / "spectral-eval").string();
    const std::string bake_bin = (fs::path(build_dir) / "spectral-bake").string();
    const fs::path kg_prior    = work / "kg_prior.json";
    const fs::path kg_bad      = work / "kg_prior_tampered.json";
    const fs::path pentad_json = work / "pentad.json";
    const fs::path shard_path  = work / "mini_layer0.safetensors";
    const fs::path out_sstr    = work / "mini_out.sstr";
    const fs::path bad_sstr    = work / "mini_bad.sstr";
    const fs::path model_cfg   = fs::path(repo_dir) / "configs/models/deepseek_v41_flash.json";

    // Step 1: Run real spectral-eval --pentad --kg-gan (default 2304 MiB) to emit certified kg_prior.json v2
    double vram_mib_2304 = 0.0;
    {
        const std::string cmd = "\"" + eval_bin + "\" --pentad --kg-gan --repo \"" + repo_dir +
                                "\" --model-config \"" + model_cfg.string() +
                                "\" --vram-budget-mb 2304 --target-ratio 2000.0"
                                " --out-kg-prior \"" + kg_prior.string() +
                                "\" --out-pentad \"" + pentad_json.string() + "\" >/dev/null 2>&1";
        if (run_cmd(cmd) != 0 || !fs::exists(kg_prior, ec) || fs::file_size(kg_prior, ec) < 200u) {
            std::cerr << "[FAIL] Step 1: spectral-eval --pentad --kg-gan (2304 MiB) failed to emit valid kg_prior.json v2\n";
            return 1;
        }
        const std::string js = read_file_str(kg_prior);
        const double b_2304 = extract_json_num(js, "vram_budget_mb", -1.0);
        vram_mib_2304 = extract_json_num(js, "vram_mib", -1.0);
        if (std::abs(b_2304 - 2304.0) > 1e-3 || vram_mib_2304 <= 0.0 || vram_mib_2304 > 2304.5) {
            std::cerr << "[FAIL] Step 1: kg_prior.json vram_budget_mb=" << b_2304
                      << " vram_mib=" << vram_mib_2304 << " out of expected 2304 MiB contract\n";
            return 1;
        }
        std::cout << "  [PASS] Step 1: spectral-eval --pentad --kg-gan (2304 MiB) emitted certified kg_prior.json v2 ("
                  << fs::file_size(kg_prior, ec) << " B, vram_mib=" << vram_mib_2304 << ")\n";

        // Step 1e: Verify live hardware_topology telemetry is present and positive in kg_prior.json v2
        const bool has_hw_block = (js.find("\"hardware_topology\"") != std::string::npos);
        const double hw_l1d_kib = extract_json_num(js, "l1d_kib", -1.0);
        const double hw_l2_kib  = extract_json_num(js, "l2_kib", -1.0);
        const double hw_l3_mib  = extract_json_num(js, "l3_ccx_mib", -1.0);
        const double hw_ram_mib = extract_json_num(js, "ram_total_mib", -1.0);
        if (!has_hw_block || hw_l1d_kib <= 0.0 || hw_l2_kib <= 0.0 || hw_l3_mib <= 0.0 ||
            hw_ram_mib < 512.0 || hw_ram_mib > 16777216.0) {
            std::cerr << "[FAIL] Step 1e: kg_prior.json v2 missing/invalid hardware_topology telemetry "
                      << "(has_block=" << has_hw_block << ", l1d_kib=" << hw_l1d_kib
                      << ", l2_kib=" << hw_l2_kib << ", l3_ccx_mib=" << hw_l3_mib
                      << ", ram_total_mib=" << hw_ram_mib << ")\n";
            return 1;
        }
        std::cout << "  [PASS] Step 1e: kg_prior.json v2 contains live hardware_topology telemetry ("
                  << "l1d_kib=" << hw_l1d_kib << ", l2_kib=" << hw_l2_kib
                  << ", l3_ccx_mib=" << hw_l3_mib << ", ram_total_mib=" << hw_ram_mib << ")\n";
    }

    // Step 1b: Colab frontier_2000x_dynamic profile (--vram-budget-mb 523 --target-ratio 2000.0)
    //          using real HF config layout (text_config omits intermediate_size; vision_config has intermediate_size=2816)
    {
        const fs::path hf_real_cfg = work / "hf_real_deepseek_v41_config.json";
        {
            std::string cfg_s = read_file_str(model_cfg);
            const std::string needle = "\"intermediate_size\": 2304,";
            const size_t p = cfg_s.find(needle);
            if (p != std::string::npos) cfg_s.erase(p, needle.size());
            std::ofstream ofs(hf_real_cfg, std::ios::binary | std::ios::trunc);
            ofs << cfg_s;
        }
        const fs::path kg_523 = work / "kg_prior_523.json";
        const std::string cmd = "\"" + eval_bin + "\" --pentad --kg-gan --repo \"" + repo_dir +
                                "\" --model-config \"" + hf_real_cfg.string() +
                                "\" --vram-budget-mb 523 --target-ratio 2000.0"
                                " --out-kg-prior \"" + kg_523.string() + "\" >/dev/null 2>&1";
        if (run_cmd(cmd) != 0 || !fs::exists(kg_523, ec) || fs::file_size(kg_523, ec) < 200u) {
            std::cerr << "[FAIL] Step 1b: spectral-eval --pentad --kg-gan (real HF config w/o text intermediate_size, 523 MiB) failed!\n";
            return 1;
        }
        const std::string js523 = read_file_str(kg_523);
        const double b_523 = extract_json_num(js523, "vram_budget_mb", -1.0);
        const double v_523 = extract_json_num(js523, "vram_mib", -1.0);
        if (std::abs(b_523 - 523.0) > 1e-3 || v_523 <= 0.0 || v_523 > 523.5 || !(v_523 < vram_mib_2304 - 50.0)) {
            std::cerr << "[FAIL] Step 1b: Differential sensitivity failed (b_523=" << b_523
                      << ", v_523=" << v_523 << ", v_2304=" << vram_mib_2304 << ")\n";
            return 1;
        }
        std::cout << "  [PASS] Step 1b: frontier_2000x_dynamic (real HF config, 523 MiB) passed & moved vram_mib ("
                  << vram_mib_2304 << " -> " << v_523 << " MiB)\n";
    }

    // Step 1c: Colab quality_driven profile (--vram-budget-mb 0 --target-ratio 2000.0)
    {
        const fs::path kg_0 = work / "kg_prior_0.json";
        const std::string cmd = "\"" + eval_bin + "\" --pentad --kg-gan --repo \"" + repo_dir +
                                "\" --model-config \"" + model_cfg.string() +
                                "\" --vram-budget-mb 0 --target-ratio 2000.0"
                                " --out-kg-prior \"" + kg_0.string() + "\" >/dev/null 2>&1";
        if (run_cmd(cmd) != 0 || !fs::exists(kg_0, ec) || fs::file_size(kg_0, ec) < 200u) {
            std::cerr << "[FAIL] Step 1c: spectral-eval --pentad --kg-gan (--vram-budget-mb 0 quality_driven) failed!\n";
            return 1;
        }
        std::cout << "  [PASS] Step 1c: quality_driven (--vram-budget-mb 0) passed cleanly\n";
    }

    // Step 1d: Adversarial CLI Fail-Closed Gate (--vram-budget-mb 64 MUST return non-zero & print GATE_FAIL)
    {
        const fs::path kg_64  = work / "kg_prior_64.json";
        const fs::path log_64 = work / "eval_64.log";
        const std::string cmd = "\"" + eval_bin + "\" --pentad --kg-gan --repo \"" + repo_dir +
                                "\" --model-config \"" + model_cfg.string() +
                                "\" --vram-budget-mb 64 --target-ratio 2000.0"
                                " --out-kg-prior \"" + kg_64.string() + "\" >\"" + log_64.string() + "\" 2>&1";
        const int rc64 = run_cmd(cmd);
        const std::string log_txt = read_file_str(log_64);
        if (rc64 == 0 || log_txt.find("GATE_FAIL") == std::string::npos) {
            std::cerr << "[FAIL] Step 1d: spectral-eval did not fail closed with GATE_FAIL on impossible 64 MiB cap (rc=" << rc64 << ")\n";
            return 1;
        }
        std::cout << "  [PASS] Step 1d: Adversarial 64 MiB CLI cap failed closed with explicit GATE_FAIL summary\n";
    }

    // Step 2: Write mini real-format .safetensors fixture
    if (!write_mini_safetensors(shard_path)) {
        std::cerr << "[FAIL] Step 2: Failed to write mini safetensors fixture\n";
        return 1;
    }

    // Step 3: Run real spectral-bake subprocess consuming certified kg_prior.json v2
    {
        const std::string cmd = "\"" + bake_bin + "\" --input \"" + shard_path.string() +
                                "\" --output \"" + out_sstr.string() +
                                "\" --mode frontier-loop --ratio 8 --moe-clusters 2 --moe-rank 16 "
                                "--kg-prior \"" + kg_prior.string() + "\" --quiet >/dev/null 2>&1";
        if (run_cmd(cmd) != 0 || !fs::exists(out_sstr, ec) || fs::file_size(out_sstr, ec) < 128u) {
            std::cerr << "[FAIL] Step 3: spectral-bake subprocess failed with valid kg_prior.json v2\n";
            return 1;
        }
        std::cout << "  [PASS] Step 3: spectral-bake subprocess succeeded with certified kg_prior.json v2 ("
                  << fs::file_size(out_sstr, ec) << " B .sstr)\n";
    }

    // Step 4: Run real spectral-bake --audit subprocess on baked .sstr
    {
        const std::string cmd = "\"" + bake_bin + "\" --audit \"" + out_sstr.string() + "\" >/dev/null 2>&1";
        if (run_cmd(cmd) != 0) {
            std::cerr << "[FAIL] Step 4: spectral-bake --audit failed on freshly baked .sstr\n";
            return 1;
        }
        std::cout << "  [PASS] Step 4: spectral-bake --audit verified CRC32C & archive integrity\n";
    }

    // Step 5: Tamper 1 numeric field (target_bpw) while preserving 64-char hex SHA-256 -> MUST FAIL CLOSED!
    {
        std::ifstream ifs(kg_prior);
        std::ostringstream oss;
        oss << ifs.rdbuf();
        std::string js = oss.str();
        const size_t pos = js.find("\"target_bpw\"");
        if (pos == std::string::npos) {
            std::cerr << "[FAIL] Step 5: target_bpw not found in kg_prior.json\n";
            return 1;
        }
        const size_t col = js.find(':', pos);
        const size_t com = js.find(',', col);
        js.replace(col + 1u, com - col - 1u, " 9.87654");
        std::ofstream ofs(kg_bad, std::ios::binary | std::ios::trunc);
        ofs << js;
        ofs.close();

        const std::string cmd = "\"" + bake_bin + "\" --input \"" + shard_path.string() +
                                "\" --output \"" + bad_sstr.string() +
                                "\" --mode frontier-loop --ratio 8 --moe-clusters 2 --moe-rank 16 "
                                "--kg-prior \"" + kg_bad.string() + "\" --quiet >/dev/null 2>&1";
        if (run_cmd(cmd) == 0) {
            std::cerr << "[FAIL] Step 5: spectral-bake accepted a TAMPERED kg_prior.json v2 (SHA-256 bypass!)\n";
            return 1;
        }
        std::cout << "  [PASS] Step 5: spectral-bake failed closed on single-field tampered kg_prior.json v2\n";
    }

    // Step 5b: Empty gan_policy_v2: [] SHA-256 bypass attempt -> MUST FAIL CLOSED!
    {
        std::string js = read_file_str(kg_prior);
        const size_t gp = js.find("\"gan_policy_v2\"");
        const size_t ob = (gp != std::string::npos) ? js.find('[', gp) : std::string::npos;
        const size_t cb = (ob != std::string::npos) ? js.rfind(']') : std::string::npos;
        if (ob == std::string::npos || cb == std::string::npos || cb <= ob) {
            std::cerr << "[FAIL] Step 5b: gan_policy_v2 array not found\n";
            return 1;
        }
        js.replace(ob, cb - ob + 1u, "[]");
        const fs::path kg_empty = work / "kg_prior_empty_policy.json";
        { std::ofstream ofs(kg_empty, std::ios::binary | std::ios::trunc); ofs << js; }
        const std::string cmd = "\"" + bake_bin + "\" --input \"" + shard_path.string() +
                                "\" --output \"" + bad_sstr.string() +
                                "\" --mode frontier-loop --ratio 8 --moe-clusters 2 --moe-rank 16 "
                                "--kg-prior \"" + kg_empty.string() + "\" --quiet >/dev/null 2>&1";
        if (run_cmd(cmd) == 0) {
            std::cerr << "[FAIL] Step 5b: spectral-bake accepted empty gan_policy_v2: [] (SHA-256 bypass!)\n";
            return 1;
        }
        std::cout << "  [PASS] Step 5b: spectral-bake failed closed on empty gan_policy_v2: [] bypass\n";
    }

    // Step 5c: Tamper role_multipliers without touching gan_policy_v2 -> MUST FAIL CLOSED!
    {
        std::string js = read_file_str(kg_prior);
        const size_t rm = js.find("\"role_multipliers\"");
        const size_t ro = (rm != std::string::npos) ? js.find("\"routed_moe\"", rm) : std::string::npos;
        const size_t col = (ro != std::string::npos) ? js.find(':', ro) : std::string::npos;
        const size_t com = (col != std::string::npos) ? js.find(',', col) : std::string::npos;
        if (col == std::string::npos || com == std::string::npos) {
            std::cerr << "[FAIL] Step 5c: role_multipliers.routed_moe not found\n";
            return 1;
        }
        js.replace(col + 1u, com - col - 1u, " 2.4999");
        const fs::path kg_rm = work / "kg_prior_tampered_rm.json";
        { std::ofstream ofs(kg_rm, std::ios::binary | std::ios::trunc); ofs << js; }
        const std::string cmd = "\"" + bake_bin + "\" --input \"" + shard_path.string() +
                                "\" --output \"" + bad_sstr.string() +
                                "\" --mode frontier-loop --ratio 8 --moe-clusters 2 --moe-rank 16 "
                                "--kg-prior \"" + kg_rm.string() + "\" --quiet >/dev/null 2>&1";
        if (run_cmd(cmd) == 0) {
            std::cerr << "[FAIL] Step 5c: spectral-bake accepted tampered role_multipliers!\n";
            return 1;
        }
        std::cout << "  [PASS] Step 5c: spectral-bake failed closed on tampered role_multipliers\n";
    }

    // Step 5d: Nonexistent --kg-prior file -> MUST FAIL CLOSED!
    {
        const std::string cmd = "\"" + bake_bin + "\" --input \"" + shard_path.string() +
                                "\" --output \"" + bad_sstr.string() +
                                "\" --mode frontier-loop --ratio 8 --moe-clusters 2 --moe-rank 16 "
                                "--kg-prior \"/tmp/definitely_missing_kg_prior_999.json\" --quiet >/dev/null 2>&1";
        if (run_cmd(cmd) == 0) {
            std::cerr << "[FAIL] Step 5d: spectral-bake silently ignored missing --kg-prior file!\n";
            return 1;
        }
        std::cout << "  [PASS] Step 5d: spectral-bake failed closed on missing --kg-prior path\n";
    }

    // Step 5e: 1-bit flip in baked .sstr payload -> spectral-bake --audit MUST FAIL CLOSED!
    {
        const fs::path corrupt_sstr = work / "mini_corrupt.sstr";
        std::string blob = read_file_str(out_sstr);
        if (blob.size() > 64u) blob[blob.size() / 2u] ^= 0x01;
        { std::ofstream ofs(corrupt_sstr, std::ios::binary | std::ios::trunc); ofs.write(blob.data(), static_cast<std::streamsize>(blob.size())); }
        const std::string cmd = "\"" + bake_bin + "\" --audit \"" + corrupt_sstr.string() + "\" >/dev/null 2>&1";
        if (run_cmd(cmd) == 0) {
            std::cerr << "[FAIL] Step 5e: spectral-bake --audit accepted 1-bit corrupted .sstr archive!\n";
            return 1;
        }
        std::cout << "  [PASS] Step 5e: spectral-bake --audit failed closed on 1-bit corrupted .sstr\n";
    }

    // Step 6a: Differential Time-Crystal Floquet Sensitivity (--enable-floquet-crystal ON vs OFF on 4-layer shard)
    const fs::path shard4_path = work / "mini_4layer.safetensors";
    if (!write_4layer_safetensors(shard4_path)) {
        std::cerr << "[FAIL] Step 6: Failed to write 4-layer safetensors fixture\n";
        return 1;
    }
    {
        const fs::path sstr_off = work / "flq_off.sstr";
        const fs::path sstr_on  = work / "flq_on.sstr";
        const fs::path log_off  = work / "flq_off.log";
        const fs::path log_on   = work / "flq_on.log";
        const std::string cmd_off = "\"" + bake_bin + "\" --input \"" + shard4_path.string() +
                                    "\" --output \"" + sstr_off.string() +
                                    "\" --mode frontier-loop --ratio 12 --moe-clusters 2 --moe-rank 16 >\"" + log_off.string() + "\" 2>&1";
        const std::string cmd_on  = "\"" + bake_bin + "\" --input \"" + shard4_path.string() +
                                    "\" --output \"" + sstr_on.string() +
                                    "\" --mode frontier-loop --ratio 12 --moe-clusters 2 --moe-rank 16 --enable-floquet-crystal >\"" + log_on.string() + "\" 2>&1";
        if (run_cmd(cmd_off) != 0 || run_cmd(cmd_on) != 0) {
            std::cerr << "[FAIL] Step 6a: spectral-bake failed on 4-layer Floquet differential test\n";
            return 1;
        }
        const std::string wire_off = read_file_str(sstr_off);
        const std::string wire_on  = read_file_str(sstr_on);
        const std::string l_on     = read_file_str(log_on);
        const bool off_has_floq = (wire_off.find("FLOQ") != std::string::npos);
        const bool on_has_floq  = (wire_on.find("FLOQ") != std::string::npos);
        const bool on_logged    = (l_on.find("floquet=0") == std::string::npos && l_on.find("floquet=") != std::string::npos);
        const std::string audit_on = "\"" + bake_bin + "\" --audit \"" + sstr_on.string() + "\" >/dev/null 2>&1";
        if (off_has_floq || !on_has_floq || !on_logged || wire_off == wire_on || run_cmd(audit_on) != 0) {
            std::cerr << "[FAIL] Step 6a: Differential Floquet check failed (off_has_floq=" << off_has_floq
                      << ", on_has_floq=" << on_has_floq << ", on_logged=" << on_logged << ")\n";
            return 1;
        }
        std::cout << "  [PASS] Step 6a: Differential --enable-floquet-crystal ON vs OFF emitted live FLOQ wire frames & passed --audit\n";
    }

    // Step 6b: Differential WKB Quantum Tunneling Sensitivity (--quant-solver greedy vs tunneling with real calib activations)
    {
        const fs::path calib_f32 = work / "calib_32x64.f32";
        {
            std::vector<float> acts(32u * 64u);
            uint32_t s = 0x51A7BEEFu;
            for (size_t i = 0; i < acts.size(); ++i) {
                s = s * 1664525u + 1013904223u;
                acts[i] = (static_cast<float>(s & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
            }
            std::ofstream ofs(calib_f32, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(acts.data()), static_cast<std::streamsize>(acts.size() * sizeof(float)));
        }
        const fs::path sstr_gr = work / "qt_greedy.sstr";
        const fs::path sstr_tn = work / "qt_tunnel.sstr";
        const fs::path log_gr  = work / "qt_greedy.log";
        const fs::path log_tn  = work / "qt_tunnel.log";
        const std::string cmd_gr = "\"" + bake_bin + "\" --input \"" + shard4_path.string() +
                                   "\" --output \"" + sstr_gr.string() +
                                   "\" --mode frontier-loop --ratio 12 --moe-clusters 2 --moe-rank 16 --calib-activations \"" + calib_f32.string() +
                                   "\" --quant-solver greedy >\"" + log_gr.string() + "\" 2>&1";
        const std::string cmd_tn = "\"" + bake_bin + "\" --input \"" + shard4_path.string() +
                                   "\" --output \"" + sstr_tn.string() +
                                   "\" --mode frontier-loop --ratio 12 --moe-clusters 2 --moe-rank 16 --calib-activations \"" + calib_f32.string() +
                                   "\" --quant-solver tunneling >\"" + log_tn.string() + "\" 2>&1";
        if (run_cmd(cmd_gr) != 0 || run_cmd(cmd_tn) != 0) {
            std::cerr << "[FAIL] Step 6b: spectral-bake failed on WKB Quantum Tunneling differential test\n";
            return 1;
        }
        const std::string wire_gr = read_file_str(sstr_gr);
        const std::string wire_tn = read_file_str(sstr_tn);
        const std::string l_tn    = read_file_str(log_tn);
        const bool tn_logged = (l_tn.find("tunneled_rows=0") == std::string::npos && l_tn.find("tunneled_rows=") != std::string::npos);
        const std::string audit_tn = "\"" + bake_bin + "\" --audit \"" + sstr_tn.string() + "\" >/dev/null 2>&1";
        if (!tn_logged || wire_gr == wire_tn || run_cmd(audit_tn) != 0) {
            std::cerr << "[FAIL] Step 6b: Differential WKB Quantum Tunneling check failed (tn_logged=" << tn_logged
                      << ", bytes_differ=" << (wire_gr != wire_tn) << ")\n";
            return 1;
        }
        std::cout << "  [PASS] Step 6b: Differential --quant-solver tunneling vs greedy refined rows, moved wire bytes & passed --audit\n";
    }

    fs::remove_all(work, ec);
    std::cout << "Summary: E2E SUBPROCESS PIPELINE TEST PASSED (15/15)\n";
    return 0;
}
