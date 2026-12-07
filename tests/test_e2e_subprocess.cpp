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

    // Step 1: Run real spectral-eval --pentad --kg-gan to emit certified kg_prior.json v2
    {
        const std::string cmd = "\"" + eval_bin + "\" --pentad --kg-gan --repo \"" + repo_dir +
                                "\" --model-config \"" + model_cfg.string() +
                                "\" --out-kg-prior \"" + kg_prior.string() +
                                "\" --out-pentad \"" + pentad_json.string() + "\" >/dev/null 2>&1";
        if (run_cmd(cmd) != 0 || !fs::exists(kg_prior, ec) || fs::file_size(kg_prior, ec) < 200u) {
            std::cerr << "[FAIL] Step 1: spectral-eval --pentad --kg-gan failed to emit valid kg_prior.json v2\n";
            return 1;
        }
        std::cout << "  [PASS] Step 1: spectral-eval --pentad --kg-gan emitted certified kg_prior.json v2 ("
                  << fs::file_size(kg_prior, ec) << " B)\n";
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

    fs::remove_all(work, ec);
    std::cout << "Summary: E2E SUBPROCESS PIPELINE TEST PASSED (5/5)\n";
    return 0;
}
