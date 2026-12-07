#pragma once
// Minimal, zero-dependency C++20 GGUF v2/v3 tensor reader for loading raw real FP16/FP32
// Transformer weight matrices from local .gguf checkpoints (e.g. nomic-embed-text-v1.5.f16.gguf).

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "spectral/kernels/avx2_lut_gemm.hpp"

namespace micro_rd {

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims; // GGML order: dims[0] = ne0 (fastest / cols), dims[1] = ne1 (rows)
    uint32_t ggml_type = 0;     // 0 = F32, 1 = F16
    uint64_t rel_offset = 0;
};

class GgufReader {
public:
    explicit GgufReader(const std::string& path) : path_(path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open GGUF file: " + path);

        auto read_u32 = [&]() -> uint32_t {
            uint32_t v = 0;
            f.read(reinterpret_cast<char*>(&v), 4);
            if (!f) throw std::runtime_error("Unexpected EOF in GGUF u32");
            return v;
        };
        auto read_u64 = [&]() -> uint64_t {
            uint64_t v = 0;
            f.read(reinterpret_cast<char*>(&v), 8);
            if (!f) throw std::runtime_error("Unexpected EOF in GGUF u64");
            return v;
        };
        auto read_str = [&]() -> std::string {
            const uint64_t len = read_u64();
            std::string s(static_cast<size_t>(len), '\0');
            if (len > 0) f.read(s.data(), static_cast<std::streamsize>(len));
            if (!f) throw std::runtime_error("Unexpected EOF in GGUF string");
            return s;
        };

        auto skip_val = [&](auto&& self, uint32_t vtype) -> void {
            switch (vtype) {
                case 0: case 1: case 7: f.seekg(1, std::ios::cur); break; // u8, i8, bool
                case 2: case 3:         f.seekg(2, std::ios::cur); break; // u16, i16
                case 4: case 5: case 6: f.seekg(4, std::ios::cur); break; // u32, i32, f32
                case 10: case 11: case 12: f.seekg(8, std::ios::cur); break; // u64, i64, f64
                case 8: (void)read_str(); break;
                case 9: { // array
                    const uint32_t elem_t = read_u32();
                    const uint64_t cnt = read_u64();
                    for (uint64_t i = 0; i < cnt; ++i) self(self, elem_t);
                    break;
                }
                default:
                    throw std::runtime_error("Unknown GGUF metadata value type: " + std::to_string(vtype));
            }
        };

        const uint32_t magic = read_u32();
        if (magic != 0x46554747u) throw std::runtime_error("Invalid GGUF magic");
        const uint32_t version = read_u32();
        if (version < 2u || version > 3u) throw std::runtime_error("Unsupported GGUF version");
        const uint64_t n_tensors = read_u64();
        const uint64_t n_kv = read_u64();

        uint64_t alignment = 32u;
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = read_str();
            const uint32_t vtype = read_u32();
            if (key == "general.alignment" && vtype == 4u) {
                alignment = read_u32();
            } else {
                skip_val(skip_val, vtype);
            }
        }

        for (uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensorInfo info;
            info.name = read_str();
            const uint32_t ndims = read_u32();
            info.dims.resize(ndims);
            for (uint32_t d = 0; d < ndims; ++d) info.dims[d] = read_u64();
            info.ggml_type = read_u32();
            info.rel_offset = read_u64();
            tensors_[info.name] = std::move(info);
        }

        const uint64_t pos = static_cast<uint64_t>(f.tellg());
        data_offset_ = ((pos + alignment - 1u) / alignment) * alignment;
    }

    const std::unordered_map<std::string, GgufTensorInfo>& tensors() const noexcept { return tensors_; }

    bool has(const std::string& name) const noexcept { return tensors_.find(name) != tensors_.end(); }

    // Load a 1D or 2D F32/F16 tensor into row-major float32 [rows x cols]
    // Note: in GGML, dims[0] = ne0 (columns / contiguous stride-1), dims[1] = ne1 (rows).
    std::vector<float> load_f32(const std::string& name, uint32_t& rows_out, uint32_t& cols_out) const {
        const auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("GGUF tensor not found: " + name);
        const auto& info = it->second;
        cols_out = info.dims.empty() ? 1u : static_cast<uint32_t>(info.dims[0]);
        rows_out = (info.dims.size() >= 2u) ? static_cast<uint32_t>(info.dims[1]) : 1u;
        const size_t n = static_cast<size_t>(rows_out) * cols_out;

        std::ifstream f(path_, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot reopen GGUF file: " + path_);
        f.seekg(static_cast<std::streamoff>(data_offset_ + info.rel_offset));

        std::vector<float> out(n, 0.0f);
        if (info.ggml_type == 0u) { // F32
            f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * sizeof(float)));
        } else if (info.ggml_type == 1u) { // F16
            std::vector<uint16_t> raw(n);
            f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(n * sizeof(uint16_t)));
            for (size_t i = 0; i < n; ++i) out[i] = spectral::kernels::f16_to_float(raw[i]);
        } else {
            throw std::runtime_error("Unsupported GGML type " + std::to_string(info.ggml_type) + " for " + name);
        }
        if (!f) throw std::runtime_error("Short read on GGUF tensor: " + name);
        return out;
    }

private:
    std::string path_;
    uint64_t data_offset_ = 0;
    std::unordered_map<std::string, GgufTensorInfo> tensors_;
};

} // namespace micro_rd
