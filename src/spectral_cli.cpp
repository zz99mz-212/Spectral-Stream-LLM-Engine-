// Spectral-Stream-CPP v12.0: Unified Single-CLI Control-Plane Entrypoint (`spectral`)
// Consolidates `bake`, `probe`, `audit`, `serve`, `sim`, `heal`, `finetune`, `bench`,
// `dial`, `eval`, `e2e`, `ablation`, `2000x`, and `info` under one cohesive
// `spectral <subcommand> [args...]` dispatcher using safe POSIX `execv`
// (zero shell injection, forwards all v12.0 flags verbatim).

#include <cstdlib>
#include <iostream>
#include <string>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "spectral/kernels/ccx_threadpool.hpp"
#include "spectral/runtime/vk_rdna2_ctx.hpp"

static void print_usage() {
    std::cout << "Spectral-Stream-CPP v12.0 — Pure C++20 AVX2 + RDNA 2 Vulkan Unified Engine\n"
              << "Usage: spectral <subcommand> [options]\n\n"
              << "Subcommands:\n"
              << "  bake      --mode qaw-v12 --in <path> --out <model.sstr>  StreamingBaker v12 (<4 GB RSS)\n"
              << "  probe     <shard_or_dir>                                 Fast pre-bake multi-shard diagnostic\n"
              << "  audit     <raw_safetensors> <model.sstr>                 5-Metric HonestAuditor (CRC32C+Merkle+OOS)\n"
              << "  serve     [--port 8080] [--sstr <model.sstr>] [--gpu]    OpenAI HTTP/1.1 + SSE server\n"
              << "  eval      [--deepseek-parity] [--out <json>]             v12.0 codecs + DeepSeek-V4.1 parity\n"
              << "  ablation  [--tail-only] [--ks-gate] [--ablation]         All-19 codec ablation & KS-1..KS-5 gate\n"
              << "  2000x     [options]                                      RevDEQ + RLT/STARS 100..2000:1 frontier\n"
              << "  e2e       [options]                                      StreamingBaker -> HonestAuditor -> Tesseract E2E\n"
              << "  bench                                                    AVX2 + RDNA 2 HPC kernel benchmarks\n"
              << "  sim       [--config <json>] [--budget-mb 760]            Hardware Roofline & VRAM/DDR4 simulation\n"
              << "  dial                                                     DeepSeek-V4.1-Flash rate-distortion dial\n"
              << "  heal      [--epochs 45] [--out HEALING_REPORT.json]      Zero-byte CPU OnQ + Reverse-KL healing\n"
              << "  loop      [--attach-sstr <in.sstr> --out <out.slop>]     USLA dynamic middle-layer loop adapter\n"
              << "  finetune                                                 Spectral-QLoRA / DoRA / RevDEQ backprop\n"
              << "  info                                                     Inspect Zen+ AVX2 & RDNA 2 Vulkan caps\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 0;
    }

    const std::string cmd = argv[1];
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
        print_usage();
        return 0;
    }

    if (cmd == "info" || cmd == "--version") {
        spectral::runtime::VkRdna2Context vk;
        std::cout << "Spectral-Stream-CPP v12.0 (Pure C++20 AVX2 + RDNA 2 Vulkan Wave32)\n"
                  << "  CPU ThreadPool  : " << spectral::CCXThreadPool::global().num_threads()
                  << " Zen+ CCX worker threads\n"
                  << "  Compute Backend : " << vk.caps().device_name << "\n"
                  << "  Vulkan Active   : " << (vk.caps().has_vulkan ? "YES" : "NO (AVX2 CPU Fallback)") << "\n"
                  << "  Wave32 Target   : subgroupSize=" << vk.caps().subgroup_size
                  << " LDS=" << (vk.caps().max_shared_mem_bytes / 1024) << " KB\n"
                  << "  VRAM Safe Cap   : " << (vk.caps().vram_budget_bytes / (1024ULL * 1024ULL)) << " MiB\n"
                  << "  PCIe DMA Ring   : 2 x " << (vk.dma_ring().slot_bytes() / (1024ULL * 1024ULL))
                  << " MiB double-buffered\n";
        return 0;
    }

    std::string argv0 = argv[0];
    std::string dir = ".";
    const size_t slash = argv0.find_last_of('/');
    if (slash != std::string::npos) dir = argv0.substr(0, slash);

    std::string target;
    std::vector<std::string> prepended_flags;
    if (cmd == "sim")           target = dir + "/spectral-sim";
    else if (cmd == "bake")     target = dir + "/spectral-bake";
    else if (cmd == "probe")    { target = dir + "/spectral-bake"; prepended_flags.push_back("--probe"); }
    else if (cmd == "audit")    { target = dir + "/spectral-bake"; prepended_flags.push_back("--audit"); }
    else if (cmd == "heal")     target = dir + "/spectral-heal";
    else if (cmd == "loop")     target = dir + "/spectral-loop";
    else if (cmd == "finetune") target = dir + "/spectral-finetune";
    else if (cmd == "serve")    target = dir + "/spectral-serve";
    else if (cmd == "bench")    target = dir + "/spectral-bench";
    else if (cmd == "dial")     target = dir + "/spectral-dial";
    else if (cmd == "eval")     target = dir + "/spectral-eval";
    else if (cmd == "e2e")      target = dir + "/spectral-e2e";
    else if (cmd == "2000x")    target = dir + "/spectral-2000x";
    else if (cmd == "ablation") {
        target = dir + "/micro_rd_harness";
        bool has_ablation_flag = false;
        for (int i = 2; i < argc; ++i) {
            if (std::string(argv[i]) == "--ablation") has_ablation_flag = true;
        }
        if (!has_ablation_flag) prepended_flags.push_back("--ablation");
    } else {
        std::cerr << "[spectral] Unknown subcommand: " << cmd << "\n\n";
        print_usage();
        return 1;
    }

    // Safe fork + execv forwarding all arguments verbatim (zero shell injection)
    std::vector<char*> exec_argv;
    exec_argv.reserve(static_cast<size_t>(argc) + prepended_flags.size() + 1u);
    exec_argv.push_back(const_cast<char*>(target.c_str()));
    for (auto& f : prepended_flags) exec_argv.push_back(const_cast<char*>(f.c_str()));
    for (int i = 2; i < argc; ++i) exec_argv.push_back(argv[i]);
    exec_argv.push_back(nullptr);

    const pid_t pid = ::fork();
    if (pid < 0) {
        std::cerr << "[spectral] fork() failed\n";
        return 1;
    }
    if (pid == 0) {
        ::execv(target.c_str(), exec_argv.data());
        std::cerr << "[spectral] Failed to execute sibling binary: " << target << "\n";
        _exit(127);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : 1;
}
