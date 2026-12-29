// bnk-bench: per--kv-type performance matrix in ONE process (the llama-bench analogue for KV modes).
// For each mode: build a fresh Engine through the production load path, measure the VRAM footprint of the
// load (4 conversation slots at the production ctx by default), time a long prefill and a greedy decode at
// depth, destroy the Engine, next mode. Weights are re-staged per mode (they stay in the OS page cache);
// the engine banner prints the KiB/token KV accounting during each load.
//   bnk-bench --model M.gguf --tokens-file bench/kv/battery/prefill64k.ids
//             [--kv-types f16,f16r,q8,fp8,nvfp4,bnkv,bnkv3,bnko,bnkv6,bnkv5]
//             [--prefill 65536] [--decode 4096] [--out FILE] [normal engine flags...]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "core/util.h"
#include "engine/engine_api.h"
#include "engine/generate.h"
#include "kernels/ops.h"
#include "make_engine.h"

using namespace bnk;

static std::vector<int32_t> read_tokens(const std::string & path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open tokens file: " + path);
    std::string s((std::istreambuf_iterator<char>(in)), {});
    for (char & ch : s) if (ch == ',') ch = ' ';
    std::istringstream is(s);
    std::vector<int32_t> v;
    long x;
    while (is >> x) v.push_back((int32_t) x);
    return v;
}

// "0,1" -> {0, 1}
static std::vector<int> int_list(const std::string & s) {
    std::vector<int> v;
    for (size_t a = 0, b; a < s.size(); a = b + 1) {
        b = s.find(',', a);
        if (b == std::string::npos) b = s.size();
        if (b > a) v.push_back(std::stoi(s.substr(a, b - a)));
    }
    return v;
}

static std::vector<std::string> split_csv(const std::string & s) {
    std::vector<std::string> v;
    for (size_t a = 0, b; a < s.size(); a = b + 1) {
        b = s.find(',', a);
        if (b == std::string::npos) b = s.size();
        if (b > a) v.push_back(s.substr(a, b - a));
    }
    return v;
}

// f16r is the fp16 self-repeat (the run-to-run noise floor), per bench/kv/kv_long.sh convention.
static int parse_kv_type(const std::string & name) {
    int m = kv_mode_parse(name.c_str());
    if (m >= 0) return m;
    if (name.size() > 1 && name.back() == 'r') return kv_mode_parse(name.substr(0, name.size() - 1).c_str());
    return -1;
}

static size_t vram_used_total(const std::vector<int> & devs) {
    size_t used = 0;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    for (int d = 0; d < n; ++d) {
        if (!devs.empty() && devs[0] != -1 && std::find(devs.begin(), devs.end(), d) == devs.end()) continue;
        size_t free_b = 0, total = 0;
        if (cudaSetDevice(d) == cudaSuccess && cudaMemGetInfo(&free_b, &total) == cudaSuccess) used += total - free_b;
    }
    return used;
}

int main(int argc, char ** argv) {
    setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 0);
    std::string model, tokfile = "bench/kv/battery/prefill64k.ids", types = "f16,f16r,q8,fp8,nvfp4,bnkv,bnkv3,bnko,bnkv6,bnkv5";
    std::string out_path;
    int prefill_n = 65536, decode_n = 4096;
    EngineOptions opt;
    GenOptions gopt;
    gopt.max_draft = 7;   // production MTP window (the live conf's --draft 7)
    opt.kv8 = env_int("BNK_KV8", 0) != 0;
    if (const char * kt = getenv("BNK_KV_TYPE"); kt && *kt) types = kt;
    auto usage = [] {
        fprintf(stderr,
                "usage: bnk-bench --model M.gguf [--tokens-file F] [--kv-types f16,q8,...]\n"
                "       [--prefill N] [--decode N] [--out FILE]\n"
                "       [--ctx N] [--slots N] [--gpus 0,1|all] [--split L] [--mtp P] [--draft N]\n"
                "       [--prefill-chunk N] [--park-gib G] [--cache-gib G] [--threads N] [--no-graphs]\n");
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--model") model = next();
        else if (a == "--tokens-file") tokfile = next();
        else if (a == "--kv-types") types = next();
        else if (a == "--kv-type") types = next();
        else if (a == "--prefill") prefill_n = std::stoi(next());
        else if (a == "--decode") decode_n = std::stoi(next());
        else if (a == "--out") out_path = next();
        else if (a == "--ctx") opt.max_ctx = std::stoi(next());
        else if (a == "--slots") opt.slots = std::stoi(next());
        else if (a == "--threads") opt.cpu_threads = std::stoi(next());
        else if (a == "--mtp") opt.mtp = next();
        else if (a == "--draft") gopt.max_draft = std::stoi(next());
        else if (a == "--draft-vocab") opt.draft_vocab = next();
        else if (a == "--prefill-chunk") opt.prefill_chunk = std::stoi(next());
        else if (a == "--cache-gib") opt.expert_cache_gib = std::stod(next());
        else if (a == "--vram-reserve-gib") opt.vram_reserve_gib = std::stod(next());
        else if (a == "--park-gib") opt.park_gib = std::stod(next());
        else if (a == "--gpus") { const std::string v = next(); opt.gpus = v == "all" ? std::vector<int>{-1} : int_list(v); }
        else if (a == "--split") opt.split = int_list(next());
        else if (a == "--no-graphs") opt.use_graphs = false;
        else if (a == "--kv8") opt.kv8 = std::stoi(next()) != 0;
        else if (a == "--help" || a == "-h") { usage(); return 0; }
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); usage(); return 2; }
    }
    if (model.empty()) { usage(); return 2; }
    if (opt.slots > 1) { opt.adapt_every = 1; opt.adapt_swaps = 32; }   // same default as bnk run

    std::vector<int32_t> tokens;
    try {
        tokens = read_tokens(tokfile);
    } catch (const std::exception & e) {
        fprintf(stderr, "bnk-bench: %s\n", e.what());
        return 2;
    }
    if ((int) tokens.size() < prefill_n) {
        fprintf(stderr, "bnk-bench: tokens file holds %zu tokens, need %d; using all of it\n", tokens.size(), prefill_n);
        prefill_n = (int) tokens.size();
    }
    std::vector<int32_t> prompt(tokens.begin(), tokens.begin() + prefill_n);

    FILE * out = out_path.empty() ? nullptr : fopen(out_path.c_str(), "w");
    auto emit = [&](const std::string & line) {
        printf("%s\n", line.c_str());
        fflush(stdout);
        if (out) { fprintf(out, "%s\n", line.c_str()); fflush(out); }
    };
    char buf[512];
    snprintf(buf, sizeof buf, "%-8s %12s %14s %14s %8s", "kv-type", "VRAM-load", "prefill", "decode", "accept");
    emit(buf);
    snprintf(buf, sizeof buf, "%-8s %12s %14s %14s %8s", "", "GiB", "tok/s", "tok/s", "%");
    emit(buf);

    int failed = 0;
    for (const std::string & name : split_csv(types)) {
        const int m = parse_kv_type(name);
        if (m < 0) {
            fprintf(stderr, "bnk-bench: --kv-types: unknown type %s\n", name.c_str());
            ++failed;
            continue;
        }
        EngineOptions o = opt;
        o.kv_mode = m;
        o.kv8 = false;   // the mode enum carries q8 explicitly; kv8 is only the legacy alias
        const size_t used_before = vram_used_total(o.gpus);
        double load_ms = 0, pf_tps = 0, dc_tps = 0;
        long long accepted = 0, drafted = 0;
        int decoded = 0;
        bool ok = true;
        std::string err;
        try {
            const double t_load0 = now_ms();
            auto engp = make_engine(model, o);
            load_ms = now_ms() - t_load0;
            EngineApi & eng = *engp;
            const Config & c = eng.cfg();
            Generator gen(eng, eng.mtp(), gopt);
            const double t0 = now_ms();
            int tok = gen.prefill(prompt, SamplingParams{});
            const double t1 = now_ms();
            pf_tps = prompt.size() / ((t1 - t0) / 1000);
            const double t2 = now_ms();
            int n = 1;   // the prefill's first token
            int last = tok;
            while (n <= decode_n && last != c.eos_token) {
                bool progressed = false;
                for (int t : gen.next_lookahead()) {
                    ++n;
                    last = t;
                    progressed = true;
                    if (t == c.eos_token || n > decode_n) break;
                }
                if (!progressed) break;
            }
            const double t3 = now_ms();
            decoded = n - 1;
            dc_tps = decoded / ((t3 - t2) / 1000);
            accepted = gen.stats.accepted;
            drafted = gen.stats.drafted;
        } catch (const std::exception & e) {
            ok = false;
            err = e.what();
        }
        const size_t used_after = vram_used_total(o.gpus);
        const double load_gib = (double) (used_after > used_before ? used_after - used_before : 0) / 1073741824.0;
        if (!ok) {
            ++failed;
            snprintf(buf, sizeof buf, "%-8s %12s  FAILED: %s (load %.0f ms)", name.c_str(), "-", err.c_str(), load_ms);
            emit(buf);
            fprintf(stderr, "bnk-bench: mode %s failed: %s\n", name.c_str(), err.c_str());
        } else {
            const double acc = drafted > 0 ? 100.0 * (double) accepted / (double) drafted : 0.0;
            snprintf(buf, sizeof buf, "%-8s %12.2f %14.1f %14.2f %7.1f%%  (load %.0f ms, decoded %d)", name.c_str(),
                     load_gib, pf_tps, dc_tps, acc, load_ms, decoded);
            emit(buf);
        }
        std::this_thread::sleep_for(std::chrono::seconds(2));   // let the driver reclaim the freed blocks
    }
    if (out) fclose(out);
    return failed ? 1 : 0;
}
