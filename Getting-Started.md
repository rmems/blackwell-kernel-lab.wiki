# Getting Started

Quickstart for the CUDA lab on ShipOfTheseus (RTX 5080, `sm_120`, ~16 GB).

## Prerequisites

- Linux host with NVIDIA GPU, CUDA toolkit **13.3** at `/usr/local/cuda`, `nvcc` on `PATH`
- Host GCC **6.x–15.x** (CUDA 13.3 rejects gcc 16+; CMake auto-picks `g++-15` when present)
- For L1 engine recipes: the engine under test (e.g. Ollama + local model) already available

## 1. Sanity-check the host

```bash
nvidia-smi            # GPU 0 must show ≥2048 MiB free before train or GPU CI
nvcc --version        # expect CUDA 13.3
```

**Serialize rule:** training and GPU CI share this one card. Do not start both.

## 2. Build the kernel workspace

```bash
cmake -S kernels -B build/kernels -DBKL_ENABLE_CUDA=ON
cmake --build build/kernels -j"$(nproc)"
```

CPU-only configure (CPU CI):

```bash
cmake -S kernels -B build/kernels -DBKL_ENABLE_CUDA=OFF
```

## 3. Smoke and benchmarks

```bash
./build/kernels/src/bkl_device_hello
# expect: device0: NVIDIA GeForce RTX 5080 compute 12.0
#         bkl device_hello sm_120 ok

./build/kernels/src/bkl_graph_launch_bench --out results/graph-launch-bench.json
./build/kernels/src/bkl_green_ctx_bench --out results/green-ctx-bench.json
```

Outputs under `results/` (gitignored).

## 4. CPU policy / F0 tools (no GPU required)

```bash
python3 tools/test_gpu_ci_policy.py
python3 tools/test_publish_gpu_validation.py
python3 tools/check_f0_gpu_sampler.py   # F0 sampler against NVML fakes
# F0 validators — see docs/f0-*.md and fixtures/
```

## 5. Recipes

- `recipes/l1-prefix-kv-reuse.md`
- `recipes/l2-green-ctx-bench.md`
- `recipes/l3-device-hello.md`
- `recipes/l3-graph-launch-bench.md`
- `recipes/kernel-ablation.md`
- `recipes/compute-sanitizer.md`
- `recipes/f0-nvml-capability.md`
- `recipes/f0-gpu-sampler.md` — per-run NVML sampler around a MiniCPM5 canary ([F0-GPU-Sampler](F0-GPU-Sampler))
- `recipes/wsl-gpu-runner.md` — register the ShipOfTheseus runner inside WSL2 Ubuntu 24.04

## Next steps

- [Architecture](Architecture) — L1/L2/L3, forge boundary, F0, CI  
- [F0-GPU-Sampler](F0-GPU-Sampler) — per-run GPU sampling for Agoge runs
- [Glossary](Glossary) — terminology  
- Repo docs: `docs/KERNELS.md`, `docs/RELEASE_V0_2_0.md`, `docs/FORGE_CONSUME.md`

---

*Refreshed 2026-10-22 by Wiki Keeper (Grok Bot) from code at `main` @ [`853a2fb`](https://github.com/rmems/blackwell-kernel-lab/commit/853a2fb) (tagged `v0.1.0`; release target `v0.2.0`).* 
