# Getting Started

Quickstart for the `blackwell-kernel-lab` CUDA lab on the ShipOfTheseus
host (RTX 5080, `sm_120`, ~16 GB VRAM).

## Prerequisites

- A Linux host with NVIDIA GPU, CUDA toolkit **13.3** installed at
  `/usr/local/cuda`, and `nvcc` on your path.
- A supported host compiler: CUDA 13.3 accepts host GCC **6.x–15.x**.
  CUDA 13.3 rejects host **gcc 16+** — the CMake tree auto-picks
  `g++-15` when present (e.g. Homebrew path on this host), so usually
  no flags are needed.
- For L1 engine-measurement recipes, the engine under test must already
  be available (e.g. Ollama running with a local model); check each
  recipe's own prerequisites first.

## 1. Sanity-check the host

```bash
nvidia-smi            # GPU 0 must show ≥2048 MiB free before train or GPU CI
nvcc --version        # expect CUDA 13.3 on this host
```

**Serialize rule:** training and GPU CI share this one card. Do not start
both. GPU 0 must show ≥ 2 GiB free and no unexpected compute process.
GPU CI (`ci-gpu`) waits up to 10 minutes for that floor, then fails
(job timeout 30 minutes including smoke). Markdown-only PRs do not
schedule the GPU host.

## 2. Build the first-party kernel workspace

```bash
cmake -S kernels -B build/kernels -DBKL_ENABLE_CUDA=ON
cmake --build build/kernels -j"$(nproc)"
```

This builds the L3 first-party CUDA workspace targeting `sm_120`.
CPU-only configure also works (what CPU CI runs):

```bash
cmake -S kernels -B build/kernels -DBKL_ENABLE_CUDA=OFF
# configures successfully; no kernel targets
```

## 3. Run the smoke and benchmarks

```bash
./build/kernels/src/bkl_device_hello
# expect: device0: NVIDIA GeForce RTX 5080 compute 12.0
#         bkl device_hello sm_120 ok

./build/kernels/src/bkl_graph_launch_bench --out results/graph-launch-bench.json  # L3
./build/kernels/src/bkl_green_ctx_bench --out results/green-ctx-bench.json        # L2
```

Benchmark outputs go under `results/` (gitignored).

## 4. Try an L1 recipe

Reproducible measurement playbooks live in `recipes/`:

- `recipes/l1-prefix-kv-reuse.md` — engine prefix-cache behavior
- `recipes/l2-green-ctx-bench.md` — Green Context contention
- `recipes/l3-device-hello.md` — first-party device smoke
- `recipes/l3-graph-launch-bench.md` — CUDA graph vs eager launch
- `recipes/kernel-ablation.md` — L1 engine-CUDA measurement methodology

Each recipe lists its own prerequisites (engines, models, tooling).

## Next steps

- Read [Architecture](Architecture.md) for the repo layout, the
  L1/L2/L3 layering rules, and the forge boundary contract.
- Read the repo's `docs/KERNELS.md` for measured results so far
  (graph launch overhead, prefix-cache gains, Green Context isolation).
- Read [Glossary](Glossary.md) for the terminology used here.
