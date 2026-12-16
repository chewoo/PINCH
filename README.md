# PINCH

**Parallel Interactive Nesting of Charts for High-Quality GPU Texture Packing**

PINCH is a texture atlas packer that runs entirely on the GPU (CUDA). It places the 2D charts of a 3D
surface into a fixed-size square atlas at one common scale, as large as possible, with at least 2 empty
texels between charts. Small charts are nested into the cavities of large ones, and many candidate
packings run side by side in one kernel launch.

On the 80 benchmark instances of the paper (101 to 92,248 charts, one NVIDIA GeForce RTX 5090):

| | PINCH | TABI (our re-implementation) |
|---|---|---|
| Mean stretch (lower is better) | **1.773** | 1.926 |
| Median time per instance | 4.7 ms | 2.5 ms |
| Larger scale factor on | **73 instances** (equal on 7) | 0 instances |

## Contents

| Path | What it is |
|---|---|
| `src/pinch.cpp` | PINCH. One source with two builds: `bin/pinch` (GPU) and `bin/pinch_cpu` (CPU, OpenMP) |
| `src/tabi_gpu.cu` | Our CUDA re-implementation of the two baselines, TABI and Chameleon (`bin/tabi_gpu`) |
| `build.sh` | Builds the three binaries |
| `run.sh` | Runs an example, one chart set, or the whole benchmark with the paper's setting |
| `examples/` | A synthetic chart set of 600 charts for a first run, no download needed |
| `bench/` | The benchmark as lists of instances: `bench80.txt` (the paper's 80) and `bench_all.txt` (88, before the second selection rule) |
| `results/` | The raw result lines behind the paper's main comparison on the RTX 5090 |
| `tools/` | Checker of a packing on the texel grid, chart extraction from 3D models, benchmark selection, summary of a run, the xatlas baseline |
| `env/` | Container file and Python requirements |

TABI is by Gu, Vining and Sheffer (*TABI: Tight and Balanced Interactive Atlas Packing*, Computer Graphics
Forum 2026, arXiv 2602.07782) and Chameleon by Igarashi and Cosgrove (*Adaptive Unwrapping for Interactive
Texture Painting*, I3D 2001). Neither has public code; ours is written from the papers.

## Quick start

```bash
./build.sh
```

```bash
./run.sh example
```

The example packs `examples/synthetic_600.txt` into a 512 x 512 atlas with PINCH, TABI and Chameleon,
prints one result line per method, checks every packing on the texel grid and draws it to `out/`.

Expected result (the packings do not depend on the GPU):

| Method | Best scale factor |
|---|---|
| PINCH | 23/64 |
| TABI | 20/64 |
| Chameleon | 20/64 |

The check reports `overlap texels 0, texels outside 0, smallest gap between charts 3 texel(s)`. A gap of
1 means touching texels, so 3 means 2 empty texels in between, the gutter.

## Requirements

- An NVIDIA GPU with a recent driver. One GPU is used.
- CUDA toolkit 12.x (`nvcc`) and g++ with OpenMP.
- For the tools: Python 3 with the packages of `env/requirements.txt`.

`build.sh` targets `-arch=sm_86`; `ARCH=sm_90 ./build.sh` selects another architecture. On a GPU newer
than the build's architecture the driver compiles the kernels at the first run of a binary, so that run
is slow once. Both programs are built with `-fmad=false`, so the packings do not depend on the GPU.
PINCH holds a median of 258 MiB of device memory on the benchmark and at most 4,088 MiB.

### Container

With podman or docker and the NVIDIA container toolkit, no local CUDA toolkit is needed:

```bash
podman build -t pinch -f env/Containerfile env
```

```bash
podman run --rm --device nvidia.com/gpu=0 -v "$PWD:$PWD" -w "$PWD" pinch bash -c './build.sh && ./run.sh example'
```

With docker, replace `--device nvidia.com/gpu=0` by `--gpus all`. If the container refuses to start on a
GPU newer than the image knows, add `-e NVIDIA_DISABLE_REQUIRE=1`.

### The paper's machines

| | Main server | Second server |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5090, 32 GB, 170 multiprocessors | NVIDIA GeForce RTX 3090, 24 GB, 82 multiprocessors |
| CPU | AMD EPYC 9755 (128 cores) | not recorded |
| Host | Rocky Linux 8.10, NVIDIA driver 610.57.04 | not recorded |
| Build | container `nvidia/cuda:12.4.1-devel-ubuntu22.04`: nvcc 12.4.131, g++ 11.4.0 | same image |

## Usage

### One chart set

```bash
./run.sh one <charts.txt|charts.json> <atlas width>
```

Paths are taken relative to the directory you call it from; the packings go to `out/`.

**Input.** The number of charts, then per chart the number of vertices `m` and `m` pairs `x y`, in texels
of the original texture.

**Output.** The transformed polygons as JSON, which `tools/validate.py tabi` checks, and one result line:

| Field | Meaning |
|---|---|
| `best k/64` | The largest of the 64 scale factors that fits. The stretch of the paper is 64 / k |
| `density` | Chart area over atlas area |
| `guests` | PINCH: the number of nested charts |
| `time`, `input`, `output` | PINCH: the best of `PAIR_REPEAT` runs from the input in device memory to the result in device memory, the upload of the outlines, and the download with the file. The time of the paper is `time` + `input` |
| `total` | TABI and Chameleon: `charts` + `sort+alloc` + `packing`, the time of the paper. `context` (creating the GPU context) is not part of it |

### The binaries

The paper's setting is gutter 2, 64 scale factors, and for PINCH mode 5 with `PAIR_GPU=1` (the whole run
on the GPU):

```bash
PAIR_GPU=1 PAIR_REPEAT=3 bin/pinch charts.txt out.json 2048 2 64 5
```

```bash
bin/tabi_gpu charts.txt out.json 2048 2 64 full 256 5
```

The last arguments of `tabi_gpu` are the mode (`full` for TABI, `chameleon` for Chameleon), the threads
per block and the number of repeats.

The CPU build runs the CPU counterpart of the method (mode 4: nest once, replay, rows on the host). It is
not step for step the GPU run and can give another scale factor:

```bash
OMP_NUM_THREADS=16 OMP_PROC_BIND=true bin/pinch_cpu charts.txt out.json 2048 2 64 4
```

### Switches of the paper's experiments

The binaries read environment variables. All of them are listed at the top of `src/pinch.cpp` and
`src/tabi_gpu.cu`.

| Experiment of the paper | Switch |
|---|---|
| Ablation | `PAIR_NOPAIR=1` (no nesting), `PAIR_LEFT=0` (no left-over fill), `PAIR_ORIENTS=<n>` (number of orientation rules), `PAIR_NOBOUND=1` (no upper bound on the range of scale factors), `PAIR_FRAME=1` (a guest may leave the box of its host) |
| Time budget | `PAIR_BUDGET=<ms>` with `PAIR_AHEAD=2.6,1.2` |
| Profile by stage | `PAIR_PROF=1` (PINCH), `TABI_PROF=1` (TABI) |
| Device memory | `PAIR_MEM=1` |
| Time of every repeat | `PAIR_TIMES=1` (PINCH), `TABI_TIMES=1` (TABI, Chameleon) |
| Comparison with the CPU | `bin/pinch_cpu` in mode 4, as above |

## Reproducing the main comparison

### The numbers of the paper

The raw lines of the paper's run are in the repository, so the numbers can be checked without a GPU:

```bash
python3 tools/summary.py results/bench80_rtx5090.raw
```

This prints, for PINCH and TABI, the mean stretch, the median time, the spread of the runs and the
per-instance comparison.

### A new run

The chart sets are not in this repository: they are derived from other people's models, and not all of
their licences allow redistribution. To rebuild them:

1. **Download the models.**
   - Khronos glTF Sample Assets: https://github.com/KhronosGroup/glTF-Sample-Assets (the `.glb` files; we
     used the repository as of December 2026, and it grows over time).
   - Objaverse 1.0: the models listed in `bench/objaverse_sample_400.txt` (uid and path below
     https://huggingface.co/datasets/allenai/objaverse/resolve/main/).
   - Real-World Textured Things, chunk 2: https://texturedmesh.isti.cnr.it/download (the `.obj` and the
     `texmetro.json` beside it).

2. **Extract one chart set per texture**, sized in texels:

   ```bash
   mkdir -p <data dir>/bench/<source> && python3 tools/bench_charts.py <model.glb|model.obj> <data dir>/bench/<source> <name>
   ```

   `<source>` is `khronos`, `objaverse` or `rwtt`. `<name>` is the file name for Khronos (`Lantern`), the
   first 12 characters of the uid for Objaverse, and the dataset's folder name for Real-World Textured
   Things (`RWT217` for `RWT217/<model>.obj`). A model with several textures gives `<name>_t0.json`,
   `<name>_t1.json`, and so on.

3. **Apply the two selection rules of the paper:**

   ```bash
   python3 tools/bench_select.py <data dir> && python3 tools/bench_exclude.py <data dir>
   ```

   They write `bench_all.txt` (88 instances), `bench80.txt` (the 80 of the paper) and
   `bench_excluded.txt` into the data directory. The lists we obtained are in `bench/`; their columns are
   path, charts, atlas side at full size (the texture's longer side rounded down to a power of two) and
   source.

4. **Run the benchmark**, with the atlas at half the texture size as in the paper:

   ```bash
   ./run.sh bench bench/bench80.txt <data dir>
   ```

   It runs PINCH and TABI in two alternating passes and prints the same summary as above.

### How the times are measured

Every time of the paper is the median of 20 runs: two processes of 11 repeats each, the first repeat of
a process dropped because it allocates the buffers. `./run.sh bench` measures this way. `./run.sh
example` and `./run.sh one` print the best of a few repeats instead.

### The xatlas baseline

xatlas runs on the CPU and is not needed for PINCH. `tools/pack_xatlas.py` runs it on a chart set (first
`pip install xatlas==0.0.11 mapbox-earcut`).

`tools/xatlas_restart.patch` is the change to xatlas's brute-force search described in the paper's
appendix (xatlas is (c) Jonathan Young, MIT). It applies to the source package of the Python binding:

1. `pip download --no-binary :all: --no-deps xatlas==0.0.11` and unpack `xatlas-0.0.11.tar.gz`.
2. Run `patch -p1 < xatlas_restart.patch` inside its `extern/xatlas` directory.
3. Run `pip install .` at its top.

## Authors

Che-Wu Yeh, Yu-Sheng Yang and Zhu-Xun Lee, National Taiwan University.

## License

MIT, see `LICENSE`. The third-party models of the benchmark keep their own licences and are not part of
this repository.
