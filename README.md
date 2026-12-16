# PINCH

**Parallel Interactive Nesting of Charts for High-Quality GPU Texture Packing**

PINCH is a texture atlas packer that runs on the GPU (CUDA). It places the 2D charts of a 3D surface
into a fixed-size square atlas at one common scale, as large as possible. Small charts are nested into
the cavities of large ones, and many candidate packings run side by side in one kernel launch.

<p align="center">
  <img src="docs/example_tabi.png" width="46%" alt="The example packed by TABI">
  <img src="docs/example_pinch.png" width="46%" alt="The example packed by PINCH">
</p>

*The same 600 charts in a 512 x 512 atlas (`./run.sh example`). Left: TABI, scale 0.31. Right: PINCH
fills the cavities and reaches scale 0.36.*

## Results

On the paper's 80 instances (101 to 92,248 charts) on one NVIDIA GeForce RTX 5090:

| | PINCH | TABI (our re-implementation) |
|---|---|---|
| Mean stretch (lower is better) | **1.773** | 1.926 |
| Median time per instance | 4.7 ms | 2.5 ms |
| Larger scale factor on | **73 instances** (equal on 7) | 0 instances |

<p align="center">
  <img src="docs/tradeoff.png" width="70%" alt="Mean stretch against median time for five packers">
</p>

## Quick start

```bash
./build.sh
```

```bash
./run.sh example
```

The example packs `examples/synthetic_600.txt` with PINCH, TABI and Chameleon, checks every packing on
the texel grid and draws it to `out/`. Expected best scale factors: 23/64 for PINCH, 20/64 for TABI and
Chameleon, each with `overlap texels 0, texels outside 0, smallest gap between charts 3 texel(s)`.

**Requirements:** an NVIDIA GPU, CUDA toolkit 12.x (`nvcc`), g++ with OpenMP, and Python 3 with the
packages of `env/requirements.txt` for the tools.

**Without a local CUDA toolkit**, use the container (podman or docker with the NVIDIA container toolkit):

```bash
podman build -t pinch -f env/Containerfile env
```

```bash
podman run --rm --device nvidia.com/gpu=0 -v "$PWD:$PWD" -w "$PWD" pinch bash -c './build.sh && ./run.sh example'
```

With docker, replace `--device nvidia.com/gpu=0` by `--gpus all`.

## Contents

| Path | What it is |
|---|---|
| `src/pinch.cpp` | PINCH: `bin/pinch` (GPU) and `bin/pinch_cpu` (CPU, OpenMP) from one source |
| `src/tabi_gpu.cu` | Our CUDA re-implementation of the baselines TABI and Chameleon (`bin/tabi_gpu`) |
| `build.sh`, `run.sh` | Build and run scripts |
| `examples/` | A synthetic set of 600 charts |
| `bench/` | The benchmark as lists of instances (`bench80.txt` is the paper's 80) |
| `results/` | Raw result lines of the paper's main comparison |
| `tools/` | Packing checker, chart extraction, benchmark selection, run summary, xatlas baseline |
| `env/` | Container file and Python requirements |

## Usage

```bash
./run.sh one <charts.txt|charts.json> <atlas width>
```

**Input:** the number of charts, then per chart the number of vertices `m` and `m` pairs `x y`, in
texels of the original texture. **Output:** the packing as JSON in `out/` and one result line:

| Field | Meaning |
|---|---|
| `best k/64` | The largest of the 64 scale factors that fits; the stretch is 64 / k |
| `density` | Chart area over atlas area |
| `guests` | PINCH: the number of nested charts |
| `time` + `input` | PINCH: the time reported in the paper |
| `total` | TABI and Chameleon: the time reported in the paper |

The binaries can also be called directly (gutter 2, 64 scale factors, as in the paper):

```bash
PAIR_GPU=1 PAIR_REPEAT=3 bin/pinch charts.txt out.json 2048 2 64 5
```

```bash
bin/tabi_gpu charts.txt out.json 2048 2 64 full 256 5
```

```bash
OMP_NUM_THREADS=16 OMP_PROC_BIND=true bin/pinch_cpu charts.txt out.json 2048 2 64 4
```

For `tabi_gpu`, `full` selects TABI and `chameleon` selects Chameleon. `pinch_cpu` runs the CPU
counterpart of the method (mode 4), which can give another scale factor than the GPU run.

### Switches of the paper's experiments

| Experiment | Environment variable |
|---|---|
| Ablation | `PAIR_NOPAIR=1` no nesting, `PAIR_LEFT=0` no left-over fill, `PAIR_ORIENTS=<n>` orientation rules, `PAIR_NOBOUND=1` no bound on the scale range, `PAIR_FRAME=1` guests may leave the host's box |
| Time budget | `PAIR_BUDGET=<ms>` with `PAIR_AHEAD=2.6,1.2` |
| Profile by stage | `PAIR_PROF=1`, `TABI_PROF=1` |
| Device memory | `PAIR_MEM=1` |
| Time of every repeat | `PAIR_TIMES=1`, `TABI_TIMES=1` |

The full list is at the top of each source file.

## Reproducing the paper

**Check the numbers without a GPU.** The raw lines of the paper's run are included:

```bash
python3 tools/summary.py results/bench80_rtx5090.raw
```

**Run the benchmark.** The chart sets are not in this repository, because they are derived from other
people's models and not all licences allow redistribution. To rebuild them:

1. Download the models:
   [Khronos glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets) (the `.glb` files, as
   of December 2026), the [Objaverse 1.0](https://huggingface.co/datasets/allenai/objaverse) models
   listed in `bench/objaverse_sample_400.txt`, and chunk 2 of
   [Real-World Textured Things](https://texturedmesh.isti.cnr.it/download) (the `.obj` and its
   `texmetro.json`).

2. Extract one chart set per texture:

   ```bash
   mkdir -p <data dir>/bench/<source> && python3 tools/bench_charts.py <model.glb|model.obj> <data dir>/bench/<source> <name>
   ```

   `<source>` is `khronos`, `objaverse` or `rwtt`. `<name>` is the file name for Khronos (`Lantern`), the
   first 12 characters of the uid for Objaverse, and the folder name for Real-World Textured Things
   (`RWT217`).

3. Apply the paper's two selection rules, which write `bench80.txt` into the data directory:

   ```bash
   python3 tools/bench_select.py <data dir> && python3 tools/bench_exclude.py <data dir>
   ```

4. Run PINCH and TABI on the 80 instances, with the atlas at half the texture size:

   ```bash
   ./run.sh bench bench/bench80.txt <data dir>
   ```

**Timing.** Every time of the paper is the median of 20 runs: two processes of 11 repeats each, the
first repeat dropped because it allocates the buffers. `./run.sh bench` measures this way.

**xatlas.** `tools/pack_xatlas.py` runs the CPU baseline (`pip install xatlas==0.0.11 mapbox-earcut`).
`tools/xatlas_restart.patch` is the change to its brute-force search described in the paper's appendix;
the file's header says how to apply it to the source package of the Python binding
(then `pip install .` there).

## Hardware and environment of the paper

| | Main server | Second server |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5090, 32 GB | NVIDIA GeForce RTX 3090, 24 GB |
| CPU | AMD EPYC 9755 (128 cores) | 2 x AMD EPYC 9565 (72 cores each) |
| Host | Rocky Linux 8.10, NVIDIA driver 610.57.04 | Rocky Linux 9.8, NVIDIA driver 610.43.02 |
| Build | container `nvidia/cuda:12.4.1-devel-ubuntu22.04`: nvcc 12.4.131, g++ 11.4.0 | container with CUDA 12.8 |

One GPU is used. PINCH holds a median of 258 MiB of device memory on the benchmark and at most
4,088 MiB. The build targets `-arch=sm_86` (`ARCH=sm_90 ./build.sh` selects another); on a newer GPU the
driver compiles the kernels at the first run, which is slow once. Both programs are built with
`-fmad=false`, so the packings do not depend on the GPU.

## References

- TABI: Gu, Vining and Sheffer, *TABI: Tight and Balanced Interactive Atlas Packing*, Computer Graphics
  Forum 2026 (arXiv 2602.07782).
- Chameleon: Igarashi and Cosgrove, *Adaptive Unwrapping for Interactive Texture Painting*, I3D 2001.
- xatlas: Jonathan Young, https://github.com/jpcy/xatlas (MIT).

Neither TABI nor Chameleon has public code; ours is written from the papers.

## Authors

Che-Wu Yeh, Yu-Sheng Yang and Zhu-Xun Lee, National Taiwan University.

## License

MIT, see `LICENSE`. The third-party models of the benchmark keep their own licences and are not part of
this repository.
