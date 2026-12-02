# LeLabs-GNINA-arm64

GNINA built for aarch64 + CUDA 13, sm_121 / GB10, NVIDIA DGX Spark: Dockerfiles and build patches.

This is **the ARM build of GNINA, not a fork of it.** [GNINA](https://github.com/gnina/gnina) is written and
maintained by the Koes lab at the University of Pittsburgh. This repository only makes it compile and run on a chip
it was not set up for. We changed build configuration in two CMake files and nothing else: no source code, scoring
function, search, or neural-network model is modified, and GNINA's own test suite passes unmodified.

**Two things stop GNINA compiling on aarch64**, and getting past them is all this repository does: nvcc cannot parse
GCC 13's `arm_neon.h`, which the bundled Eigen 3.2 pulls in, and libmolgrid's `-Werror` turns a boost::python
warning into a build failure. The CUDA architecture flags — the thing a reader would reasonably assume was the
problem — are **not** a blocker; see [What actually stops the build](#what-actually-stops-the-build-and-what-does-not).

**Recipe only.** This repository contains Dockerfiles, two small patches, and a validation script. It does not
distribute a built image or any model weights; the build fetches GNINA, libmolgrid and OpenBabel from their upstream
repositories at pinned commits.

## What is pinned

| component | source | version |
|---|---|---|
| base image | `nvidia/cuda:13.0.1-devel-ubuntu24.04` | digest `sha256:7d2f6a8c2071d911524f95061a0db363e24d27aa51ec831fcccf9e76eb72bc92` |
| PyTorch (for libtorch) | `download.pytorch.org/whl/cu130` | `torch==2.9.1+cu130` (manylinux_2_28_aarch64) |
| GNINA | github.com/gnina/gnina | `0002d8b` + `patches/0001` |
| libmolgrid | github.com/gnina/libmolgrid | `e11f058` + `patches/0002` |
| OpenBabel | github.com/dkoes/openbabel (fork the GNINA README asks for) | `1439c69abcb9107c090a13732c8cd75f971f0a46` |

## Build

```
docker build --memory 40g --memory-swap 40g -f Dockerfile.deps  -t gnina-deps:arm64-cuda13 .
docker build --memory 40g --memory-swap 40g -f Dockerfile.gnina -t gnina:arm64-cuda13-sm120 .
```

Run:

```
docker run --rm --gpus all -v "$PWD":/data gnina:arm64-cuda13-sm120 \
  gnina -r rec.pdb -l lig.sdf --autobox_ligand lig.sdf -o out.sdf
```

Validate on your machine: `scripts/validate.sh` (needs the GPU; prints everything listed under MEASURED below).

## What actually stops the build, and what does not

**Two things block compilation on aarch64. They are the reason this repository exists.**

1. **nvcc cannot parse GCC 13's `arm_neon.h`.** GNINA bundles Eigen 3.2, which includes `arm_neon.h` whenever NEON
   is available, so every `.cu` file that reaches `splines.h` → `Eigen/Core` fails with
   `error: identifier "float16x4x2_t" is undefined`. Fixed by defining `EIGEN_DONT_VECTORIZE` on aarch64. Eigen
   vectorisation is used only by the spline setup code, and the define is applied to host and device alike so the
   Eigen ABI stays identical across translation units.
2. **libmolgrid builds with `-Werror`,** and boost::python's `extract.hpp` raises `-Wmaybe-uninitialized` under
   GCC 13 on aarch64, which kills `python/bindings_grids.cpp.o`. Fixed by dropping `-Werror`; the warning is still
   printed.

**What is NOT a blocker, stated plainly because it is the obvious guess:** the CUDA architecture flags. nvcc 13.0's
`-arch=all-major` already includes sm_120, so upstream's handling would produce a working binary on this card. The
remaining changes make the architecture list **selectable** rather than hardcoded to `all-major`, which saves build
time and image size and lets the build target one architecture:

- `patches/0001` also adds Blackwell (`10.0;12.0;12.0+PTX`) to the default `TORCH_CUDA_ARCH_LIST` for CUDA ≥ 13, and
  replaces the hardcoded `CMAKE_CUDA_ARCHITECTURES "all-major"` with a settable `GNINA_CUDA_ARCHITECTURES` (the
  hardcoded value silently discarded any command-line setting).
- `patches/0002` likewise sets libmolgrid's architecture to `120`, which its own hardcoded `all-major` had ignored.

Both patches touch **only `CMakeLists.txt`**, and each patch file opens with a description of every change. No
source code, scoring function, search routine or network is modified.

The GB10 is compute capability 12.1 (sm_121) and runs sm_120 code; the build targets sm_120.

## MEASURED (on an NVIDIA DGX Spark, GB10, driver 580.173.02)

Produced by `scripts/validate.sh` on an image built from a clean export of this repository with `docker build
--no-cache` (both stages), in a scratch directory with nothing else in it. The only cached layer was the
digest-pinned base image itself. `VALIDATION PASSED`; the script's exit status was 0.

- **Device code:** `cuobjdump --list-elf` on the `gnina` binary lists only sm_120 code; torch reports the GB10 with
  capability (12, 1), and the CNN scoring path runs on the GPU.
- **Upstream tests:** `test_gnina.py`, `test_min.py`, `test_cnn.py` and `test_flex.py` from GNINA's own test directory
  all exit 0. Upstream's regression assertion holds (`Affinity: -8.08648` < -8, `CNNaffinity: 5.61786` > 5).
- **GPU vs CPU:** the same inputs scored with and without `--no_gpu` give identical empirical scores, and CNN scores
  that agree to about 1e-4 (the difference is floating-point reduction order).
- **Redocking GNINA's test complexes** (`--seed 0`, RMSD of poses vs the crystal ligand by `obrms`, heavy atoms):
  184L top pose 0.689534 Å; 3ROD top pose 0.541437 Å; 10GS top pose 2.57846 Å with a 1.01126 Å pose among the nine
  returned.
  These are three single redocks, not a benchmark of GNINA's accuracy.
- GNINA's C++/CUDA unit tests (`gninacheck`, GPU kernels vs CPU reference) also pass, but they need the build tree,
  which the image deletes. Rebuild with the tests if you want to repeat that check.

## READ, not measured

- That nvcc 13.0's `-arch=all-major` includes sm_120 is read from nvcc's documentation and `ptxas --help`, not
  demonstrated by building GNINA that way here. See "What actually stops the build" above.
- An `sm_121`-native build is accepted by nvcc 13.0 but is untested here.
- No performance figures are given. GPU throughput on a shared machine depends on what else is using the GPU, and we
  have no measurement taken under controlled conditions.

## Licences

Files in this repository (Dockerfiles, patches, script, README) are released under **Apache-2.0** (`LICENSE`),
matching the Apache-2.0 option of GNINA's dual licence. The software the build fetches keeps its own licences:
GNINA (Apache-2.0 / GPL-2.0, dual), libmolgrid (Apache-2.0), OpenBabel (GPL-2.0), Boost (BSL-1.0), Eigen (MPL-2.0),
glog and protobuf (BSD-3-Clause), jsoncpp (MIT / public domain), libtorch (BSD-3-Clause), and the NVIDIA CUDA and
cuDNN components under NVIDIA's licence terms. GNINA's bundled network weights are covered by the GNINA repository's
licence. A built image combines all of these, including GPL-2.0 OpenBabel; that is one reason this repository
distributes the recipe and not an image.

## Credit

GNINA, libmolgrid, and the OpenBabel fork used here are by the Koes lab (David Koes and colleagues, University of
Pittsburgh). OpenBabel itself is by the Open Babel project. Please cite GNINA as its authors ask in the
[GNINA README](https://github.com/gnina/gnina).

If this saved you a build, a star helps other GB10 / DGX Spark users find it.
