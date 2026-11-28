# LUMI quickstart: the ITER ICRH case, end to end

**What this is.** The shortest reliable path to one synthetic IR image of the ITER ICRH antenna
sector on LUMI, for the demonstration *"we can run the full irflow case on LUMI"*. It is the
narrow companion to [`HPC_BUILD_LUMI.md`](HPC_BUILD_LUMI.md), which remains the reference for
everything out of scope here (OpenFOAM, ElmerFEM, the WEST cases, the GPU port, LUMI policy
detail, troubleshooting by error message).

**What you need.** A LUMI project with LUMI-C core-hours, a pure-Python environment
(numpy / scipy / pyvista / **raysect 0.9.1** / **opencv-python-headless<5**), the irflow repo,
and **19 MB of prepared input data**. Nothing else.

**What you will get.** A 1280 × 1024 brightness-temperature image of the sector, written as
`OpticalModel/images.pvd`, from a chain that takes ~15 min on 16 cores.

> **The one thing to understand before reading further: the ITER case does not use riptrace.**
> It reads heat flux that SMARDDA already computed. No riptrace, no `io_utils`, no OpenFOAM, no
> ElmerFEM, no MPI, no GPU, no compiler. [Section 1](#1-why-this-is-the-short-path) proves it
> from the code. Riptrace is [Stage 2](#8-stage-2-optional--riptrace-on-lumi) and is **optional**.

---

## Table of contents

- [0. Total prerequisites](#0-total-prerequisites)
- [1. Why this is the short path](#1-why-this-is-the-short-path)
- [2. Placeholders you must fill](#2-placeholders-you-must-fill)
- [3. Stage 1 — the Python environment](#3-stage-1--the-python-environment)
- [4. Stage 1 — the code and the 19 MB of data](#4-stage-1--the-code-and-the-19-mb-of-data)
- [5. Stage 1 — the paths you must edit](#5-stage-1--the-paths-you-must-edit)
- [6. Stage 1 — run it](#6-stage-1--run-it)
- [7. Verification ladder](#7-verification-ladder)
- [8. Stage 2 (optional) — riptrace on LUMI](#8-stage-2-optional--riptrace-on-lumi)
- [9. Discrepancies found between docs and code](#9-discrepancies-found-between-docs-and-code)
- [10. What is UNVERIFIED here](#10-what-is-unverified-here)

---

## 0. Total prerequisites

Everything needed for the demonstration, and nothing more.

| Kind | Item | Detail |
|---|---|---|
| Access | LUMI account + project | `<<PROJECT_ID>>`, with **LUMI-C** core-hours (`small`, `debug`) |
| Access | Outbound network from a login node | for `git clone`, `pip`/conda. See [big runbook §2](HPC_BUILD_LUMI.md#2-before-you-start-confirm-these-on-lumi) check 7 |
| Software | Python **≥ 3.10** | reference environment: 3.11.5. With 3.11+ no `tomli` is needed |
| Software | `numpy` (**2.x**), `scipy`, `pyvista` | the three `pyproject.toml` dependencies (plus `tomli` below 3.11) |
| Software | **`raysect==0.9.1`** | the optical backend. Not in `pyproject.toml`. Must pair with numpy 2 — see [big runbook §8](HPC_BUILD_LUMI.md#8-raysect-numpy-and-opencv-the-version-traps) |
| Software | **`opencv-python-headless<5`** | **hard requirement for any raysect run**, pinhole included (§9, item 2) |
| Software | `pytest` | only for rung 1 of the ladder (`pip install -e ".[test]"`) |
| Code | `irflow`, branch `main` | pure Python, `src/` layout, **no compiled parts** |
| Data | `iter_icrh_shift10cm_heat_flux.vtp` | **19 MB**, one file. Optionally also `...shift0cm...` (18.6 MB) |
| Data | the enclosure mesh | **none to copy** — `make_enclosure.py` generates it at run time |
| Storage | `/scratch/project_<<PROJECT_ID>>/$USER` | all outputs. Never `$HOME`, never the repo |

**Explicitly NOT needed:** riptrace / `riptrace_py`, `io_utils`, OpenFOAM, ElmerFEM, `h5py`,
`mpi4py`, a C++ compiler, CMake, ROCm/HIP, any GPU, more than one node.

Measured reference environment on the ITER SDCC cluster, where the numbers in this document
come from:

```
Python 3.11.5   numpy 2.2.5   scipy 1.13.0   pyvista 0.49.2   raysect 0.9.1   cv2 4.14.0
-> 187 passed, 2 warnings in 8.13s
```

---

## 1. Why this is the short path

Verified by reading the code on 2026-11-28:

1. **The ITER driver's FLT step is the `gyrohit` backend, not riptrace.**
   `cases/iter_icrh/smardda_simple1d_raysect.py:206-211` builds
   `FieldLineTracing(..., backend_code="gyrohit", config={"target_mesh_path": ..., "target_mesh_type": "vtk"})`.
   The chain is then `simple1d` (`backend_code` on line 215) and `raysect` (line 243).

2. **The `gyrohit` backend only reads a VTK file.** `src/irflow/backends/flt/gyrohit.py` is 57
   lines: it calls `irflow.io.vtk.load_heat_flux(path, array_name="Heat-flux[W/m^2]")` (pyvista)
   and raises `NotImplementedError` if you give it a shadow mesh or an equilibrium. It does not
   run GYROHIT, and it imports nothing outside irflow + pyvista.

3. **`io_utils` is not imported anywhere in `src/`.** `grep -rn io_utils src/` returns nothing;
   the only hits in the repo are prose in `cases/`. The third-party top-level imports in the
   whole package are exactly `cv2`, `numpy`, `pyvista`, `raysect`, `scipy`, `riptrace_py` — and
   `riptrace_py` is imported **lazily**, only by the riptrace FLT backend, which this case never
   instantiates.

4. **The heat flux is precomputed.** It comes from existing SMARDDA runs, already merged into
   one target surface by `cases/iter_icrh/make_target.py`.

5. **The thermal step is `simple1d`** — vectorised NumPy, one 1D slab per triangle, steady here,
   so there is exactly one temperature field and one image. No external solver.

Consequence: Stage 1 is a pip install and a 19 MB file copy. **Stage 1 alone satisfies the
project goal.**

---

## 2. Placeholders you must fill

| Placeholder | What | How to get it |
|---|---|---|
| `<<PROJECT_ID>>` | LUMI project number, e.g. `465001234`. Fixes `--account=project_<<PROJECT_ID>>`, `/project/project_<<PROJECT_ID>>`, `/scratch/project_<<PROJECT_ID>>` | `lumi-workspaces` on a login node |
| `<<PARTITION>>` | that your allocation covers `small` and `debug` on LUMI-C | `lumi-allocations`; `sinfo -s` |
| `<<LUMI_STACK>>` | the software-stack version to load, e.g. `LUMI/25.03` | `module avail LUMI`, take the one marked `(D)` — **never guess** |
| `<<DATA_DIR>>` | where you put the 19 MB `.vtp` on LUMI. Recommended `/scratch/project_<<PROJECT_ID>>/data/iter_icrh` | you choose |
| `<<RIPTRACE_URL>>` | **Stage 2 only.** riptrace clone URL — Bitbucket `lecad-peg/riptrace`, needs access | **ask the user**; it is not recorded in either repo |

Set the derived paths once:

```bash
export PROJID=<<PROJECT_ID>>
export SBATCH_ACCOUNT=project_$PROJID
export SRC=/project/project_$PROJID/irflow-src
export SCRATCH_DIR=/scratch/project_$PROJID/$USER
export DATA_DIR=/scratch/project_$PROJID/data/iter_icrh
mkdir -p "$SRC" "$SCRATCH_DIR" "$DATA_DIR"
```

Filesystem rationale, quotas and the "no backups" warning are in
[big runbook §4](HPC_BUILD_LUMI.md#4-where-to-put-things-the-lumi-filesystems). The rule that
matters: **source on `/project`, every output on `/scratch`, nothing on `/users`** (20 GB /
100k inodes). Scratch is project-lifetime and *may* be auto-cleaned — copy anything worth
keeping off it.

---

## 3. Stage 1 — the Python environment

Both routes and the reasoning behind them are
[big runbook §5](HPC_BUILD_LUMI.md#5-the-python-environment-on-lumi); CSC discourage large
pip/venv trees on Lustre, so the container is preferred. Below is only what this case needs,
ready to paste. Note the dependency set is **smaller than the big runbook's**: no `h5py`, and
no compiler, because nothing here is compiled.

### Route A (recommended): a `cotainr` container

```yaml
# $SRC/irflow_iter_env.yml  -- Stage 1 dependency set, nothing more
name: irflow
channels:
  - conda-forge
dependencies:
  - python=3.11          # 3.11 -> stdlib tomllib, so no tomli needed
  - numpy>=2
  - scipy
  - pyvista
  - pytest
  - pip
  - pip:
      - raysect==0.9.1            # pairs with numpy 2
      - opencv-python-headless<5  # cv2.undistortPointsIter
```

```bash
module load CrayEnv
module load cotainr
cotainr build /project/project_$PROJID/containers/irflow.sif \
        --system=lumi-c \
        --conda-env=$SRC/irflow_iter_env.yml \
        --accept-licenses
```

irflow itself is **not** installed into the image (it is read-only). Put its `src/` on
`PYTHONPATH` — equivalent to an editable install for everything this case does, and it adds
zero files to Lustre:

```bash
export CONTAINER=/project/project_$PROJID/containers/irflow.sif
export BINDS="-B /project/project_$PROJID -B /scratch/project_$PROJID"
export PYTHONPATH=$SRC/irflow/src:$PYTHONPATH

singularity exec $BINDS $CONTAINER python3 -c \
  "import numpy,scipy,pyvista,raysect,cv2,irflow; print(numpy.__version__, raysect.__version__, cv2.__version__, irflow.__file__)"
```

> Containers see **neither `/scratch` nor `/project`** unless you bind them — bind both, every
> time.

### Route B (fallback): `cray-python` + a venv

```bash
module load <<LUMI_STACK>> partition/C      # NOT `module --force purge`
module load cray-python
python3 -V                                   # must be >= 3.10
python3 -c "import numpy; print(numpy.__version__)"   # <- this decides your raysect pin
python3 -m venv --system-site-packages /project/project_$PROJID/irflow-venv
source /project/project_$PROJID/irflow-venv/bin/activate
python -m pip install -U pip wheel
pip install -e "$SRC/irflow[test]"
pip install "raysect==0.9.1" "opencv-python-headless<5" pyvista
```

**If `cray-python` ships numpy 1.x, install `raysect==0.8.1` instead** — the two valid pairs
are (raysect 0.9.1 + numpy 2) and (raysect 0.8.1 + numpy 1), with no mixed option. Details and
the exact error message: [big runbook §8](HPC_BUILD_LUMI.md#8-raysect-numpy-and-opencv-the-version-traps).

---

## 4. Stage 1 — the code and the 19 MB of data

```bash
git clone <irflow URL> $SRC/irflow        # branch main
# external/raysect and external/io_utils are NOT needed for this case -- skip them
```

### Data, route 1 (recommended): copy the prepared target

The chain reads a **prepared merged `.vtp`**, not the raw SMARDDA files. On the ITER SDCC
cluster:

| File | Size | Contents |
|---|---|---|
| `/scratch/users/brankm/irflow_iter_icrh/iter_icrh_shift10cm_heat_flux.vtp` | **19 MB** | 819 492 triangles, 420 854 nodes, cell arrays `Heat-flux[W/m^2]` and `body_id` (0 = FWP, 1 = ICRH) |
| `/scratch/users/brankm/irflow_iter_icrh/iter_icrh_shift0cm_heat_flux.vtp` | 18.6 MB | the baseline equilibrium, optional |

**19 MB is all the data the demonstration needs.** From the ITER SDCC login node:

```bash
rsync -av --progress \
  /scratch/users/brankm/irflow_iter_icrh/iter_icrh_shift10cm_heat_flux.vtp \
  <user>@lumi.csc.fi:/scratch/project_<<PROJECT_ID>>/data/iter_icrh/

# or both shifts:
rsync -av --progress \
  /scratch/users/brankm/irflow_iter_icrh/iter_icrh_shift{0,10}cm_heat_flux.vtp \
  <user>@lumi.csc.fi:/scratch/project_<<PROJECT_ID>>/data/iter_icrh/

# verify on LUMI
ls -l /scratch/project_$PROJID/data/iter_icrh/
md5sum /scratch/project_$PROJID/data/iter_icrh/*.vtp   # compare with the source side
```

### Data, route 2 (only if route 1 is unavailable): rebuild on LUMI

`make_target.py` builds the `.vtp` from the raw SMARDDA VTKs in
`/home/ITER/brankm/smiter/study/icrh_antenna/flt_results/results/`. Three things make this the
worse option:

- **~2.9 GB, and you need all ten files, not two.** `consensus_points_mm()` takes the
  element-wise median of the node coordinates over **all five** shift files (0, 4, 6, 8, 10 cm)
  to repair a handful of nodes whose `x` coordinate SMARDDA's ASCII writer mangles — one node
  is displaced by 0.7 m, which a ray tracer turns into a view-blocking sliver. So the copy is
  5 × ~410 MB (FWP) + 5 × ~161 MB (ICRH).
- The sources are in **millimetres** and the flux array `q_ss_and_elm_perp` is in **MW/m²**;
  `make_target.py` applies the `1e-3` and `1e6` conversions. Do not hand-roll them.
- Each of the five profile arrays appears **eight times** per file (an appending writer run
  eight times); VTK keeps the last block, which is why this is harmless.

```bash
rsync -avL --progress \
  /home/ITER/brankm/smiter/study/icrh_antenna/flt_results/results/{FWP8_18,icrh}_elm_shift*cm.vtk \
  <user>@lumi.csc.fi:/scratch/project_<<PROJECT_ID>>/data/iter_icrh_raw/
# then on LUMI, after editing SOURCE_DIR and OUTPUT_DIR (section 5):
python3 $SRC/irflow/cases/iter_icrh/make_target.py --shift 10
```

Use `-L` — the sources are symlinks to extension-less assets. Expect the script to print the
repaired nodes, the per-body triangle counts and peak fluxes, and the total power.

### The enclosure: nothing to copy

`make_enclosure.py` generates the closed shell (**8 928 triangles**, two coaxial cylinders plus
two annular lids) the first time the driver asks for it. It is a *radiometric* boundary, not a
model of the vessel: without it the two SMARDDA bodies float in a cold void and, with an
88 %-reflective surface, the whole image comes out ~45 K low.

---

## 5. Stage 1 — the paths you must edit

The driver and its helpers hold their paths as **module constants with no CLI override**. Four
lines, three files:

| File | Line | Constant | Change it to |
|---|---|---|---|
| `cases/iter_icrh/smardda_simple1d_raysect.py` | 74 | `ROOT_DIR = "/scratch/users/brankm/irflow_studies"` | `/scratch/project_<<PROJECT_ID>>/<user>/irflow_studies` |
| `cases/iter_icrh/make_target.py` | 67 | `OUTPUT_DIR = Path("/scratch/users/brankm/irflow_iter_icrh")` | `<<DATA_DIR>>` — **this is where the driver looks for the `.vtp`** |
| `cases/iter_icrh/make_enclosure.py` | 55 | `DEFAULT_PATH = Path("/scratch/users/brankm/iter_icrh_enclosure/coarse_enclosure.vtk")` | any writable scratch path; the driver calls `enclosure_file()` with no argument, so this must be writable |
| `cases/iter_icrh/make_target.py` | 65 | `SOURCE_DIR` | only for data route 2 |

`target_file(shift)` is `OUTPUT_DIR / f"iter_icrh_shift{shift}cm_heat_flux.vtp"`, so the copied
file name must stay exactly as it is.

Two more operational notes:

- The driver does `import optical` / `from make_enclosure import ...` / `from make_target import ...`
  as **top-level modules**. Python puts the script's own directory on `sys.path[0]`, so running
  it by absolute path works from any cwd — but do not copy the driver away from its siblings.
- `IRFlow(..., overwrite=True)`: a rerun with the same settings **clobbers** the previous case
  directory. Use `--tag` to keep runs apart.

---

## 6. Stage 1 — run it

### The flags that exist

Read from the driver's `argparse`:

| Flag | Default | Meaning |
|---|---|---|
| `--shift {0,4,6,8,10}` | `0` | separatrix shift [cm] of the equilibrium; picks the input `.vtp` |
| `--thickness FLOAT` | `25.0` | tungsten slab thickness [mm] |
| `--optical {off,preview,full}` | `preview` | skip the render / cheap smoke render / production render |
| `--processes INT` | `2` | raysect worker processes. **Set it equal to `--cpus-per-task`** |
| `--enclosure {none,shell}` | `shell` | closed shell around the sector, or the cold-void lower bracket |
| `--pixels NX NY` | `1280 1024` | detector size, columns then rows |
| `--emissivity FLOAT` | `0.12` | grey band emissivity of **every** surface in frame; reflectivity = 1 − this |
| `--pixel-samples INT` | `10` | rays per pixel |
| `--max-reflections INT` | derived | if omitted: `5` with `--enclosure none`, else the N reaching 99 % of the closed-cavity radiance — **36** at ε 0.12 (55 / 89 / 151 at 0.08 / 0.05 / 0.03) |
| `--tag STR` | `""` | extra suffix on the case directory |

`--optical preview` **ignores** `--pixel-samples` and `--max-reflections` (it forces 1 sample,
0 reflections) and quarters `--pixels` in each direction, so the default preview is
**320 × 256**, not the "32x40" the docstring claims (§9, item 4).

`assumed_emissivity` is fixed at **1.0**: every image is a *brightness* temperature on one
scale, directly comparable with published black-body-converted maps. It is deliberately not
tied to `--emissivity`.

### Fast smoke run — proves the install

On a login node this is borderline; prefer a `debug` job (30 min cap).

```bash
srun --account=project_$PROJID --partition=debug --time=00:15:00 \
     --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=32G \
     singularity exec $BINDS $CONTAINER python3 \
       $SRC/irflow/cases/iter_icrh/smardda_simple1d_raysect.py \
       --shift 10 --optical preview --processes 16 --tag smoke
```

Expected: well under 2 minutes. (Anchor from the SDCC runs: the FLT read + `simple1d` + three
tiny renders took **37 s on 4 cores**; the FLT read + `simple1d` alone is **~12 s** for
819 492 triangles.) Good output:

```
Created .../ITER_ICRH_shift10cm_enclosed_preview_smoke
Gyrohit: reading heat fluxes from target mesh.
Saved result of 'iter_icrh_shift10cm_smardda'  to .../FieldLineTracing/heat_flux.vtp
Saved result of 'iter_icrh_shift10cm_simple1d' to .../ThermalModel/temperature.pvd
Raysect: rendering image 1/1 (t = 0.0 s)
Saved result of 'iter_icrh_shift10cm_ir_camera' to .../OpticalModel/images.pvd
```

The preview's background reads ~308 K rather than 383 K — that is correct, not a bug: with
`max_reflections = 0` a ray leaving the surface returns zero, so a closed ε-0.12 cavity reads
`1 − (1 − ε)^(N+1)` of its radiance. Nothing about the preview image is physically meaningful;
it tests wiring only.

### The demonstration run

```bash
sbatch --chdir=$SRC/irflow/cases/iter_icrh run_irflow_iter.slm \
       --shift 10 --optical full --processes 16
```

`run_irflow_iter.slm`, container route (venv route: swap the two marked lines, per
[big runbook §15.2](HPC_BUILD_LUMI.md#152-venv-route--the-two-lines-that-differ)):

```bash
#!/bin/bash -l
# One irflow ITER ICRH case on one LUMI-C node. All output to /scratch.
#SBATCH --job-name=irflow_iter_icrh
#SBATCH --account=project_<<PROJECT_ID>>
#SBATCH --partition=small                 # LUMI-C, billed by core, max 4 nodes / 3 days
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16                # <= 128 on LUMI-C
#SBATCH --mem=32G                         # 2 GB/core -> no memory billing surcharge
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/project_<<PROJECT_ID>>/%u/irflow/logs/%x-%j.out

set -euo pipefail

PROJID=<<PROJECT_ID>>
SRC=/project/project_$PROJID/irflow-src
SCRATCH_DIR=/scratch/project_$PROJID/$USER
CONTAINER=/project/project_$PROJID/containers/irflow.sif      # container route
BINDS="-B /project/project_$PROJID -B /scratch/project_$PROJID"

export PYTHONPATH="$SRC/irflow/src:${PYTHONPATH:-}"           # container route (no pip -e)
export PYTHONNOUSERSITE=1

# Never let a library size itself from the node's 128 cores
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

# $HOME is 20 GB / 100k inodes and may not be bound into the container
export XDG_CACHE_HOME="$SCRATCH_DIR/.cache"
export MPLCONFIGDIR="$SCRATCH_DIR/.mplconfig"
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$SCRATCH_DIR/irflow/logs"

echo "Host $(hostname), ${SLURM_CPUS_PER_TASK:-?} cores, started $(date)"
srun singularity exec $BINDS "$CONTAINER" python3 \
     "$SRC/irflow/cases/iter_icrh/smardda_simple1d_raysect.py" "$@"
echo "Finished $(date)"
# Afterwards: sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,MaxRSS,State
```

**Match three numbers: `--cpus-per-task`, `OMP_NUM_THREADS`, and raysect's `--processes`.**
raysect's default is every CPU of the node — 128 on LUMI-C, an 8× oversubscription on `small`.

### Expected cost and output

Two configurations, measured on 16 ITER SDCC cores (LUMI-C EPYC 7763 may differ; treat these as
the order of magnitude, not a promise):

| Configuration | Wall time | Memory | Image |
|---|---|---|---|
| FLT read + `simple1d` only (`--optical off`) | **~12 s** | small | — |
| `--pixels 205 250 --pixel-samples 20 --max-reflections 36`, shell | **1 min 37 s** | ~0.5 GB/process | 100 % of pixels see geometry, median **380.03 K**, max **489.66 K** |
| **`--optical full`, 1280 × 1024, 10 samples, N = 36 (default)** | **14 min 18 s** | **8.6 GB** peak | median **380.27 K**, max **498.34 K** |

The 14 min 18 s is re-confirmed from SDCC job `1335523`'s log; the image statistics and the
205 × 250 row are from the SDCC session record and were not re-measured while writing this.

Output tree (`--shift 10`, defaults, no tag):

```
<ROOT_DIR>/ITER_ICRH_shift10cm_enclosed/
├── FieldLineTracing/heat_flux.vtp
├── ThermalModel/temperature.pvd   +  temperature/temperature_0000.vtp
└── OpticalModel/images.pvd        +  images/image_0000.vti
```

One time step, so one `.vtp` and one `.vti` — this case is nowhere near the file-count or size
problems the big runbook warns about for transient WEST runs.

### The physics check that does not depend on resolution

`simple1d` steady is analytic: `T = 383.15 + q · 0.025 / 174` (25 mm of tungsten,
k = 174 W m⁻¹ K⁻¹, back face at the 110 °C coolant). For `--shift 10`, verified directly from
the input `.vtp`:

| Quantity | Value |
|---|---|
| Triangles / nodes | 819 492 / 420 854 |
| FWP (`body_id` 0) peak flux → T | 2.0775 MW/m² → **681.65 K** |
| ICRH (`body_id` 1) peak flux → T | 2.3055 MW/m² → **714.41 K** |
| Background (unloaded triangles) | **383.15 K** |

**If the thermal step prints `cell T max 714.41 K` with a 383.15 K floor, the FLT input, the
units and the whole chain up to the optics are right.** Use `temperature_source = "cell"` — the
driver sets it — because node averaging smears the narrow ICRH ledge peak by tens of kelvin
(node max 672.32 K against the cell 714.41 K).

---

## 7. Verification ladder

Climb it in order. Each rung either passes or tells you exactly what is missing.

### Rung 0 — the test suite (no external code, no data)

```bash
cd $SRC/irflow && singularity exec $BINDS $CONTAINER python3 -m pytest -q
# venv route:  python -m pytest -q
```

Expect **`187 passed`** in under ~10 s. It needs no solver, no GPU and **no input data at all**.

- `ModuleNotFoundError: No module named 'cv2'` → `opencv-python-headless<5` is missing; it is
  mandatory, not optional.
- `ValueError: numpy.dtype size changed ... Expected 96 from C header, got 88` → raysect 0.8.1
  on numpy 2. Install `raysect==0.9.1`.
- `AttributeError: module 'cv2' has no attribute 'undistortPointsIter'` (7 tests) → OpenCV 5.
  Pin `<5`.
- `ModuleNotFoundError: No module named 'irflow'` inside the container → `PYTHONPATH` is not
  exported into the `singularity exec`, or you bound only one of `/project` and `/scratch`.

### Rung 1 — the imports, in the environment the job will use

```bash
singularity exec $BINDS $CONTAINER python3 -c \
 "import numpy,scipy,pyvista,raysect,cv2,irflow; \
  print(numpy.__version__, raysect.__version__, cv2.__version__); print(irflow.__file__)"
# expect something like: 2.2.5 0.9.1 4.14.0
#                        /project/project_<ID>/irflow-src/irflow/src/irflow/__init__.py
```

### Rung 2 — the fast ITER run

The smoke run of [§6](#fast-smoke-run--proves-the-install). Good = the five-line log above, a
`ThermalModel/temperature.pvd`, an `OpticalModel/images.pvd`, and `cell T max 714.41 K`.

- `FileNotFoundError` on the `.vtp` → `make_target.OUTPUT_DIR` still points at the SDCC path
  (§5), or the file was renamed in transfer.
- `ValueError` listing missing/unknown config keys with "did you mean …?" → irflow's config
  validator; you edited a config dict. Fix the key, do not loosen the check.
- A write error under `/scratch/users/...` → `ROOT_DIR` or `make_enclosure.DEFAULT_PATH` was
  not updated.

### Rung 3 — the demonstration run

`--optical full --processes 16`. Good = ~15 min, `MaxRSS` ≈ 9 GB, one `image_0000.vti`, and a
brightness-temperature range close to the table in [§6](#expected-cost-and-output). Report wall
time, `MaxRSS` from `sacct`, the heat-flux peaks, the temperature range, the image range, and
`lumi-allocations` cost.

---

## 8. Stage 2 (optional) — riptrace on LUMI

> **The ITER demonstration does not need any of this.** Stage 2 matters only if you also want
> in-house field-line tracing to run on LUMI. It is the hardest part of the whole deployment —
> the only compiled component, with the most site-specific failure modes. Do Stage 1 first and
> confirm it passes rung 3.

**CPU/OpenMP only.** riptrace's GPU path is alpaka + CUDA, and LUMI is AMD MI250X.
`riptrace/CMakeLists.txt:4-5` declares `project(riptrace LANGUAGES C CXX CUDA)` whenever
`BUILD_ALPAKA3_GPU=ON`, regardless of `RIPTRACE_ALPAKA3_ACC=hip`, and `CMAKE_HIP_ARCHITECTURES`
appears in **no** CMake file — so the documented HIP path cannot configure without `nvcc`,
which LUMI does not have. Full analysis and the scope of a port:
[big runbook §10](HPC_BUILD_LUMI.md#10-riptrace-on-lumi-g-a-porting-task-not-a-build-step).

**Clone.** `<<RIPTRACE_URL>>` — the remote is Bitbucket `lecad-peg/riptrace` and needs access;
**ask the user for the URL**, it is recorded in neither repo. Then follow riptrace's own
`README.md` → *"Full rebuild from scratch"*:

```bash
cd $SRC/riptrace
git submodule update --init --recursive        # pybind11, YAFLT, io_utils
rm -rf build/ build_*/ riptrace_py/riptrace.cpython-*.so
./compile_cpu.sh                               # CPU only; no CUDA, no alpaka
```

`compile_cpu.sh` sources `scripts/env.sh` (a shim forwarding to the repo-root `env.sh`), needs
an importable `pybind11`, configures
`-DCMAKE_BUILD_TYPE=Release -DUSE_MPI=OFF -DBUILD_PYTHON_MODULE=ON -DBUILD_RUNNER=ON` with
Ninja, stages the `.so` into `riptrace_py/`, and finishes with
`pip install -e . --no-build-isolation`.

**Verify**, per the README:

```bash
python3 -c "import riptrace; print([f for f in dir(riptrace) if not f.startswith('_')])"
# README expects ['FLTNumericalParameters','Output','run','run_minimal','run_serial','trace']
# the current build also exports 'trace_lines' -- harmless, not a bad build
python3 -c "import riptrace, io_utils; print(riptrace.__file__); print(io_utils.__file__)"
python3 -c "from riptrace_py.riptrace_case import RipTraceCase; print('ok')"
```

Do **not** use `riptrace.available_backends` as a check (the README and `setup_eessi_py.sh` do):
the current build has no such attribute. Use `riptrace_py.capabilities`.

### The LUMI-specific traps, each from an existing script

`env_eessi.sh` / `build_eessi.sh` / `setup_eessi_py.sh` are an existing **EESSI/CVMFS build for
Vega** — the closest precedent for a module-stack build, and worth reading in full. Do not run
them on LUMI (they initialise EESSI 2023.06 and pin a site CUDA 12.6 toolkit), but take these
lessons:

1. **Lmod shadowing — the one most likely to recur.** `env_eessi.sh`'s own comment: *"The site's
   login environment defines its own `module` command and pre-loads /cvmfs/sling.si modules, so
   `module load` after the EESSI init silently resolved to the site tree."* It therefore
   `unset -f module ml`, clears `MODULEPATH LOADEDMODULES _LMFILES_ MODULESHOME LMOD_CMD`, every
   `EB{ROOT,VERSION,DEVEL}*` variable, and `LD_LIBRARY_PATH CPATH LIBRARY_PATH PYTHONPATH
   CMAKE_PREFIX_PATH PKG_CONFIG_PATH`, and sets `LMOD_IGNORE_CACHE=1` because a stale per-user
   Lmod cache from another stack version breaks resolution. On LUMI the equivalent discipline
   is: `module load <<LUMI_STACK>> partition/C`, then **`module list` to confirm what actually
   loaded**. Never `module --force purge` on LUMI — it unloads modules the system needs. See
   [big runbook §18, "Lmod shadowing"](HPC_BUILD_LUMI.md#lmod-shadowing-site-modules-win-over-a-cvmfs-stack).
2. **Build inside a job.** `compile_cpu.sh` uses `-j"$(nproc)"`, which reports the node's
   128 cores on LUMI-C, not `--cpus-per-task`. LUMI terminates login-node fair-use violations
   without warning.
3. **`export PYTHONNOUSERSITE=1`** (as `env_eessi.sh` does) so a stale `~/.local` riptrace
   cannot shadow the new build — and so you do not spend a 100k home inode quota on it.
4. **Install `io_utils` from the submodule, not from its URL.** `setup_eessi_py.sh`: pip cannot
   fetch the `git+https` `io_utils` dependency from compute nodes, so riptrace is installed
   `--no-deps` and `io_utils` separately from `external/io_utils`. *"Leaving that step out is
   what made every Python-driven campaign job fail on `No module named 'io_utils'`."*
   (Note the asymmetry: **riptrace** needs `io_utils`; **irflow** does not — §9, item 1.)
5. **A compiler, so not inside the Stage-1 container.** riptrace builds a pybind11 extension
   that must match the interpreter importing it, and a `cotainr` image has no compiler. Use the
   venv route for riptrace.

### Wiring it into irflow

irflow's riptrace backend forces `mode="inprocess"`
(`src/irflow/backends/flt/riptrace.py:191`) and takes its resources from the step config:

```python
"hpc": {"backend": "mpi", "omp_threads": 16}   # "mpi" is riptrace's name for its threaded CPU backend
```

Match `omp_threads` to `--cpus-per-task`. riptrace's multi-GPU / Slurm submission mode is not
wired into irflow; ask before adding it. Build details, benchmark rungs and the full
troubleshooting table: [big runbook §9](HPC_BUILD_LUMI.md#9-build-riptrace-cpuopenmp-the-supported-path)
and [§14 rung 3](HPC_BUILD_LUMI.md#rung-3-the-riptrace-mast-u-benchmark).

**The decoupling is the point.** Even with riptrace built, the cheapest architecture is the one
the ITER case already uses: run FLT separately, then feed its `heat_flux.vtp` to the `gyrohit`
backend. Every irflow step accepts `input_data=`, so the compiled and the pure-Python halves
never have to share an interpreter.

---

## 9. Discrepancies found between docs and code

All verified by reading the code on 2026-11-28. **Nothing was changed.**

| # | Documented | Actually | Impact |
|---|---|---|---|
| 1 | `pyproject.toml:20`: *"riptrace_py (Riptrace backend), io_utils (external/io_utils, Gyrohit backend)"* | `grep -rn io_utils src/` returns **nothing**. `backends/flt/gyrohit.py` imports only `irflow.*` and reads the VTK through pyvista | **stale comment.** The Gyrohit backend has no `io_utils` dependency, which is what makes this quickstart short. `io_utils` is a *riptrace* dependency |
| 2 | irflow `CLAUDE.md`: *"`opencv-python` is needed only for `opencv` cameras"* | `raysect_cameras.py:25` has `import cv2` at module level; `raysect.py:34` imports that module unconditionally | **wrong.** OpenCV is required for **every** raysect run, pinhole included. It must be in the image / venv |
| 3 | irflow `CLAUDE.md`: *"175 tests pass"* | `187 passed, 2 warnings in 8.13s` (measured 2026-11-28) | quote 187 when reporting |
| 4 | `smardda_simple1d_raysect.py` docstring and `--optical` help: *"a cheap 32x40 smoke test"* | `optical.optical_config(preview=True)` does `pixels // 4`, and `PIXELS = [1280, 1024]`, so the preview is **320 × 256**. 32 × 40 = 1280 pixels matches the ad-hoc `check_temperature_source*.py` scripts on scratch, not this flag | the preview is ~64× more work than the help implies — still fast, but budget for it |
| 5 | — | the case-directory name includes emissivity, pixels and an explicit `--max-reflections`, but **not `--pixel-samples`** or `--processes`, and `IRFlow` is called with `overwrite=True` | two runs differing only in `--pixel-samples` **overwrite each other**. Use `--tag` |
| 6 | irflow `CLAUDE.md` "Known issues": raysect tungsten ε ≈ 0.026 from Fresnel n,k | this case uses a **grey** material at ε 0.12 with `assumed_emissivity = 1.0` | the ε-0.026 warning does not apply to the ITER numbers here; do not compare them with the older WEST Fresnel runs |

riptrace's own documentation conflicts (the expected symbol list, `available_backends`, the
`ROCm/6.0.0` pin, the HIP path) are catalogued in
[big runbook §16](HPC_BUILD_LUMI.md#16-conflicts-found-between-documentation-and-code) and not
repeated here.

---

## 10. What is UNVERIFIED here

- **`<<LUMI_STACK>>`, partition entitlement, and the login-node memory cap.** No module version
  or partition is invented in this document. Run `module avail LUMI` and `lumi-allocations`.
- **Wall times on LUMI.** Every number here was measured on **ITER SDCC** hardware, not LUMI-C.
  The EPYC 7763 is comparable, but treat the figures as expected order of magnitude.
  `[UNVERIFIED on LUMI]`
- **The 205 × 250 row** of the cost table (1 min 37 s, median 380.03 K, max 489.66 K) comes
  from the SDCC session record; no matching job log was found on this machine while writing.
  `[UNVERIFIED]` The 1280 × 1024 wall time, the triangle/node counts and all the temperatures
  in [§6](#the-physics-check-that-does-not-depend-on-resolution) **were** re-derived here.
- **The preview wall time** ("well under 2 minutes") is extrapolated from a 4-core, 32 × 40
  proxy run, not measured at 320 × 256 on 16 cores. `[UNVERIFIED]`
- **`cray-python`'s numpy version**, which decides your raysect pin on Route B.
  `[UNVERIFIED]` — check it before installing raysect.
- **The container + venv layering commands** of Route A step 5b in the big runbook are that
  guide's construction, not a LUMI quotation. Route A with `PYTHONPATH` (used above) has no
  such caveat.
- **EESSI availability on LUMI** is `[UNVERIFIED]` and irrelevant here — LUMI's own stack
  covers everything Stage 1 and Stage 2 need.
- **`--hint=nomultithread`**: whether Slurm on LUMI exposes SMT threads or cores is
  `[UNVERIFIED]`; immaterial for this workflow (`simple1d` is NumPy-bound, raysect is
  process-parallel).
