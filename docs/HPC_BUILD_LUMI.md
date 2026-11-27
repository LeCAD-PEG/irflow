# Building and running the `irflow` synthetic-IR workflow on LUMI

> ## Read this first
>
> **The target machine is LUMI** — the EuroHPC pre-exascale system hosted by CSC in Kajaani,
> Finland (HPE Cray EX; AMD EPYC 7763 CPUs on LUMI-C, AMD Instinct MI250X GPUs on LUMI-G;
> Lmod modules; Lustre storage). The earlier revision of this document hedged because the
> request said "LIMU"; that is resolved and every machine-specific statement below is now
> written for LUMI.
>
> **Three kinds of statement appear in this document, and they are marked:**
>
> | Marking | Meaning |
> |---|---|
> | **[LUMI docs]** | Taken from `docs.lumi-supercomputer.eu` or another official LUMI/CSC source, with the URL in [section 17](#17-sources). Not verified for *your* login — the queue configuration can change, so still run the recon in [section 2](#2-before-you-start-confirm-these-on-lumi). |
> | *(unmarked)* | Verified by reading the local `irflow` / `riptrace` repositories, or measured on the ITER SDCC login node where those repos live. |
> | **[UNVERIFIED]** | Could not be confirmed from an official source. Named as such, never filled with a plausible guess. |
>
> **What you must still supply** — this is now a short list, see
> [section 1](#1-site-settings-what-is-known-and-what-you-must-supply):
>
> 1. your **project ID** (`project_465XXXXXX`), which fixes `--account=`, `/project/...`,
>    `/scratch/...` and `/flash/...` in one go;
> 2. **which partitions your allocation actually covers** (CPU-only, GPU, both) and how many
>    core-hours you have — `lumi-allocations` answers this on the machine;
> 3. **which Python route you choose** ([section 5](#5-the-python-environment-on-lumi)):
>    container (LUMI's recommendation) or a plain venv (fallback);
> 4. the **riptrace clone URL** and repository access, and where the **case input data**
>    lives on LUMI.
>
> **Nothing in this document was executed on LUMI.** Neither the author nor the requester has
> an account there. What *was* executed, on the ITER SDCC login node: the `irflow` test suite
> (**187 passed**), the `riptrace` CMake and documentation audit in
> [section 10](#10-riptrace-on-lumi-g-a-porting-task-not-a-build-step), a file-count
> measurement of a complete irflow venv (13 020 files, 1.3 GB —
> [section 5](#5-the-python-environment-on-lumi)), and the self-contained end-to-end smoke
> case in [rung 4a](#rung-4a-self-contained-case-copy-and-paste) (1.7 s, 173 MB RSS; the
> numbers quoted there are real output).

**Sourcing rule used throughout:** every build step is taken from the project's own
documentation or from LUMI's, and the source is named next to it — either a file path in the
local repos or a URL that was fetched. See [section 17](#17-sources) for the full list,
including the fetches that failed. Conflicts between upstream instructions and what the local
repos actually do are collected in
[section 16](#16-conflicts-found-between-documentation-and-code).

---

## Table of contents

- [0. What you are building](#0-what-you-are-building)
- [1. Site settings: what is known and what you must supply](#1-site-settings-what-is-known-and-what-you-must-supply)
- [2. Before you start: confirm these on LUMI](#2-before-you-start-confirm-these-on-lumi)
- [3. Build order and dependencies](#3-build-order-and-dependencies)
- [4. Where to put things: the LUMI filesystems](#4-where-to-put-things-the-lumi-filesystems)
- [5. The Python environment on LUMI](#5-the-python-environment-on-lumi)
- [6. Clone the repositories](#6-clone-the-repositories)
- [7. Install irflow](#7-install-irflow)
- [8. raysect, numpy and OpenCV: the version traps](#8-raysect-numpy-and-opencv-the-version-traps)
- [9. Build riptrace: CPU/OpenMP, the supported path](#9-build-riptrace-cpuopenmp-the-supported-path)
- [10. riptrace on LUMI-G: a porting task, not a build step](#10-riptrace-on-lumi-g-a-porting-task-not-a-build-step)
- [11. The code-paths file](#11-the-code-paths-file)
- [12. OpenFOAM on LUMI (optional, off the critical path)](#12-openfoam-on-lumi-optional-off-the-critical-path)
- [13. ElmerFEM (optional)](#13-elmerfem-optional)
- [14. The verification ladder](#14-the-verification-ladder)
- [15. Slurm job scripts for LUMI](#15-slurm-job-scripts-for-lumi)
- [16. Conflicts found between documentation and code](#16-conflicts-found-between-documentation-and-code)
- [17. Sources](#17-sources)
- [18. Troubleshooting, keyed to the actual message](#18-troubleshooting-keyed-to-the-actual-message)
- [19. Open questions for the user](#19-open-questions-for-the-user)

---

## 0. What you are building

`irflow` chains three simulation steps into a synthetic IR-camera diagnostic
(source: `README.md`, `CLAUDE.md` in the irflow repo):

```
 1. FIELD LINE TRACING                2. THERMAL MODEL              3. OPTICAL
    heat flux per triangle               T per node/triangle           IR image per time
 ┌──────────────────────────┐        ┌──────────────────────┐      ┌──────────────────┐
 │ riptrace   (C++/pybind11)│        │ simple1d  (pure Py)  │      │ raysect  (PyPI)  │
 │ gyrohit    (reads VTK)   │  ───►  │ OpenFOAM  (v11+)     │ ───► │ optika (not impl)│
 │ L2G        (not impl)    │        │ ElmerFEM             │      │                  │
 └──────────────────────────┘        └──────────────────────┘      └──────────────────┘
        HeatFluxField                   TemperatureField               CameraImages
      heat_flux.vtp                     temperature.pvd                 images.pvd
```

Which components you actually need:

| Component | Needed for a first working chain? | Why |
|---|---|---|
| **irflow** (this repo) | **Yes** | The framework, plus `simple1d` and all I/O |
| **raysect** + numpy + OpenCV | **Yes** | The optical step. OpenCV is required even for a pinhole camera — see [section 8](#8-raysect-numpy-and-opencv-the-version-traps) |
| **riptrace** | Yes, for real FLT | In-house C++; the CPU/OpenMP build is the known-good path and the only one that works on LUMI today |
| **gyrohit backend** | No build at all | Reads a precomputed heat-flux VTK. This is how you get an end-to-end run before riptrace compiles |
| **OpenFOAM** | **No — keep it off the critical path** | Needed only for the OpenFOAM thermal backend. irflow runs it *serially* with an O(N_faces × N_FLT) boundary condition. LUMI has EasyBuild recipes ([section 12](#12-openfoam-on-lumi-optional-off-the-critical-path)), so there is no reason to hand-build it |
| **ElmerFEM** | No | Optional thermal backend; one BC per plasma triangle, does not scale |
| **A GPU** | **No** | `simple1d` and raysect are CPU-only by construction, and riptrace's GPU path does not build on AMD ([section 10](#10-riptrace-on-lumi-g-a-porting-task-not-a-build-step)). The whole workflow runs on LUMI-C |
| **L2G, optika** | No | Named in the code map but not implemented |

> **The shortest path to a working result on LUMI:** a Python environment with irflow +
> raysect → [rung 1](#rung-1-the-irflow-test-suite) (tests) →
> [rung 4a](#rung-4a-self-contained-case-copy-and-paste) (a full synthetic IR image, no
> external solver, no case data). Then add riptrace on LUMI-C. OpenFOAM last, if at all.

---

## 1. Site settings: what is known and what you must supply

Most of the old placeholder table is gone: LUMI's hardware, partitions, filesystems and
module idiom are publicly documented and are filled in below. What remains is genuinely
specific to **you**.

### 1.1 You must supply these

| # | Placeholder | What it is | How to get it |
|---|---|---|---|
| 1 | `<<PROJECT_ID>>` | Your LUMI project number, e.g. `465001234`. Fixes `--account=project_<<PROJECT_ID>>`, `/project/project_<<PROJECT_ID>>`, `/scratch/project_<<PROJECT_ID>>`, `/flash/project_<<PROJECT_ID>>` all at once | `lumi-workspaces` (or `lumi-allocations`) on a login node **[LUMI docs]** |
| 2 | `<<PARTITION>>` | Which partitions your allocation covers and how many core-hours remain. CPU-only projects cannot use `small-g`/`standard-g` | `lumi-allocations`; `sinfo -s` |
| 3 | `<<PYROUTE>>` | Container or venv — your choice from [section 5](#5-the-python-environment-on-lumi) | decide; the container route is LUMI's documented recommendation |
| 4 | `<<RIPTRACE_URL>>` | riptrace clone URL — Bitbucket `lecad-peg/riptrace` (needs access; ask the user) | the user |
| 5 | `<<DATA>>` | Where the case input data (CEA mousetrap `target.vtk`, WEST studies and CAD, ITER ICRH SMARDDA results) lives on LUMI, and the physics parameters `power_loss`, `lambda_main`, `point_omp` | the user — [rung 4b](#rung-4b-the-real-cases-and-their-missing-input-data) |

Everything else in this document is written in terms of derived paths:

```bash
export PROJID=465XXXXXX                                   # <<PROJECT_ID>>
export SBATCH_ACCOUNT=project_$PROJID                      # [LUMI docs] see 15
export SALLOC_ACCOUNT=project_$PROJID
export SRC=/project/project_$PROJID/irflow-src              # source repos  (50 GB / 100k files)
export SCRATCH_DIR=/scratch/project_$PROJID/$USER           # all run output (50 TB / 2000k files)
export EBU_USER_PREFIX=/project/project_$PROJID/EasyBuild   # [LUMI docs] see 12
mkdir -p "$SRC" "$SCRATCH_DIR"
```

### 1.2 Already known from LUMI's documentation

**Hardware** — LUMI-C **[LUMI docs]**:

| Item | Value |
|---|---|
| CPU | 2 × AMD EPYC 7763 ("Zen 3"/Milan), 2.45 GHz base / 3.5 GHz boost |
| Cores per node | **128** (2 sockets × 64), 8 CCDs of 8 cores per socket |
| SMT | 2-way, i.e. up to 256 hardware threads per node |
| NUMA | 4 zones per node ("quadrant mode"), 2 CCDs per quadrant |
| Nodes | 2048 total: **1888 × 256 GiB**, 128 × 512 GiB, 32 × 1024 GiB |
| Vector ISA | AVX2 (256-bit) — no AVX-512 |
| Interconnect | one 200 Gb/s Slingshot-11 interface per node |
| Local disk | **none** on compute nodes |

**Hardware** — LUMI-G **[LUMI docs]** (relevant only if you ever revisit
[section 10](#10-riptrace-on-lumi-g-a-porting-task-not-a-build-step)):

| Item | Value |
|---|---|
| GPU | 4 × AMD Instinct MI250X per node = **8 GCDs**, CDNA 2, target **`gfx90a`** |
| GPU memory | 128 GB HBM2e per MI250X module (64 GB per GCD) |
| CPU | 1 × AMD EPYC 7A53 "Trento", 64 cores |
| Node memory | 512 GB, 4 NUMA domains of 128 GiB |
| Usable in Slurm | **only 56 cores and 480 GB** — low-noise mode reserves the rest, and "jobs requesting 64 cores will not run" |
| Nodes | 2978 |

**Login nodes** **[LUMI docs]**: `lumi.csc.fi` round-robins to `lumi-uan01..04.csc.fi`.
Policy, quoted:

> "compiling software (but consider allocating a compute node for large build jobs);
> submitting and managing scheduled jobs; moving data; light pre- and postprocessing
> (a few cores / a few GB of memory)" … "All compute heavy tasks must be submitted through
> the job scheduler" … "the maximum CPU time of a job on a login node is set to 24
> CPU-core-hours" … "All tasks not adhering to the above fair use rules for the login nodes
> will be terminated without warning."

Process walltime on a login node is capped at 336 h (2 weeks). **The per-user memory cap on a
login node is [UNVERIFIED]** — the published policy is expressed as walltime + CPU-time
limits plus the "a few cores / a few GB" guidance, so size your login-node work by that.

**Slurm partitions** **[LUMI docs]**:

| Partition | Nodes | Max nodes/job | Max walltime | Allocation | Notes |
|---|---|---|---|---|---|
| `standard` | LUMI-C | 512 | 2 days | **whole node** | billed for all 128 cores regardless of use |
| `small` | LUMI-C | 4 | **3 days** | **by core** | the one you want; includes the 512 GB and 1 TB nodes |
| `debug` | LUMI-C | 4 | **30 min** | by core | max 2 jobs per user; for smoke tests |
| `standard-g` | LUMI-G | 1024 | 2 days | whole node | billed 4 MI250X per node |
| `small-g` | LUMI-G | 4 | 3 days | by core | billed 0.5 per GCD |
| `dev-g` | LUMI-G | varies with time | **up to 3 h** | by core | 1 job per user/project |
| `largemem` | LUMI-D | 1 | 2 days | whole node | **4 TB** per node |
| `lumid` | LUMI-D | 8 GPUs total | 12 h | by resource | visualisation (NVIDIA A40) |

**For irflow: use `small` for real runs and `debug` for smoke tests.** The chain is a single
Python process with threads — one node, no MPI — so the by-core partitions are exactly right
and you never want `standard`.

**Billing** **[LUMI docs]**: on `small`/`debug` you are "billed per allocated core" *unless*
memory exceeds **2 GB per core**, in which case you are billed per 2 GB slice instead. So
asking for `--cpus-per-task=16 --mem=32G` is free of a memory surcharge; `--mem=64G` with 16
cores doubles the cost. Check with `lumi-allocations`.

**Memory to request** **[LUMI docs]**, from LUMI's own LUMI-C examples: leave headroom for the
OS — "224 GB on standard nodes and 992 GB on the small partition" are the recommended
whole-node figures.

**Module idiom** **[LUMI docs]**:

```bash
module load LUMI/25.03        # stack version; also auto-loads a partition module
module load partition/C       # ... which you must then override: L=login, C=LUMI-C, G=LUMI-G, D=LUMI-D
module load buildtools/25.03  # CMake, Ninja, flex, bison, autotools, patchelf ...
```

Stack versions seen in LUMI's own documentation: `LUMI/24.03`, `LUMI/25.03`, `LUMI/25.09`,
`LUMI/26.03` (and older 22.08–23.12). **Which is the current default is [UNVERIFIED] — run
`module avail LUMI` and take the one marked `(D)`.** From `LUMI/25.03` onwards the stack uses
EasyBuild 5; 24.03 and older use EasyBuild 4.

Partition modules **[LUMI docs]**: `partition/L` (login + large memory), `partition/C`
(LUMI-C compute), `partition/G` (LUMI-G), `partition/D` (visualisation), a hidden
`partition/common`, and `partition/container` for container installs. The `LUMI` module
auto-detects the node type, so on a login node it loads `partition/L` — **if you build on the
login node for LUMI-C you must load `partition/C` explicitly, and re-load it every time you
re-load the `LUMI` module.**

> ⚠ **`module --force purge` is wrong on LUMI.** The old version of this document used it
> everywhere (a habit from EESSI machines). LUMI's module documentation says **[LUMI docs]**:
> *"using `module --force purge` will have consequences and may cause other modules on the
> system to fail as essential modules for configuring the system will also be unloaded."*
> Use `module load LUMI/<ver> partition/C` to get into a known state instead, or plain
> `module purge` if you must.

**Compiler / toolchain names** **[LUMI docs]**: programming environments `PrgEnv-cray`,
`PrgEnv-gnu`, `PrgEnv-aocc`, `PrgEnv-amd`; the matching EasyBuild toolchains are `cpeCray`,
`cpeGNU`, `cpeAOCC`, `cpeAMD`, versioned as `cpeGNU-25.03` etc. For riptrace, use
`PrgEnv-gnu`.

**ROCm modules** **[LUMI docs]** (February 2026 list): `rocm/6.2.2` (historical),
`rocm/6.2.4` (LUMI/24.03, load after `PrgEnv-amd`), `rocm/6.3.4-extras` (CrayEnv and
LUMI/25.03), `rocm/6.4.4` (recommended with CPE 25.09), `rocm/7.0.3` (for CPE 26.03, single
GPU only — RCCL incompatible). Note riptrace's `env.sh` pins `ROCm/6.0.0`, which **is not in
that list** — see [conflict 2](#16-conflicts-found-between-documentation-and-code).

**EESSI**: eessi.io lists LUMI among the systems where EESSI is available natively, but an
EESSI blog post from March 2026 described the CSC integration as still in progress, and
**nothing on `docs.lumi-supercomputer.eu` confirms a `/cvmfs/software.eessi.io` mount
— [UNVERIFIED]**. Check with `ls /cvmfs/software.eessi.io`. You do not need it: LUMI's own
`LUMI/<ver>` + `EasyBuild-user` stack covers everything riptrace's EESSI scripts were
working around.

---

## 2. Before you start: confirm these on LUMI

Run these on a **login node**. All are read-only, cheap, and well inside the login-node fair
use policy. They either confirm a **[LUMI docs]** value above or fill one of the five
placeholders.

```bash
# --- 1. identity, project, allocation ----------------------------------------------
hostname -f                              # expect lumi-uan0N.csc.fi
lumi-workspaces                          # -> <<PROJECT_ID>>, quotas AND allocations, one shot
lumi-allocations                         # CPU-core-hours / GPU-hours left per project
lumi-quota -v                            # soft + hard quota, per filesystem, near real time
sacctmgr show assoc user=$USER format=account,partition,maxjobs,maxsubmit
```

```bash
# --- 2. partitions: confirm the table in section 1.2 --------------------------------
sinfo -s
sinfo -o "%20P %5D %5c %10m %12l %G"     # cores, memory, timelimit, GRES per partition
scontrol show partition small            # exact MaxTime, DefMemPerCPU, AllowAccounts
scontrol show partition debug
scontrol show partition dev-g            # the only partition whose limits are [UNVERIFIED] here
```

```bash
# --- 3. node shape (confirms EPYC 7763 / 128 cores) ---------------------------------
srun --account=project_$PROJID --partition=debug --time=00:02:00 \
     --nodes=1 --ntasks=1 --cpus-per-task=2 bash -c 'lscpu | head -25; free -g'
```
> Do **not** read `lscpu` on the login node and assume it describes LUMI-C — LUMI's own
> documentation says the compute nodes have a newer processor than the login nodes, which is
> the reason `partition/C` exists.

```bash
# --- 4. software stack ---------------------------------------------------------------
module avail LUMI                        # which LUMI/<ver> exists, which is (D) default
module load LUMI/25.03 partition/C       # adjust the version to the default you just saw
module avail                             # what the C partition offers
module spider buildtools                 # CMake >= 3.25 + Ninja for riptrace
module spider cray-python                # -> exact version; numpy/scipy/mpi4py built on Cray libs
module spider cotainr
module spider lumi-container-wrapper
module spider OpenFOAM                   # expect .org 10/12/13 and v2312/v2506 -- section 12
module spider Elmer
module list                              # what the login shell pre-loaded
```

```bash
# --- 5. filesystems (confirms the quota table) --------------------------------------
ls -ld /users/$USER /project/project_$PROJID /scratch/project_$PROJID /flash/project_$PROJID
lfs quota -h -u $USER /users/$USER
lfs df -h | head
```

```bash
# --- 6. EESSI: the one [UNVERIFIED] availability question ----------------------------
ls /cvmfs/software.eessi.io              # expect: README.eessi host_injections versions  -- or nothing
cvmfs_config probe software.eessi.io
```
`/cvmfs` can look empty because CernVM-FS repositories are mounted on access by autofs —
always access the repository path directly, not just `ls /cvmfs`
(source: [eessi.io docs](https://www.eessi.io/docs/getting_access/is_eessi_accessible/)).

```bash
# --- 7. outbound network (needed for pip, git clone and CMake FetchContent) ----------
python3 -c "import urllib.request as u; print(u.urlopen('https://pypi.org/simple/', timeout=10).status)"
git ls-remote https://github.com/alpaka-group/alpaka3.git HEAD
env | grep -i proxy
```
> LUMI's documentation states that external connections originate from `193.167.209.128/26`,
> which covers "both login nodes and NAT gateways for compute nodes" **[LUMI docs]** — so
> compute nodes do appear to have outbound NAT. **Whether pip works from inside a batch job
> is [UNVERIFIED]**; do all installs and all CMake *configure* steps on a login node anyway,
> because that is cheap and removes the question.

---

## 3. Build order and dependencies

```
  [site recon, section 2]  ->  <<PROJECT_ID>>, partition, stack version
            │
            ▼
  [Python env, section 5] ──────────────────┐
   container (recommended) or venv          │
            │                               ▼
            ▼                     [raysect + opencv-headless<5, section 8]
  [irflow  pip install -e ".[test]"]        │
            │                               │
            └──────────────┬────────────────┘
                           ▼
                 RUNG 1  pytest  (187 tests)
                           │
                           ▼
                 RUNG 4a  gyrohit -> simple1d -> raysect   ◄── a real IR image, no external code
                           │
   ┌───────────────────────┴───────────────────────┐
   ▼                                               ▼
 [riptrace CPU build, section 9]            [OpenFOAM, section 12]
   needs: PrgEnv-gnu, buildtools (CMake>=3.25,   module spider OpenFOAM first;
   Ninja), pybind11, scikit-build-core,          EasyBuild recipes exist on LUMI
   numpy/scipy, io_utils submodule          │
   │                                        ▼
   ▼                                   [code_paths.toml, section 11]
 RUNG 2  import riptrace                    │
 RUNG 3  MNEW8 benchmark                    ▼
   │                                    RUNG 5  OpenFOAM thermal case
   ▼
 [riptrace GPU, section 10]  ◄── on LUMI this is a PORT, not a build. Skip it.
```

| Must exist before | You can build/run |
|---|---|
| Python ≥ 3.10, numpy, scipy, pyvista | irflow (`pip install -e ".[test]"`) |
| irflow + raysect + cv2 | rung 1 (tests), rung 4a (end-to-end IR image) |
| C++17 compiler + CMake ≥ 3.25 + Ninja + pybind11 + scikit-build-core | riptrace CPU (`./compile_cpu.sh`) |
| riptrace importable + `io_utils` | irflow's `riptrace` FLT backend, rung 3 |
| ~~CUDA toolkit + nvcc~~ | riptrace's alpaka GPU backends — **not available on LUMI**, [section 10](#10-riptrace-on-lumi-g-a-porting-task-not-a-build-step) |
| OpenFOAM `etc/bashrc` + `foamMultiRun` | irflow's `openfoam` thermal backend |
| `ElmerGrid` + `ElmerSolver` | irflow's `elmerfem` thermal backend |

---

## 4. Where to put things: the LUMI filesystems

All of LUMI's POSIX filesystems are **Lustre**, and **[LUMI docs]** *"There are **no** backups
for any storage systems of LUMI."*

| Filesystem | Path | Default quota | Max files | Expandable to | Retention |
|---|---|---|---|---|---|
| User home | `/users/<user>` | 20 GB | **100k** | not expandable | user lifetime |
| Project space | `/project/project_<<PROJECT_ID>>` | 50 GB | **100k** | 500 GB | project lifetime |
| Project scratch | `/scratch/project_<<PROJECT_ID>>` | 50 TB | **2000k** | 500 TB | project lifetime; automatic cleaning possible |
| Project flash | `/flash/project_<<PROJECT_ID>>` | 2 TB | **1000k** | 100 TB | project lifetime; billed **3×** |
| Object storage | LUMI-O | 150 TB | 500M (500k/bucket) | 2.1 PB | billed 0.25× |

*(table **[LUMI docs]**)*

**[LUMI docs]** on purging: data is purged when a project ends (users keep 90 days of access
after expiry); *"If storage becomes too full, automatic cleaning of project scratch and flash
might be enabled"* with at least three months' notice. And on the file-count quota: many
small files stress the metadata servers and affect all users, so increases are *"carefully
evaluated by the User Support Team and must be fully justified"*; applications that generate
many small files per process *"are generally not well suited to LUMI"*.

**The 100k file limit on `/users` and `/project` is the number that matters for this
workflow.** Measured on the ITER SDCC reference environment, a venv with exactly irflow's
dependency set (Python 3.11, numpy, scipy, pyvista+vtk, raysect, opencv-headless, h5py,
pytest, irflow editable) is **13 020 files and 1.3 GB**. That is 13 % of a default
`/project` inode quota — survivable, but it is the single biggest inode consumer you would
add, and it is precisely the thing LUMI asks you not to do ([section 5](#5-the-python-environment-on-lumi)).

Placement for irflow:

| What | Where | Why |
|---|---|---|
| Source repos (`irflow`, `riptrace`) | `$SRC` = `/project/project_<<PROJECT_ID>>/irflow-src` | Shared with project members, survives, small. **Not** `/users` — 20 GB / 100k files and invisible to colleagues |
| Container `.sif` image | `/project/project_<<PROJECT_ID>>/containers/` | One file instead of 13 020. Project space is the documented place for "shared project applications and libraries" **[LUMI docs]** |
| EasyBuild user installs | `$EBU_USER_PREFIX=/project/project_<<PROJECT_ID>>/EasyBuild` | LUMI's own recommendation **[LUMI docs]**; the default `$HOME/EasyBuild` is explicitly called out as a bad choice |
| Build trees (`riptrace/build/*`) | inside the repo, i.e. on `/project` | Reproducible, cheap to delete. Watch the inode count: a Ninja build tree is thousands of object files — delete it after `pip install -e .` if quota is tight |
| **Every case `root_dir`, every log, every VTK output** | `$SCRATCH_DIR` = `/scratch/project_<<PROJECT_ID>>/$USER` | 50 TB / 2000k files. Output is large: irflow rewrites the whole mesh for every saved time step — recorded sizes are 201 time steps on a 132k-triangle mesh = **241 MB**, and a WEST limiter run = **2.7 GB** (irflow `CLAUDE.md`) |
| Large input meshes / equilibria | `/scratch/project_<<PROJECT_ID>>/data` or `/project/...` if small | `cases/*/data/` is **git-ignored**; see [rung 4b](#rung-4b-the-real-cases-and-their-missing-input-data) |
| Anything worth keeping past the project | LUMI-O, or off-site | No backups, and scratch can be cleaned |

Rules that already bit this project (irflow `CLAUDE.md`, `cases/*/run_chain.slm`):

- **Never write outputs into the repository or into `$HOME`.** Case scripts set an explicit
  `root_dir`; nothing is written to the current working directory by design.
- `~/.cache` and `~/.config` are not reliably writable from the compute environment, and on
  LUMI they also eat into a 100k-inode home quota. Both `run_chain.slm` scripts therefore
  export `XDG_CACHE_HOME` and `MPLCONFIGDIR` to scratch. Without the second one, matplotlib
  prints `"... is not a writable directory"` and creates a temporary cache on every single
  run (reproduced while writing this guide).
- LUMI compute nodes have **no local disk** **[LUMI docs]**, so there is no `/tmp` escape
  hatch worth using — `/tmp` is RAM-backed, and anything you unpack there is charged against
  the job's memory.

---

## 5. The Python environment on LUMI

> **This is the section that changed most.** LUMI's documented policy is **containers first,
> filesystem Python installs last**, and the reason is Lustre metadata load.

irflow needs **Python ≥ 3.10** (`pyproject.toml`) with `numpy`, `scipy`, `pyvista`
(+ `tomli` below 3.11), plus `raysect` and `opencv-python-headless<5` for the optical step
and `pytest` for the tests. A known-good reference set, read out of the working ITER SDCC
environment:

| Package | Version that works |
|---|---|
| Python | 3.11.5 |
| numpy | 2.2.5 |
| scipy | 1.13.0 |
| pyvista | 0.49.2 (vtk 9.7.2) |
| raysect | **0.9.1** |
| opencv (headless) | 4.14.0 |
| h5py | 3.16.0 |

**None of raysect, pyvista or OpenCV has an EasyBuild recipe in the LUMI Software Library**
(checked: the package index lists `VTK`, `h5py`, `SciPy-bundle`, `Cython`, `pybind11`,
`mpi4py`, `PyTorch`, `TensorFlow`, `jax`, but no raysect, no pyvista, no OpenCV). So there is
no "just load a module" answer; you have to bring the environment yourself.

### 5.1 What LUMI tells you not to do, verbatim

**[LUMI docs]**, the discouraged-practices list, quoted exactly:

> "Don't install conda/pip environments directly on the file systems.
> Don't install pip virtual environments directly on the file systems using the OS python.
> Don't install Python packages directly on the file systems using Easybuild.
> Don't install Python packages directly on the file systems using Spack."

And the reason **[LUMI docs]**: Python installations contain *"tens to hundreds of thousands
of relatively small files"*; when many processes import them at once this strains Lustre,
which *"simply isn't designed for such use cases."*

LUMI's recommended options, **in its own order** **[LUMI docs]**:

1. **Singularity/Apptainer containers** — a pre-built one from
   `/appl/local/containers/sif-images/`, or one you build with **`cotainr`**.
2. **The `cray-python` module** — only if you need *"very few (less than 5, including
   dependencies) extra Python packages"*. It ships numpy and scipy built against Cray LibSci,
   mpi4py against Cray MPICH, pandas and Dask.
3. **A pip virtual environment on top of an existing container** — *"If you have an existing
   container but need a few extra packages, you may install such packages on the file systems
   in pip virtual environment and use them with the container."*
4. **The LUMI container wrapper** (Tykky) — `pip-containerize` / `conda-containerize`. Note
   that LUMI's own page says **[LUMI docs]** *"The LUMI container wrapper is NOT generally
   recommended for managing Conda/pip installations"* and points back to the Python page.
5. The CSC software stack / LUMI AI Factory (CSC-supported users only).

### 5.2 Honest sizing for irflow

Two facts pull in opposite directions, and you should know both before choosing:

- irflow's dependency set measures **13 020 files / 1.3 GB** as a venv (measured, see
  [section 4](#4-where-to-put-things-the-lumi-filesystems)). That is at the *small* end of
  LUMI's "tens to hundreds of thousands", and it fits inside a default 100k-inode `/project`
  quota.
- **but** the whole irflow chain is a **single Python process with threads** — `IRFlow` runs
  the steps in sequence; raysect forks worker *processes* for rendering (`"processes"`), and
  riptrace threads with OpenMP in-process. There is no 256-rank import storm, which is the
  scenario LUMI's warning is actually about.

So a venv would probably work. **Use the container route anyway**, for three reasons that are
specific and not about politeness: (a) a `.sif` is **one** file, so the environment stops
competing with case output for inodes; (b) it is reproducible and shareable across the
project, which matters because nobody can reinstall this set from a module; (c) it is what
LUMI support will tell you to do when you open a ticket, so starting there saves a round trip.

### 5.3 Route A (recommended): a `cotainr` container

`cotainr` builds a Singularity image from a **Conda environment file**, entirely in user
space, with no root privileges — which matters because **[LUMI docs]** *"The `singularity
build` command, in general, requires some level of root privileges … which are disabled on
LUMI for security reasons."*

**Step 1 — the environment file.** Save as `$SRC/irflow_env.yml`.
`cotainr` *"does not support creating a container directly from a pip `requirements.txt`
file, but pip packages may be included in a conda environment via a `pip:` section"*
**[LUMI docs]** — which is exactly what raysect and opencv-headless need.

```yaml
# $SRC/irflow_env.yml  -- the irflow dependency set
name: irflow
channels:
  - conda-forge
dependencies:
  - python=3.11
  - numpy>=2
  - scipy
  - pyvista
  - h5py
  - pytest
  - pip
  - pip:
      - raysect==0.9.1                 # must pair with numpy 2 -- section 8
      - opencv-python-headless<5       # cv2.undistortPointsIter -- section 8
```

> `tomli` is only needed below Python 3.11; with `python=3.11` the standard-library
> `tomllib` is used. If you pin `python=3.10`, add `tomli` to the list.

**Step 2 — resolve it before building.** LUMI advises iterating on the yml outside the
container first, because a failed solve inside a build is slow to debug **[LUMI docs]**:

```bash
conda env create --file $SRC/irflow_env.yml --dry-run   # or in any local conda you have
```

**Step 3 — build.** On a login node (this is a legitimate login-node task, but it is not
free — if it takes more than a few minutes, move it into a `debug` job):

```bash
module load CrayEnv
module load cotainr
cotainr build /project/project_$PROJID/containers/irflow.sif \
        --system=lumi-c \
        --conda-env=$SRC/irflow_env.yml \
        --accept-licenses
```
`--system` accepts `lumi-c`, `lumi-g`, `rocm-6.2`, `rocm-6.4` **[LUMI docs]**; use `lumi-c`.
`--accept-licenses` accepts the Miniforge terms non-interactively. The Conda environment is
**activated automatically** when the container runs **[LUMI docs]**.

Caveats **[LUMI docs]**: cotainr *"does not do any magic conversion of the packages … to make
sure they fit the hardware of LUMI"*; it installs exactly what you list. For MPI performance
you would need packages built against Cray MPICH — irrelevant here, irflow runs single-node.
cotainr can build on top of LUMI's ROCm base images via `--base-image=...`, but **cannot**
extend a container that already contains a Conda installation.

**Step 4 — run it.** Containers see **neither `/scratch` nor `/project` by default**
**[LUMI docs]**: *"project folder paths like `/scratch/<project_name>` and
`/project/<project_name>` are symlinks on LUMI, you must bind these full paths to make them
available in the container."* So bind both, every time:

```bash
export CONTAINER=/project/project_$PROJID/containers/irflow.sif
export BINDS="-B /project/project_$PROJID -B /scratch/project_$PROJID"

singularity exec $BINDS $CONTAINER python3 -c \
  "import numpy, scipy, pyvista, raysect, cv2; print(numpy.__version__, raysect.__version__, cv2.__version__)"
```

**Step 5 — irflow and riptrace, which must be editable installs from source.** This is the
wrinkle, and LUMI's documentation does not cover it. The container is read-only, so
`pip install -e` *into* it is impossible. Two options; **take the first**.

**(5a) `PYTHONPATH` for irflow — simplest, and enough.**
irflow is pure Python with a `src/` layout and **no compiled parts**, so it does not need to
be "installed" at all: putting `src/` on `PYTHONPATH` is equivalent to an editable install
for every purpose irflow uses (the test suite, the case scripts, the console entry points are
not used).

```bash
export PYTHONPATH=$SRC/irflow/src:$PYTHONPATH
singularity exec $BINDS $CONTAINER python3 -c "import irflow; print(irflow.__file__)"
# -> /project/project_<ID>/irflow-src/irflow/src/irflow/__init__.py
```
This keeps the editable-source workflow (edit on the host, rerun; no reinstall) and adds
**zero** files to Lustre. It is the safest option and the one to start with.

**(5b) A thin venv layered on the container — only if you need real `pip install -e`.**
This is route 3 of LUMI's list (*"an existing container but … a few extra packages"*),
applied to the two source packages. The venv must be created **by the container's Python**,
with `--system-site-packages` so the container's numpy/scipy/raysect stay visible:

```bash
export CONTAINER=/project/project_$PROJID/containers/irflow.sif
export BINDS="-B /project/project_$PROJID -B /scratch/project_$PROJID"
export VENV=/project/project_$PROJID/irflow-venv

singularity exec $BINDS $CONTAINER \
    python3 -m venv --system-site-packages $VENV

singularity exec $BINDS $CONTAINER bash -c \
    "source $VENV/bin/activate && pip install --no-deps -e $SRC/irflow"
```
Then every run becomes
`singularity exec $BINDS $CONTAINER bash -c "source $VENV/bin/activate && python3 ..."`.
`--no-deps` is deliberate: the dependencies are already in the image and you do not want pip
to shadow them with PyPI wheels. Such a venv is a few hundred files, not 13 000.

> **[UNVERIFIED]:** LUMI's documentation states that layering a filesystem pip venv on a
> container is a supported pattern, but does **not** give the commands, so the exact
> invocations above are this guide's construction, not a quotation. They follow the documented
> `cray-python` + `--system-site-packages` pattern. **Verify rung 0 and rung 1 before
> trusting them**, and if the venv misbehaves fall back to (5a), which cannot.

**riptrace inside a container is harder, and you should not start there.** riptrace builds a
pybind11 extension that must match the interpreter that imports it, so a containerised
riptrace has to be *compiled inside the container* — and the container has no compiler.
Options, in increasing order of effort: (i) run riptrace FLT in a separate step with the venv
route (5.4) and feed its `heat_flux.vtp` to the containerised thermal+optical steps via the
`gyrohit` backend — irflow is designed for exactly this, every step accepts `input_data=`;
(ii) add a compiler toolchain to the container image and build inside it; (iii) run the whole
chain in the venv route. **Start with (i)**: it keeps the container simple and the FLT step is
the only part that needs a compiler.

### 5.4 Route B (fallback): `cray-python` + a venv

Document it, state its downsides, and use it only if the container route is blocked or if you
need riptrace and the whole chain in one interpreter.

```bash
module load LUMI/25.03 partition/C      # use the default version from section 2
module load cray-python                 # numpy/scipy on Cray LibSci, mpi4py on Cray MPICH
python3 -V                              # must be >= 3.10
python3 -m venv --system-site-packages /project/project_$PROJID/irflow-venv
source /project/project_$PROJID/irflow-venv/bin/activate
python -m pip install -U pip wheel
pip install -e "$SRC/irflow[test]"
pip install "raysect==0.9.1" "opencv-python-headless<5" pyvista
```

`--system-site-packages` reuses the module's Cray-optimised numpy/scipy and keeps the venv
smaller — the same pattern riptrace's own `setup_eessi_py.sh` uses, and the one LUMI's
training material shows on top of `cray-python`.

**Downsides, stated plainly:**

- It is explicitly on LUMI's discouraged list ([section 5.1](#51-what-lumi-tells-you-not-to-do-verbatim)).
- ~13 000 files on Lustre, against a 100k-inode `/project` quota that you also need for
  source, build trees and EasyBuild installs.
- **Version risk:** `cray-python`'s numpy is whatever CSC built. raysect 0.9.1 requires
  `numpy>=2` and raysect 0.8.1 requires `numpy<2` ([section 8](#8-raysect-numpy-and-opencv-the-version-traps)).
  If `cray-python` ships numpy 1.x, `--system-site-packages` hands you numpy 1 and you must
  use raysect **0.8.1**; if it ships numpy 2, use **0.9.1**. **The numpy version in
  `cray-python` is [UNVERIFIED]** — check with
  `python3 -c "import numpy; print(numpy.__version__)"` *before* installing raysect, and pick
  the matching pin. Do not let pip "fix" it by pulling a second numpy into the venv.
- It is not shareable as one artefact, so a colleague has to rebuild it.

### 5.5 Routes considered and rejected

| Route | Why not |
|---|---|
| **LUMI container wrapper** (`pip-containerize new --prefix <dir> req.txt`) | It works and solves the file-count problem, but LUMI's own page says it is *"NOT generally recommended for managing Conda/pip installations"* **[LUMI docs]**, and it is the awkward case for us: adding `pip install -e` source packages to a wrapped installation is only documented via `conda-containerize update --post-install <script>` **[LUMI docs]**, with nothing about editable installs. `cotainr` + `PYTHONPATH` is simpler |
| **`cray-python` alone** | LUMI scopes it at *"less than 5"* extra packages **[LUMI docs]**; we need pyvista+vtk, raysect, opencv at minimum |
| **EasyBuild a Python stack** | On the discouraged list **[LUMI docs]**, and no recipes exist for raysect/pyvista/OpenCV anyway |
| **A pre-built `/appl/local/containers/sif-images/` image** | Those are PyTorch / TensorFlow / JAX / AlphaFold / ROCm / mpi4py images **[LUMI docs]**; none carries pyvista+raysect+OpenCV. They are also *symlinks that change without notice*, so LUMI advises copying an image rather than building on the symlink |
| **EESSI** (riptrace's `env.sh` route) | LUMI availability [UNVERIFIED]; LUMI's own stack makes it unnecessary |

---

## 6. Clone the repositories

```bash
mkdir -p "$SRC" && cd "$SRC"

# --- irflow -----------------------------------------------------------------------
git clone git@github.com:LeCAD-PEG/irflow.git
cd irflow
git checkout iter-icrh-case        # or main; ask which branch you should be on

# raysect source: reference only (API docs in the .pyx/.pxd files). Shallow, the history
# is large.  Source: irflow/external/README.md
git submodule update --init --depth 1 external/raysect

# external/io_utils needs access to the private mbrank/io_utils and is NOT imported by
# irflow -- skip it if it fails.  Source: irflow/CLAUDE.md, external/README.md
git submodule update --init --depth 1 external/io_utils || \
    echo "io_utils submodule unavailable -- fine, irflow does not import it"
cd ..
```

> **Inode note.** `external/raysect` even shallow is a few thousand files, and you do not need
> it: irflow imports the *installed* raysect, and the submodule is reference material only. If
> `/project` inodes are tight, skip it.

```bash
# --- riptrace ---------------------------------------------------------------------
# Remote is Bitbucket: lecad-peg/riptrace (riptrace/CLAUDE.md). Ask the user for the URL
# and for access; Bitbucket SSH moved to ssh.bitbucket.org in Nov 2026.
git clone <<RIPTRACE_URL>> riptrace
cd riptrace
git submodule update --init --recursive        # pybind11, YAFLT, io_utils
```
Source: riptrace `README.md` §"Full rebuild from scratch" step 1 and `docs/installation.md`
§Clone, which also gives the explicit fallback
`git submodule update --init external/io_utils external/pybind11 external/YAFLT`.

> `io_utils` is needed **twice**: riptrace's `pyproject.toml` declares it as a dependency from
> `git+https://github.com/mbrank/io_utils.git@main`, and riptrace's benchmark drivers
> `import io_utils`. `pip` cannot fetch a `git+https` dependency from a node without network —
> that is documented in `setup_eessi_py.sh` as the thing that *"made every Python-driven
> campaign job fail on `No module named 'io_utils'`"*. Install it from the vendored submodule
> instead:
> ```bash
> python -m pip install --no-build-isolation --no-deps -e external/io_utils
> ```

---

## 7. Install irflow

**Container route (5a)** — nothing to install:

```bash
export PYTHONPATH=$SRC/irflow/src:$PYTHONPATH
```

**Container route (5b) or venv route (5.4)**:

```bash
cd "$SRC/irflow"
pip install -e ".[test]"
```
Source: irflow `README.md` §Install.

That installs `numpy`, `scipy`, `pyvista`, `pytest` (and `tomli` on Python 3.10). It does
**not** install riptrace, raysect, OpenCV or any solver — `pyproject.toml` says so explicitly
("Not on PyPI, install separately when the backend is used").

Go straight to [rung 1](#rung-1-the-irflow-test-suite) after
[section 8](#8-raysect-numpy-and-opencv-the-version-traps): the test suite needs no external
code and takes seconds.

---

## 8. raysect, numpy and OpenCV: the version traps

```bash
pip install "raysect==0.9.1" "opencv-python-headless<5"
```
(or, in the container route, the `pip:` section of `irflow_env.yml` in
[section 5.3](#53-route-a-recommended-a-cotainr-container) — same pins.)

**Why those exact pins:**

1. **raysect 0.8.1 does not work with numpy 2.** Its PyPI wheels are built against numpy 1.x
   and the import fails with
   `ValueError: numpy.dtype size changed, may indicate binary incompatibility. Expected 96 from C header, got 88`.
   **raysect 0.9.1** has numpy-2 wheels, keeps the barycentric `MeshIntersection` API that
   irflow uses, and passes the whole irflow test suite (irflow `CLAUDE.md`, "Known issues";
   confirmed here: the working environment runs raysect 0.9.1 with numpy 2.2.5 and all 187
   tests pass).
   PyPI metadata confirms the shape of the trap: **0.9.1 (Aug 2025) is the latest release and
   requires `numpy>=2`**; 0.8.1 has manylinux wheels for cp37–cp312, 0.9.1 for cp39–cp314
   (source: <https://pypi.org/pypi/raysect/json>).
   So: **numpy 2 → raysect 0.9.1. If something forces numpy 1 → raysect 0.8.1.** You cannot
   mix either pair the other way round. **On LUMI this decides itself in the venv route**: it
   is `cray-python`'s numpy version that picks your raysect — see
   [section 5.4](#54-route-b-fallback-cray-python--a-venv).
   `external/raysect` is pinned at tag v0.8.1 and is **reference only** — irflow imports
   whatever raysect is importable (`external/README.md`). If you ever need to build from
   source: `cd external/raysect && pip install .`
2. **OpenCV 5 removed `cv2.undistortPointsIter`**, used at
   `src/irflow/backends/optical/raysect_cameras.py:233` (re-verified). With OpenCV 5 the
   `opencv` and `vectors` cameras raise `AttributeError` and 7 tests fail (irflow
   `CLAUDE.md`). Hence `<5`.
3. **OpenCV is required for *any* raysect run, not only for calibrated cameras.**
   Re-verified by reading the code: `import cv2` is at module level in
   `raysect_cameras.py:25`, and `raysect.py:34` imports that module unconditionally
   (`from irflow.backends.optical.raysect_cameras import check_camera, make_camera`). So a
   plain `pinhole` camera also needs cv2. This **contradicts** irflow's own `CLAUDE.md`
   ("`opencv-python` is needed only for `opencv` cameras") — see
   [section 16](#16-conflicts-found-between-documentation-and-code).
   Use `opencv-python-headless` on LUMI: the plain `opencv-python` wheel pulls in GUI/X
   libraries that are useless on a compute node and add thousands of files.

Check:

```bash
python -c "import raysect, numpy, cv2; print(raysect.__version__, numpy.__version__, cv2.__version__)"
# expect something like: 0.9.1 2.2.5 4.14.0
```

---

## 9. Build riptrace: CPU/OpenMP, the supported path

**Build the CPU/OpenMP path and only that.** On LUMI this is not a preference, it is the only
path that configures at all ([section 10](#10-riptrace-on-lumi-g-a-porting-task-not-a-build-step)).
It is also the known-good path: it was fast enough for WEST-scale cases (a 460k-triangle WEST
chain ran in 31 s; MAST-U went from 10 min serial to 32 s with 8 OpenMP threads — irflow
`CLAUDE.md` work log), and it is the only path irflow has ever driven in production. LUMI-C
gives you **128 cores on one node** **[LUMI docs]**, which is 4× the 36 cores the WEST
campaign used.

### 9.1 Prerequisites

Source: riptrace `docs/installation.md` §Prerequisites (CPU-only tab).

| Requirement | Tested by the project | On LUMI **[LUMI docs]** |
|---|---|---|
| Python | ≥ 3.8 (use the same interpreter as irflow) | `cray-python`, or your container |
| C++ compiler | gcc 11 or 12; any C++17 compiler works (the alpaka paper build used GCC 13.2) | `PrgEnv-gnu` |
| CMake | **≥ 3.25** (`CMakeLists.txt:1` says `cmake_minimum_required(VERSION 3.25)`) | `buildtools/<ver>` — contains CMake, Ninja, flex, bison, autotools, patchelf |
| Ninja | the compile scripts use `-G Ninja` | `buildtools/<ver>` |
| OpenMP | ships with gcc | — |
| MPI | optional, only with `-DUSE_MPI=ON` — **leave it off** | `cray-mpich` comes with `PrgEnv-*` |

> **The exact CMake and Ninja versions inside `buildtools/<ver>` are [UNVERIFIED]** — the LUMI
> Software Library lists the tools but not their versions per release. Check with
> `module spider buildtools/<ver>` and then `cmake --version`; you need ≥ 3.25. Note that
> `buildtools/25.09` and `/26.03` also ship a `CMake3` variant **[LUMI docs]**, which suggests
> the default CMake is 4.x — if riptrace trips over CMake 4 policy changes, that variant is
> where to look.

Python build dependencies, verbatim from riptrace `docs/installation.md` / `README.md`:

```bash
pip install --user pybind11 scikit-build-core numpy scipy matplotlib
```
> **Drop the `--user`** inside a venv — install into the venv instead
> (`pip install pybind11 scikit-build-core numpy scipy matplotlib`). A `--user` install is
> also actively harmful here: `riptrace/CLAUDE.md` §"Which `riptrace` Python imports" explains
> that the editable install's `.pth` hook in **user** site-packages wins over `PYTHONPATH`, and
> `env_eessi.sh` sets `PYTHONNOUSERSITE=1` precisely so that *"a stale ~/.local riptrace must
> not shadow this build"*. On LUMI there is a second reason: `~/.local` is on `/users`, with a
> 20 GB / 100k-file quota **[LUMI docs]**.

### 9.2 Build

```bash
cd "$SRC/riptrace"
module load LUMI/25.03 partition/C      # the default version from section 2; NOT module --force purge
module load PrgEnv-gnu
module load buildtools/25.03
module load cray-python                 # or activate your venv / use the container's python
source /project/project_$PROJID/irflow-venv/bin/activate   # venv route

./compile_cpu.sh
```

Sources: riptrace `README.md` §"Full rebuild from scratch" step 3, `CLAUDE.md` §"Build on an
HPC system", `docs/installation.md` §"CPU build".

> riptrace's `env.sh` is written around EESSI and falls back to the host `module` command when
> `/cvmfs/software.eessi.io` is absent. On LUMI, where EESSI availability is [UNVERIFIED], load
> the LUMI modules yourself as above rather than relying on that fallback — and print what you
> got (`which cmake; $CXX --version`), because the whole class of bug described in
> [the Lmod-shadowing entry](#lmod-shadowing-site-modules-win-over-a-cvmfs-stack) is about
> `module load` silently resolving to a different tree than you expect.

What `compile_cpu.sh` actually does (read from the script, so you can do it by hand if it
fails):

```bash
source scripts/env.sh                      # shim -> repo-root env.sh
PYBIND11_DIR=$(python3 -c "import pybind11; print(pybind11.get_cmake_dir())")
cmake -B build/cpu -S . -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DUSE_MPI=OFF \
    -DBUILD_PYTHON_MODULE=ON -DBUILD_RUNNER=ON \
    -Dpybind11_DIR="$PYBIND11_DIR"
cmake --build build/cpu -j"$(nproc)"
cp build/cpu/riptrace.cpython-*.so riptrace_py/
SKBUILD_BUILD_DIR=build/cpu CMAKE_ARGS="-DUSE_MPI=OFF" pip install -e . --no-build-isolation
```

> ⚠ **`-j$(nproc)` on a LUMI login node is a policy violation waiting to happen.** On a login
> node `nproc` reports the login node's cores, and LUMI caps a login-node process at **24
> CPU-core-hours** and terminates fair-use violations *"without warning"* **[LUMI docs]**.
> Build in a job:
> ```bash
> srun --account=project_$PROJID --partition=debug --time=00:30:00 \
>      --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=32G \
>      bash -lc 'cd '"$SRC"'/riptrace && ./compile_cpu.sh'
> ```
> `debug` allows 30 minutes, which should be ample; if not, use `small`. The compile scripts
> hard-code `-j"$(nproc)"`, and inside a job with `--cpus-per-task=16` that still reports 128
> on LUMI-C — so if you want a bounded build, run the three CMake commands above by hand with
> your own `-j`.

Outputs (riptrace `docs/reference/build_options.md` §"Output layout"):

| Path | What |
|---|---|
| `build/cpu/riptrace.cpython-*.so` | pybind11 module, also staged into `riptrace_py/` |
| `build/cpu/riptrace_runner` | standalone CPU executable |
| `build/cpu/riptrace_build_manifest.json` | build manifest, written at *configure* time |
| `riptrace_py/_builds/<id>.json` | registry copy, so Python finds the build |

### 9.3 Optional: the C++ unit tests

```bash
cd build/cpu && ctest        # riptrace/CLAUDE.md: "6 tests, all must pass"
```

### 9.4 Make irflow use it

irflow's riptrace backend imports `riptrace_py` directly
(`src/irflow/backends/flt/riptrace.py`: `from riptrace_py.riptrace_case import RipTraceCase`,
`from riptrace_py.riptrace_mesh import Shadow, Target`). The `pip install -e .` at the end of
`compile_cpu.sh` is what makes that work. Threads are requested through the step config:

```python
config_flt = {..., "hpc": {"backend": "mpi", "omp_threads": 16}}   # match --cpus-per-task
```
**`"mpi"` is riptrace's name for its OpenMP-threaded CPU backend; `"cpu"` is the serial path**
(riptrace `README.md` §`hpc_params`, `CLAUDE.md` §Running; irflow `CLAUDE.md`). irflow passes
`mode="inprocess"` unconditionally
(`riptrace.py: RipTraceHPCParams(backend=..., mode="inprocess")`), so riptrace's Slurm
submission mode and its multi-GPU executable are **not reachable through irflow**.

On LUMI-C you can push `omp_threads` to 128 on a whole node, but note the shape of the machine
**[LUMI docs]**: 2 sockets, 4 NUMA quadrants, 8-core CCDs sharing 32 MiB L3. A KD-tree trace is
memory-latency bound, so measure 16 / 32 / 64 / 128 before assuming 128 is best, and bind
threads (`OMP_PLACES=cores`, `OMP_PROC_BIND=spread` are LUMI's recommended starting point
**[LUMI docs]**).

---

## 10. riptrace on LUMI-G: a porting task, not a build step

> **Bottom line: do not attempt this. CPU/OpenMP is the supported path today, and nothing in
> the irflow workflow needs a GPU** — `simple1d` is vectorised NumPy, raysect is CPU-only
> multiprocessing, and riptrace CPU was fast enough for every WEST-scale case this project has
> run. The GPU question is a riptrace development item, not a prerequisite for a first result
> on LUMI.

LUMI-G is AMD (MI250X, `gfx90a`) **[LUMI docs]**. riptrace's GPU backends are CUDA. The
documented AMD/HIP escape hatch **does not work as written**, and that is a verified statement
about the code, not a suspicion.

### 10.1 What exists

riptrace has two GPU backends, both pulled in by CMake `FetchContent` at configure time (so:
network needed when you run `cmake`):

| Backend | Library | CMake flag | Status |
|---|---|---|---|
| `alpaka` | alpaka 2.1.1 (`backends/alpaka/CMakeLists.txt:18`) | `-DBUILD_ALPAKA_GPU=ON` | **CUDA only.** `compile_alpaka.sh` drives it |
| `alpaka3` | alpaka 3 @ pinned commit `0aa3c74ef4ae365ed061e4819d45dd6c13010584` (`backends/alpaka3/CMakeLists.txt:46-50`) | `-DBUILD_ALPAKA3_GPU=ON` | Multi-GPU MPI exe works (CUDA); **the single-GPU kernel is documented as out of sync with the pinned commit and "being re-synced"** (riptrace `README.md`) |

### 10.2 Why the documented AMD path cannot configure — three verified findings

The docs advertise HIP. `riptrace/README.md:466-468` and
`riptrace/docs/reference/build_options.md:121`:

> "`RIPTRACE_ALPAKA3_ACC` (`cuda` default, or `hip` for AMD GPUs on LUMI — add
> `-DCMAKE_HIP_ARCHITECTURES=gfx90a`)"

**Finding 1 — the CUDA language is enabled unconditionally.** `riptrace/CMakeLists.txt:1-8`,
re-read for this revision, verbatim:

```cmake
cmake_minimum_required(VERSION 3.25)
# Enable CUDA at the project level when alpaka GPU is requested so language
# ordering is consistent across the alpaka subdirs and the pybind module.
if(BUILD_ALPAKA_GPU OR BUILD_ALPAKA3_GPU)
    project(riptrace LANGUAGES C CXX CUDA)
else()
    project(riptrace LANGUAGES C CXX)
endif()
```
The condition tests the *backend* flag, **not** `RIPTRACE_ALPAKA3_ACC`. So
`-DBUILD_ALPAKA3_GPU=ON -DRIPTRACE_ALPAKA3_ACC=hip` still enables the CUDA language at
`project()`, and on a machine with no `nvcc` CMake dies immediately with
`No CMAKE_CUDA_COMPILER could be found`. LUMI has no CUDA toolkit.

**Finding 2 — `CMAKE_HIP_ARCHITECTURES` is never read by the project.** A grep over every
`CMakeLists.txt` and `*.cmake` in the riptrace tree returns **no match**; the string appears
*only* in the two documentation files quoted above. There is no `enable_language(HIP)` either
(the only `enable_language(CUDA)` in the tree is inside `external/pybind11/tests/`). The HIP
branch that does exist, `backends/alpaka3/CMakeLists.txt:57-66`, only flips alpaka's own
options:

```cmake
set(RIPTRACE_ALPAKA3_ACC "cuda" CACHE STRING "alpaka3 device backend: cuda|hip")
if(RIPTRACE_ALPAKA3_ACC STREQUAL "cuda")
    ...
elseif(RIPTRACE_ALPAKA3_ACC STREQUAL "hip")
    set(alpaka_DEP_HIP    ON CACHE BOOL "" FORCE)
    set(alpaka_HIP_AmdGpu ON CACHE BOOL "" FORCE)
    set(alpaka_EXEC_GpuHip ON CACHE BOOL "" FORCE)
endif()
```
So the variable the documentation tells you to set is inert, and the GPU architecture is never
communicated to the HIP compiler.

**Finding 3 — no HIP build has ever been run, anywhere in either repo.** There is no
`compile_hip.sh`, no AMD job script, no `gfx90a` result, no ROCm build artefact. Every build
script, every Slurm script and every benchmark output in the repository is CUDA. And
`env.sh` pins `MOD_ROCM=ROCm/6.0.0` with the in-file comment
`# LUMI/AMD; version may need site override` — a module name that is **not** in LUMI's current
supported ROCm list (`6.2.2`, `6.2.4`, `6.3.4-extras`, `6.4.4`, `7.0.3` **[LUMI docs]**).

### 10.3 Scope of the port, if the user ever asks for it

This is a development project on a **read-only repository**, and it must not be started
without the user's explicit agreement. Sketch, in dependency order:

1. **Make the language declaration conditional.** `CMakeLists.txt:4-5` must branch on the
   accelerator, not just the backend flag — roughly
   `project(riptrace LANGUAGES C CXX)` plus `enable_language(CUDA)` *or*
   `enable_language(HIP)` depending on `RIPTRACE_ALPAKA3_ACC`. CMake has supported `HIP` as a
   first-class language since 3.21, so the 3.25 minimum is not a blocker.
2. **Wire the architecture through.** Set `CMAKE_HIP_ARCHITECTURES` (default `gfx90a` for
   LUMI-G **[LUMI docs]**) and make sure it reaches alpaka's targets, so that the docs'
   `-DCMAKE_HIP_ARCHITECTURES=gfx90a` stops being inert.
3. **Check alpaka 3's HIP backend against the pinned commit.** riptrace pins alpaka 3 at
   `0aa3c74…` (2026-06-23, "paper build"). Confirm that commit's HIP backend supports the
   ROCm version you load and compiles riptrace's kernels at the C++ standard riptrace requires
   — alpaka's CUDA and HIP backends do not always have the same compiler-version floor. If
   they diverge, bumping `RIPTRACE_ALPAKA3_TAG` changes the numerics baseline and needs its own
   validation.
4. **Pick a ROCm module and a compiler.** From LUMI's list, `rocm/6.3.4-extras` with
   `LUMI/25.03`, or `rocm/6.4.4` with CPE 25.09 **[LUMI docs]**. `rocm/7.0.3` is documented as
   single-GPU only (RCCL incompatible), which is fine for a single-GCD test and wrong for
   multi-GPU. `rocm/6.2.4` must be loaded *after* `PrgEnv-amd` for the compiler wrappers.
5. **Validate numerically**, against the MNEW8 reference numbers in
   [rung 3](#rung-3-the-riptrace-mast-u-benchmark). A GPU build that compiles and produces
   plausible-but-wrong heat flux is the expensive failure mode here; riptrace's own
   `CLAUDE.md` warns about exactly that for stale builds.
6. **Then the irflow side, which is a separate blocker.** Even a working single-GCD build would
   not give you a multi-GPU run through irflow: irflow forces `mode="inprocess"`, and
   riptrace's multi-GPU path is a separate MPI executable (`riptrace_alpaka3_mgpu`) driven by
   `RipTraceHPCParams(backend="alpaka3_mgpu", mode="slurm")`. Wiring that in is its own open
   item needing user approval.

Realistic cost: items 1–2 are a day if alpaka cooperates; item 3 is open-ended; item 5 is a
day. Compare that with "riptrace CPU on 128 LUMI-C cores already runs the WEST case in under a
minute", and the recommendation is obvious.

### 10.4 Recommended LUMI plan

1. **CPU/OpenMP for everything**: `"hpc": {"backend": "mpi", "omp_threads": 128}` on a whole
   LUMI-C node, or 16–32 on `small`.
2. Scale by **cores and jobs-per-case**, not by GPU. One WEST campaign used four jobs of
   8–24 min on 36 cores (irflow `CLAUDE.md` work log); LUMI-C has 128 cores per node and
   `small` allows up to 4 nodes for 3 days **[LUMI docs]**.
3. Only then, as a separate scoped task with the user's agreement, [section 10.3](#103-scope-of-the-port-if-the-user-ever-asks-for-it).

### 10.5 If you ever do run a riptrace GPU binary: the stack limit

`ulimit -s unlimited` is mandatory for the multi-GPU binary — the rank-0 recursive KD-tree
build (depth 48) overflows the default 8 MB stack and segfaults in `build_kdtree_box`. And
`mpirun`/`srun` **do not propagate it**, so raise it inside each rank (riptrace `README.md`,
`docs/installation.md`, `CLAUDE.md`):

```bash
srun -n <N_GPUS> bash -c 'ulimit -s unlimited; exec "$@"' _ \
    ./build/alpaka3_mgpu/backends/alpaka3/riptrace_alpaka3_mgpu [max_points] [nTrace] [blockSize]
```
Worth setting in the CPU jobs too — the KD-tree is built on the CPU path as well
([section 15](#15-slurm-job-scripts-for-lumi) does).

---

## 11. The code-paths file

Machine-specific paths to *external solvers* live in a TOML file, deliberately kept out of the
case configs so that case scripts stay portable (`src/irflow/code_paths.py`,
`templates/code_paths.toml`, irflow `CLAUDE.md`).

**Lookup order** (`code_paths.py: find_code_paths_file`):

1. an explicit path passed in code,
2. `$IRFLOW_CODE_PATHS`,
3. `~/.config/irflow/code_paths.toml`,
4. nothing found → every code is expected to be on `PATH`.

On LUMI, prefer option 2 with the file on `/project`: `$HOME` is only 20 GB / 100k files
**[LUMI docs]**, a container does not see `$HOME/.config` unless you bind it, and a
project-space file is visible to your colleagues.

```bash
mkdir -p /project/project_$PROJID/irflow-config
cp "$SRC/irflow/templates/code_paths.toml" /project/project_$PROJID/irflow-config/code_paths.toml
export IRFLOW_CODE_PATHS=/project/project_$PROJID/irflow-config/code_paths.toml
```

```toml
# $IRFLOW_CODE_PATHS
[openfoam]
# OpenFOAM environment script that is sourced before running OpenFOAM utilities
bashrc = "/project/project_<<PROJECT_ID>>/irflow-config/openfoam_module_bashrc.sh"

[elmerfem]
# Directory with ElmerGrid and ElmerSolver executables
bin_dir = "/project/project_<<PROJECT_ID>>/elmer/bin"
```

How it is used:

- **OpenFOAM:** `backend.py` writes a shell script that does `cd <case>; source <bashrc>`,
  then checks `WM_PROJECT_VERSION` and aborts with
  `ERROR: OpenFOAM environment not loaded.` if it is empty
  (`openfoam/templates.py: write_openfoam_sh_script`). The path must be a *file* or you get
  `FileNotFoundError: OpenFOAM bashrc does not exist`.
- **ElmerFEM:** `elmerfem.py: elmer_executable()` prefixes `bin_dir` to `ElmerGrid` /
  `ElmerSolver`, or falls back to `PATH`.

> **Module-based OpenFOAM: use a wrapper bashrc.** This is the right pattern on LUMI, because
> OpenFOAM comes from EasyBuild/Lmod there ([section 12](#12-openfoam-on-lumi-optional-off-the-critical-path)).
> Because irflow only ever *sources* the path you give it, a tiny script that loads modules
> works (irflow `CLAUDE.md` §"Instructions for an AI agent on an HPC machine", item 4):
> ```bash
> cat > /project/project_$PROJID/irflow-config/openfoam_module_bashrc.sh <<'EOF'
> # Wrapper so irflow can "source" a module-provided OpenFOAM on LUMI.
> # No "module --force purge" -- LUMI's docs say that breaks system modules.
> module load LUMI/25.03 partition/C
> module load OpenFOAM/<version-from-module-spider>
> EOF
> ```
> It must leave `WM_PROJECT_VERSION` set and `foamMultiRun`, `ideasUnvToFoam`,
> `splitMeshRegions`, `foamToVTK` on `PATH`. Test it by hand first:
> ```bash
> bash -c 'source /project/project_'"$PROJID"'/irflow-config/openfoam_module_bashrc.sh
>          echo "$WM_PROJECT_VERSION"; which foamMultiRun ideasUnvToFoam splitMeshRegions foamToVTK'
> ```

---

## 12. OpenFOAM on LUMI (optional, off the critical path)

**Read this before touching OpenFOAM.** irflow's OpenFOAM backend has three properties that
make it unsuitable for a first run at WEST/ITER mesh sizes (irflow `CLAUDE.md`, "Known issues"
+ the HPC instructions section):

- irflow runs `foamMultiRun` **serially** — no `decomposePar`, no `mpirun`, no `srun`. A 128-
  core LUMI-C node buys you nothing.
- the coded plasma boundary condition does a **brute-force inverse-distance interpolation over
  all FLT points for every face at every time step**: O(N_faces × N_FLT) per step.
- it computes `k(T)` itself and supports only constant `kappa` or `kappaCoeffs<8>`; a `table`
  heat conductivity makes the solver stop with a `FatalError`.

Fixing this (Python-side interpolation + a stock BC, parallel runs) is Phase 4 item 2 of the
project plan and **changes the physics setup — propose it, do not just do it.**

There is a LUMI-specific reason to be careful too. The LUMI Software Library's OpenFOAM page
warns **[LUMI docs]** that *"OpenFOAM's file access strategies … do not scale to thousands of
MPI ranks but can take down a supercomputer filesystem"*. irflow's serial single-region run is
nowhere near that regime, but it is a reminder that OpenFOAM on Lustre needs attention, not
defaults.

### 12.1 Use LUMI's EasyBuild recipes — do not build from source

**You do not need to compile OpenFOAM on LUMI.** The LUMI Software Library ships EasyBuild
recipes for both upstream branches **[LUMI docs]**:

| Branch | Versions with recipes | Toolchains |
|---|---|---|
| openfoam.**org** (`N` numbering) | **10**, **12** (+patch releases), **13** (+patch releases) | `cpeGNU-23.09`, `cpeGNU-24.03`, `cpeGNU-25.03` |
| openfoam.org **dev** | dated snapshots `20260130`, `20260709`, `20260907` | — (provided "as templates without warranty") |
| openfoam.**com** (`vYYMM`) | `v2312`, `v2506` | `cpeGNU-23.09`, `cpeGNU-24.03`, `cpeGNU-25.03`, `cpeGNU-26.03` |
| archived, unsupported | 9, v2106 | — |

**irflow needs `foamMultiRun`, which exists in OpenFOAM-dev / v11+ from openfoam.org — the
`.org` fork, *not* `.com`/ESI.** So your candidates on LUMI are **OpenFOAM 12 or 13**
(`cpeGNU-24.03` / `cpeGNU-25.03`), or one of the dated `dev` snapshots. Check first whether
one is already installed centrally:

```bash
module load LUMI/25.03 partition/C
module spider OpenFOAM           # is one already there?
```

If not, install it into project space with EasyBuild-user **[LUMI docs]**:

```bash
module --force unload LUMI                               # before changing EBU_USER_PREFIX
export EBU_USER_PREFIX=/project/project_$PROJID/EasyBuild
module load LUMI/25.03 partition/C
module load EasyBuild-user
eb OpenFOAM-13-cpeGNU-25.03.eb -D                        # dry run first: check the exact name
eb OpenFOAM-13-cpeGNU-25.03.eb -r                        # -r resolves dependencies
```
> **The exact easyconfig file names are [UNVERIFIED]** — the Software Library lists versions
> and toolchains but the recipe filenames follow the pattern
> `PackageName-Version-Toolchain-VersionSuffix.eb` **[LUMI docs]** and must be read off the
> library or found with `eb --search OpenFOAM`. Always `-D` before the real run.
>
> `module --force unload LUMI` before changing `EBU_USER_PREFIX` is LUMI's own instruction
> **[LUMI docs]**: otherwise *"the old user module directories will not be removed from the
> module search path, even if you reload the LUMI module."* This is the one documented use of
> `--force`, and it is an *unload* of one module, not a `--force purge`.

**This is a long build.** Do it in a `small` job, not on a login node (OpenFOAM is ~1.5 M
lines of C++, and LUMI caps a login-node process at 24 CPU-core-hours **[LUMI docs]**):

```bash
srun --account=project_$PROJID --partition=small --time=04:00:00 \
     --nodes=1 --ntasks=1 --cpus-per-task=32 --mem=64G \
     bash -lc 'export EBU_USER_PREFIX=/project/project_'"$PROJID"'/EasyBuild
                module load LUMI/25.03 partition/C EasyBuild-user
                eb OpenFOAM-13-cpeGNU-25.03.eb -r'
```
> **The EasyBuild route's build time and memory on LUMI are [UNVERIFIED]**; 4 h / 32 cores /
> 64 GB is a conservative first guess based on openfoam.org's own statement that the full
> source compiles in "~4 minutes" with 64 cores and fast disk, and in "~2 hours" sequentially.
> Watch `sacct` and adjust.

Verify:

```bash
bash -lc 'module load LUMI/25.03 partition/C; module load OpenFOAM/<ver>
          echo "$WM_PROJECT_VERSION"
          which foamMultiRun ideasUnvToFoam splitMeshRegions foamToVTK'
```
All four must resolve — they are the executables irflow calls (`openfoam/backend.py`). Then
point `[openfoam] bashrc` at a wrapper script that loads those modules
([section 11](#11-the-code-paths-file)).

### 12.2 If you must build from source anyway

Only if no suitable `.org` recipe can be made to work. All steps below are quoted from
openfoam.org's "Compiling OpenFOAM from Source Code" pages (fetched; see
[section 17](#17-sources)).

**(1) Software for compilation** — <https://openfoam.org/download/source/software-for-compilation/>:
> Git; a compiler, "either GCC version 5.5 or above; or LLVM Clang version 16 or above
> (possibly earlier); or the Intel oneAPI DPC++/C++ Compiler version 2021.3.0 or above";
> FLEX ("fast lexical analyser, used by OpenFOAM for reading files of third-party format");
> CMake ("build software for compiling ParaView"); OpenMPI.

On LUMI you have no `sudo`: get these from modules — `PrgEnv-gnu` for the compiler,
`buildtools/<ver>` which contains **both CMake and Flex** **[LUMI docs]** (flex is the
dependency most often missing elsewhere), and `cray-mpich` from the programming environment.

**(2) Download** — <https://openfoam.org/download/source/downloading-source-code/>:
> ```bash
> git clone https://github.com/OpenFOAM/OpenFOAM-dev.git
> git clone https://github.com/OpenFOAM/ThirdParty-dev.git
> ```
> "The instructions are written for the OpenFOAM-dev and ThirdParty-dev repositories; for the
> OpenFOAM-14 and ThirdParty-14 repositories, substitute the extension (dev → 14)".

Clone both into the **same parent directory**, because OpenFOAM looks for `ThirdParty-*` as a
sibling. Put that parent on `/project`, not `/users`.

**(3) Environment** — <https://openfoam.org/download/source/setting-environment/>:
> add to `$HOME/.bashrc`: `source $HOME/OpenFOAM/OpenFOAM-dev/etc/bashrc`, then
> `source $HOME/.bashrc`; verify with `echo $WM_PROJECT_DIR`.

Do **not** put that in `.bashrc` on LUMI — it pollutes every login shell and every job, on a
machine whose module environment is already delicate. Source it on demand, which is exactly
what irflow's code-paths mechanism does for you.

**(4) Third-party software** — <https://openfoam.org/download/source/third-party/>:
> "by default, system packages are used for most software"; Scotch/PT-Scotch and Zoltan
> (decomposition) are compiled automatically during the main build; ParaView is built
> separately with `./makeParaView -version 5.11.2`; system installations are selected by
> setting `SCOTCH_TYPE=system`, `ZOLTAN_TYPE=system`, `ParaView_TYPE=none` in a `prefs.sh`.

For irflow you need **no ParaView at all** — the workflow writes `.vtp`/`.pvd`/`.vti` files and
you visualise them elsewhere (on LUMI, in the `lumid` visualisation partition or off-site). Set
`ParaView_TYPE=none` in `prefs.sh`; it removes the single biggest chunk of the build, and a
large number of files.

**(5) Compile** — <https://openfoam.org/download/source/compiling-openfoam/>:
> ```bash
> ./Allwmake -q -j <n>          # "With 64 cores and fast disk, the entire code
>                               #  (1.5M lines) can compile in ~4 minutes."
> ./Allwmake                    # sequential: ~2 hours, but easier to read errors
> git pull && ./Allwmake -update      # after pulling changes
> wcleanPlatform && ./Allwmake        # clean rebuild
> ```

In a LUMI job:

```bash
srun --account=project_$PROJID --partition=small --time=02:00:00 \
     --nodes=1 --ntasks=1 --cpus-per-task=32 --mem=64G \
     bash -lc 'source /project/project_'"$PROJID"'/OpenFOAM/OpenFOAM-dev/etc/bashrc
                cd "$WM_PROJECT_DIR" && ./Allwmake -q -j 32'
```

> **Version caveat.** irflow's OpenFOAM dictionary templates are covered by golden-file tests
> (`tests/test_openfoam_golden.py`) that were written against OpenFOAM-dev as of November 2026,
> and only *constant* material properties have ever been run. A different OpenFOAM version may
> want different dictionary syntax — which is a live risk if you install OpenFOAM 12 or 13
> from a LUMI recipe rather than `dev`. If the golden tests pass but the solver complains, that
> is where to look — and `IRFLOW_UPDATE_GOLDEN=1` must only be used for *intended* output
> changes.

---

## 13. ElmerFEM (optional)

Build this only if the user asks. irflow's Elmer backend writes **one boundary condition per
plasma triangle**, which does not scale (the MAST-U case already has 6180 BCs) — a known open
issue, with a single-BC + interpolation rework planned as Phase 4 item 1.

**Check LUMI first:** `module spider Elmer`. **Whether the LUMI Software Library has an
ElmerFEM recipe is [UNVERIFIED]** — it did not appear in the package overview that was
fetched, but that overview was read for Python packages and may be incomplete. If a recipe
exists, use `eb <recipe> -r` as in [section 12.1](#121-use-lumis-easybuild-recipes--do-not-build-from-source)
and skip the rest of this section.

Upstream instructions, from
<https://raw.githubusercontent.com/ElmerCSC/elmerfem/devel/compilation_instructions/Ubuntu.md>:

```bash
# prerequisites (Ubuntu 24.04 names; get the equivalents from LUMI modules)
sudo apt install git cmake build-essential gfortran libopenmpi-dev libblas-dev liblapack-dev \
    qtscript5-dev libqt5svg5-dev libqwt-qt5-dev libnetcdf-dev libnetcdff-dev libmumps-dev libparmetis-dev

git clone https://github.com/ElmerCSC/elmerfem.git
cd elmerfem
mkdir build
cd build
cmake -DWITH_ELMERGUI:BOOL=TRUE -DWITH_OpenMP:BOOLEAN=TRUE -DWITH_MPI:BOOL=TRUE \
      -DWITH_ElmerIce:BOOLEAN=TRUE -DWITH_Mumps:BOOL=TRUE \
      -DCMAKE_INSTALL_PREFIX=<install-path> ../..
make
sudo make install
```

**Two problems with that command on a cluster, both flagged rather than silently fixed:**

1. The source path `../..` looks wrong — from `elmerfem/build` the source directory is `..`.
   Treat it as an upstream typo and use `..`.
2. `WITH_ELMERGUI=TRUE` drags in Qt5/Qwt and a GUI you cannot use on a compute node, and
   `WITH_ElmerIce` is irrelevant here. irflow needs only `ElmerGrid` and `ElmerSolver`.

A headless LUMI variant (adapted, **[UNVERIFIED — not built for this guide]**):

```bash
module load LUMI/25.03 partition/C
module load PrgEnv-gnu buildtools/25.03
cd "$SRC/elmerfem" && mkdir -p build && cd build
cmake -DWITH_ELMERGUI=FALSE -DWITH_OpenMP=TRUE -DWITH_MPI=TRUE \
      -DCMAKE_INSTALL_PREFIX=/project/project_$PROJID/elmer ..
make -j 16 && make install
```
Run this inside a `small` or `debug` job, not on a login node. BLAS/LAPACK come from Cray
LibSci in `PrgEnv-*`; if CMake cannot find them, `module load cray-libsci` and point
`-DBLAS_LIBRARIES`/`-DLAPACK_LIBRARIES` at it.

Then set `[elmerfem] bin_dir = "/project/project_<<PROJECT_ID>>/elmer/bin"` in
[`$IRFLOW_CODE_PATHS`](#11-the-code-paths-file).

> Elmer needs **short paths**: its VTK writer crashed on long absolute `Mesh DB` paths, which
> is why irflow writes `Mesh DB` relative to the step directory (irflow `CLAUDE.md`). LUMI's
> `/scratch/project_465XXXXXX/...` paths are long, so expect this to matter.

---

## 14. The verification ladder

Climb it in order. Each rung is independently checkable and tells you which layer broke.

Throughout, `PY` is whatever your Python route from
[section 5](#5-the-python-environment-on-lumi) makes it:

```bash
# container route (5a)
export CONTAINER=/project/project_$PROJID/containers/irflow.sif
export BINDS="-B /project/project_$PROJID -B /scratch/project_$PROJID"
export PYTHONPATH=$SRC/irflow/src:$PYTHONPATH
PY="singularity exec $BINDS $CONTAINER python3"

# venv route (5.4)
# source /project/project_$PROJID/irflow-venv/bin/activate ; PY="python3"
```

### Rung 0: the environment imports

**Command** (seconds):
```bash
$PY -c "import numpy, scipy, pyvista, raysect, cv2; import irflow; print('ok', irflow.__file__)"
```
**Good:** `ok /project/project_<ID>/irflow-src/irflow/src/irflow/__init__.py`.
**Most likely failure:** `ValueError: numpy.dtype size changed ... Expected 96 from C header,
got 88` → raysect/numpy mismatch, see [section 8](#8-raysect-numpy-and-opencv-the-version-traps).
On LUMI, a second likely failure is `ModuleNotFoundError: No module named 'irflow'` from
inside a container that cannot see `/project` — **bind it** ([section 5.3](#53-route-a-recommended-a-cotainr-container)).

### Rung 1: the irflow test suite

> **This is the first thing that must pass. It needs no external code at all.**

**Command** (~4 s measured; allow a minute on a cold Lustre cache):
```bash
cd "$SRC/irflow"
$PY -m pytest
```
**Good:** `187 passed` (measured twice on the ITER SDCC machine, most recently for this
revision: `187 passed, 2 warnings in 4.70s`; irflow `CLAUDE.md` still says 175 — the suite has
grown).
**Note:** the optical tests use `pytest.importorskip("raysect")` and `importorskip("cv2")`, so
a run without those two reports *passed with skips* rather than failures. If you see skips,
rung 4a will not work — fix [section 8](#8-raysect-numpy-and-opencv-the-version-traps) first.
**Most likely failures:**

| Symptom | Cause | Fix |
|---|---|---|
| `7 failed ... AttributeError: module 'cv2' has no attribute 'undistortPointsIter'` | OpenCV 5 | pin `opencv-python-headless<5` |
| collection error on `import raysect` | raysect/numpy pair | see [section 8](#8-raysect-numpy-and-opencv-the-version-traps) |
| `ModuleNotFoundError: No module named 'irflow'` | not installed, wrong venv, or `/project` not bound into the container | `pip install -e ".[test]"`, or add `-B /project/project_$PROJID` |
| the test run is slow (minutes, not seconds) | Lustre metadata, first import of 13 000 small files | expected once; if it stays slow, that is the argument for the container route |

### Rung 2: riptrace imports

**Command** (seconds), verbatim from riptrace `README.md` §Verify:
```bash
python3 -c "import riptrace; print([f for f in dir(riptrace) if not f.startswith('_')])"
python3 -c "import riptrace_py; print(riptrace_py.capabilities)"
python3 -c "from riptrace_py.riptrace_case import RipTraceCase; print(RipTraceCase)"
```
**Good** — the README documents
`['FLTNumericalParameters', 'Output', 'run', 'run_minimal', 'run_serial', 'trace']`; the
current build also exports `trace_lines` (verified), so an extra entry is fine. `capabilities`
should print something like:
```
RipTrace capabilities:
  registered build: /project/project_465XXXXXX/irflow-src/riptrace/build/cpu  [2026-11-27T...]
  python module   : .../riptrace.cpython-311-x86_64-linux-gnu.so
  in-process      : cpu, mpi
  multi-GPU exe   : <not built>
  CPU runner      : .../riptrace/build/cpu/riptrace_runner
  SLURM           : yes
```
`in-process: cpu, mpi` is what a correct CPU build looks like. On LUMI, `multi-GPU exe:
<not built>` is the **expected and desired** state ([section 10](#10-riptrace-on-lumi-g-a-porting-task-not-a-build-step)).
**Most likely failures:**

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'riptrace'` | `pip install -e .` step of `compile_cpu.sh` did not run | re-run `./compile_cpu.sh`, or `pip install -e . --no-build-isolation` |
| `No module named 'io_utils'` | `git+https` dependency unreachable | `pip install --no-build-isolation --no-deps -e external/io_utils` |
| imports the *wrong* `.so` | a stale `~/.local` editable install shadows it | `PYTHONNOUSERSITE=1`, or `python3 -s -c "import riptrace; print(riptrace.__file__)"` (riptrace `CLAUDE.md`) |
| `registered build: <none -- every path below was GUESSED>` | build predates manifests | re-run `cmake -B build/cpu -S .` (configure only; no rebuild needed) |
| works on the login node, `ImportError` in a job | built against login-node libraries | build with `partition/C` loaded, or build inside a job — this is the whole reason `partition/C` exists **[LUMI docs]** |

### Rung 3: the riptrace MAST-U benchmark

The canonical self-contained case. **All its inputs are in git** (`MNEW8.equ`, `testov5.txt`,
`target_res12_m.dat` 8384 triangles, `sha12_m_360deg.vtk` 16 MB, `result_smardda.vtk`) —
verified with `git ls-files`. So this rung needs no `<<DATA>>`.

**Command** (~1.5–2 min serial; riptrace `README.md` quotes ~95 s for the C++ runner). Run it
in a `debug` job, which is 30 minutes and ample:
```bash
srun --account=project_$PROJID --partition=debug --time=00:20:00 \
     --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=32G \
     bash -lc 'cd '"$SRC"'/riptrace/benchmarks/case_MNEW8_sha12_res12
                ulimit -s unlimited
                source /project/project_'"$PROJID"'/irflow-venv/bin/activate
                OMP_NUM_THREADS=16 RIPTRACE_BACKEND=mpi python3 riptrace_mnew8_sha12_res12.py'
```
Serial reference: `RIPTRACE_BACKEND=cpu python3 riptrace_mnew8_sha12_res12.py`.
Source: riptrace `docs/how_to/run_benchmarks.md` §"MAST-U / MNEW8 (the canonical test)".

**Good:** the driver prints the two peak heat loads and they agree to a few percent. Reference
numbers from the repo's own `expected_values.txt` (backend=cpu, 2026-07-21):

| Quantity | riptrace | SMARDDA | ratio |
|---|---|---|---|
| cells | 8384 | 8384 | — |
| peak heat flux | 3.711 MW/m² | 3.865 MW/m² | 0.960 |
| area-weighted integral | 61 722.7 | 62 735.9 | 0.984 |
| wetted cells | 732 | 771 | Jaccard 0.91 |
| Pearson r (wetted) | — | — | 0.9998 |

The docs state the expectation as *"RipTrace and SMARDDA agree to ~5 % on max heat load"*.
Shadow-boundary scatter is expected (chaotic trajectories); `connection_length` is deliberately
**not** compared (different zero conventions).

**Most likely failures:**

| Symptom | Cause | Fix |
|---|---|---|
| `RuntimeError: trace: backend 'mpi' is not available. Built backends: cpu.` | built without the backend | rebuild; the message names the CMake flag |
| segfault in `build_kdtree_box` | 8 MB stack vs depth-48 recursive KD-tree | `ulimit -s unlimited` **inside** the rank |
| memory blows up over repeated traces | builds before commit `40d722e` (Nov 2026) leaked the KD-tree, world and target mesh (~2 GB per call on the WEST PFU case) | use a newer build (riptrace `CLAUDE.md`) |
| `OMP_NUM_THREADS` ignored | you used `backend="cpu"` (serial) | use `"mpi"` |

> ⚠ **`benchmarks/case_analytic_step` is *not* a good CPU smoke test**, despite being the
> smallest case. Verified: its `case.conf` is parsed only by
> `backends/alpaka3/src/main_alpaka3_mgpu.cpp`, and `check_case.py` requires a
> `*.lineinfo.bin` per-line sidecar "written by a `RIPTRACE_COUNTERS` build". It is an analytic
> *GPU/multi-GPU-path* check — doubly irrelevant on LUMI. Use MNEW8 for the CPU path.

### Rung 4: irflow end-to-end with no external solver and no case data

This is the rung that proves the whole workflow: FLT (precomputed VTK via the `gyrohit`
backend) → `simple1d` thermal → `raysect` IR image.

The documented ~1-minute check is `cases/cea_mousetrap/gyrohit_simple1d_raysect.py`, **but its
input mesh is not in git**: the script hard-codes `DATA_DIR = "/home/brankm/work/CEA_mousetrap/"`
and reads `target.vtk` from there. That path is on the author's workstation; it is **not**
present on the ITER SDCC machine either (checked), and it will certainly not be on LUMI. So
either copy `target.vtk` over and edit `DATA_DIR` + `root_dir`, **or** use the self-contained
case below, which needs nothing.

#### Rung 4a: self-contained case, copy and paste

Save as `/scratch/project_<<PROJECT_ID>>/$USER/irflow_smoke/smoke_case.py` (outside the repo —
do not add files to the repository). It builds its own target mesh, so it has **zero data
dependencies**.

```python
"""Self-contained irflow smoke test: synthetic heat flux -> simple1d -> raysect."""

import os
from pathlib import Path

import numpy as np
import pyvista as pv

from irflow import FieldLineTracing, IRFlow, OpticalModel, ThermalModel

# On LUMI: /scratch/project_<id>/<user>/irflow_smoke
ROOT_DIR = Path(os.environ["SCRATCH_DIR"]) / "irflow_smoke"
ROOT_DIR.mkdir(parents=True, exist_ok=True)

# --- a 0.2 x 0.2 m plate in the z = 0 plane, 40 x 40 quads -> 3200 triangles ---
n = 41
x = np.linspace(-0.1, 0.1, n)
grid_x, grid_y = np.meshgrid(x, x, indexing="ij")
nodes = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.zeros(grid_x.size)])

triangles = []
for i in range(n - 1):
    for j in range(n - 1):
        a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
        triangles += [(a, b, c), (a, c, d)]      # winding gives +z normals, towards the camera
triangles = np.array(triangles)

centres = nodes[triangles].mean(axis=1)
heat_flux = 2.0e6 * np.exp(-((centres[:, 0] / 0.02) ** 2))   # 2 MW/m2 Gaussian stripe

cells = np.hstack([np.full((len(triangles), 1), 3), triangles]).ravel()
mesh = pv.UnstructuredGrid(cells, np.full(len(triangles), pv.CellType.TRIANGLE), nodes)
mesh.cell_data["Heat-flux[W/m^2]"] = heat_flux       # the array name the gyrohit backend reads
target_vtk = ROOT_DIR / "target.vtk"
mesh.save(target_vtk, binary=False)
print(f"target: {len(triangles)} triangles, q_max = {heat_flux.max()/1e6:.3f} MW/m2")

flt = FieldLineTracing(
    backend_code="gyrohit",
    config={"target_mesh_path": str(target_vtk), "target_mesh_type": "vtk"},
)

tungsten = {
    "density": {"type": "constant", "value": 19250.0},
    "heat_capacity": {"type": "constant", "value": 132.0},
    "heat_conductivity": {"type": "constant", "value": 174.0},
}
tm = ThermalModel(
    backend_code="simple1d",
    config={
        "thickness": 0.01,                                    # 10 mm slab
        "material_properties": tungsten,
        "back_boundary": {"type": "temperature", "value": 383.15},   # 110 C coolant
        "initial_temperature": 383.15,
        "unused_node_temperature": 383.15,
        "time_stepping": {"type": "steady"},                  # -> exactly one image
    },
)

optical = OpticalModel(
    backend_code="raysect",
    config={
        "camera": {
            "type": "pinhole",
            "position": [0.0, 0.0, 0.3],
            "look_at": [0.0, 0.0, 0.0],
            "up": [0.0, 1.0, 0.0],
            "fov": 45.0,
            "pixels": [64, 64],
        },
        "materials": {"W": {"type": "grey", "emissivity": 0.15, "reflection": "specular"}},
        "surface_material": "W",
        "wavelength_range": [3000.0, 5000.0],   # [nm] mid-wave IR
        "assumed_emissivity": 1.0,              # -> brightness temperature
        "pixel_samples": 4,
        "max_reflections": 0,
        # NEVER leave this at the default on LUMI: the default is all CPUs of the node (128).
        "processes": int(os.environ.get("SLURM_CPUS_PER_TASK", "2")),
    },
)

flow = IRFlow(case_name="smoke", root_dir=str(ROOT_DIR), steps=[flt, tm, optical],
              overwrite=True)
flow.run()

images, temperature = optical.result, tm.result
print(f"node temperature     {temperature.temperature.min():.2f} - "
      f"{temperature.temperature.max():.2f} K")
finite = np.isfinite(images.apparent_temperature)
print(f"apparent temperature {np.nanmin(images.apparent_temperature):.2f} - "
      f"{np.nanmax(images.apparent_temperature):.2f} K "
      f"({finite.sum()} of {finite.size} pixels see the plate)")
```

**Command** (a `debug` job — it takes seconds, but it is still compute):
```bash
srun --account=project_$PROJID --partition=debug --time=00:10:00 \
     --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=8G \
     bash -lc 'export SCRATCH_DIR=/scratch/project_'"$PROJID"'/$USER
                export MPLCONFIGDIR=$SCRATCH_DIR/.mplconfig XDG_CACHE_HOME=$SCRATCH_DIR/.cache
                mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
                export PYTHONPATH='"$SRC"'/irflow/src:$PYTHONPATH
                cd $SCRATCH_DIR/irflow_smoke
                singularity exec -B /project/project_'"$PROJID"' -B /scratch/project_'"$PROJID"' \
                    /project/project_'"$PROJID"'/containers/irflow.sif python3 smoke_case.py'
```
(or, in the venv route, `source .../irflow-venv/bin/activate && python3 smoke_case.py`.)

**Good — this was actually run while writing this guide** (ITER SDCC login node, 2 cores;
expect LUMI-C to be in the same ballpark):

```
target: 3200 triangles, q_max = 1.986 MW/m2
Created .../irflow_smoke/smoke
Gyrohit: reading heat fluxes from target mesh.
Saved result of 'flt_case' to .../smoke/FieldLineTracing/heat_flux.vtp
Saved result of 'tm_case' to .../smoke/ThermalModel/temperature.pvd
Raysect: rendering image 1/1 (t = 0.0 s)
Saved result of 'optical_case' to .../smoke/OpticalModel/images.pvd
node temperature     383.15 - 496.51 K
apparent temperature 277.38 - 389.38 K (2703 of 4096 pixels see the plate)
```
`wall 1.71 s, peak RSS 172 656 kB`.

Checks you can make on those numbers:

- **Thermal:** steady `simple1d` is analytic, `T = T_back + q L / k` =
  `383.15 + 1.986e6 x 0.01 / 174` = **497.3 K** per triangle. The printed 496.51 K is the
  *node* maximum, which is an area-weighted average of the surrounding triangles and is
  therefore slightly lower — a known, documented smoothing effect (on WEST: 603 K per triangle
  vs 535 K per node).
- **Optical:** the numbers move by ~1 K and ~2 pixels between runs because `pixel_samples` is a
  Monte-Carlo count. Expect agreement, not reproduction, unless you raise it.
- `apparent_temperature` is NaN below 50 K, i.e. for pixels that see nothing — which is why
  2703 of 4096 are finite for a plate that does not fill the 45° field of view.

**Most likely failures:**

| Symptom | Cause | Fix |
|---|---|---|
| all pixels NaN | plate normals point away from the camera, or camera inside geometry | check the triangle winding; move the camera |
| `ValueError` listing missing/unknown config keys with "did you mean" | config typo — irflow validates at step construction, before anything runs | read the message, it lists every problem at once |
| the job uses 128 cores and gets throttled or billed oddly | `processes` left at the default (**all CPUs of the node**) | set `"processes"` to `$SLURM_CPUS_PER_TASK`, as the script above does |
| `is not a writable directory` (matplotlib) | `$HOME/.config` not writable, or not bound into the container | export `MPLCONFIGDIR` / `XDG_CACHE_HOME` to scratch |
| `FileNotFoundError` on `/scratch/project_...` inside the container | bind mount missing — LUMI's project paths are symlinks | `-B /scratch/project_$PROJID -B /project/project_$PROJID` |

#### Rung 4b: the real cases and their missing input data

```
cases/cea_mousetrap/   GYROHIT -> OpenFOAM/simple1d -> raysect (the documented 1-min chain)
cases/west/            WEST divertor + first wall: make_target.py, riptrace_simple1d_raysect.py
cases/iter_icrh/       ITER ICRH antenna: SMARDDA heat flux -> simple1d -> raysect
cases/mastu/           MAST-U: riptrace -> ElmerFEM
```

**Every one of them needs data that is not in git** (`.gitignore`: `cases/*/data/`), and
**every one of them hard-codes absolute paths from the author's machines**, which you must
edit:

| Case | Paths to change | Source of the data |
|---|---|---|
| `cea_mousetrap/gyrohit_simple1d_raysect.py` | `DATA_DIR = "/home/brankm/work/CEA_mousetrap/"`, `root_dir = "/home/brankm/data/irflow_studies/"` | the author's workstation; `target.vtk` must be copied — **it is absent on both machines checked** |
| `west/make_target.py` | `STUDY_DIR = /home/ITER/brankm/work/riptrace/studies/results`, `OUTPUT_DIR`, `FULLWALL_DIR` | riptrace studies + WEST first-wall CAD (15 meshes, git-ignored) |
| `west/riptrace_simple1d_raysect.py` | `ROOT_DIR = "/scratch/users/brankm/irflow_studies"` | → `/scratch/project_<<PROJECT_ID>>/$USER/irflow_studies` |
| `iter_icrh/make_target.py` | `SOURCE_DIR = /home/ITER/brankm/smiter/study/icrh_antenna/flt_results/results`, `OUTPUT_DIR` | SMARDDA/SMITER FLT results |
| `iter_icrh/smardda_simple1d_raysect.py` | `ROOT_DIR` | → `/scratch/project_<<PROJECT_ID>>/$USER/...` |

**Ask the user where each dataset lives on LUMI before porting a case.** Do not guess physics
inputs — `power_loss`, `lambda_main` and `point_omp` are not documented inside irflow for any
machine and must come from the user or from the reference study.

Traps already recorded for the WEST input data (irflow `CLAUDE.md` §"Known traps with this
data"), all of which still apply:

- the PFCFLUX `.dat` target files are in **millimetres** (R ≈ 2064) and use **decimal commas**
  in long-format `GRID*` cards, while irflow calls riptrace's `Target.load_dat` with its
  default `units="m"`;
- irflow takes **one** shadow mesh path and only `"vtk"` — current `riptrace_py` has no
  `Shadow.load_dat`, so `.dat` shadow meshes must be converted and merged into one VTK in
  metres first;
- the thermal mesh's plasma patch must lie on the FLT target **in the same frame and in
  metres**, or `check_overlap` stops the run. **Do not raise `mapping_tolerance` to silence
  it** — find the unit/frame mismatch.

**Transferring the data to LUMI.** Inputs are large (a WEST shadow mesh reached 8.76 M
triangles). Use `rsync` or `scp` into `/scratch/project_<<PROJECT_ID>>/data`, not `/users`
(20 GB **[LUMI docs]**). For repeated campaigns, LUMI-O object storage is the documented
archive tier, billed at 0.25× **[LUMI docs]**.

### Rung 5: OpenFOAM thermal case (only if you installed it)

**Command:**
```bash
cd "$SRC/irflow" && $PY -m pytest tests/test_openfoam_golden.py tests/test_openfoam.py -q
# then a real case, in a job, with an edited root_dir:
sbatch run_irflow.slm cases/cea_mousetrap/gyrohit_openfoam_raysect.py
```
**Good:** the mousetrap chain ran end to end in **16.5 min** on the author's workstation
(OpenFOAM ~15 min for 201 time steps, 201 images ~1.5 min). Expect similar or slower on a
single LUMI-C core — irflow runs OpenFOAM serially, and a single EPYC 7763 core at 2.45 GHz is
not faster than a workstation core.
**Most likely failures:** `ERROR: OpenFOAM environment not loaded.` (the sourced bashrc or
module wrapper did not set `WM_PROJECT_VERSION`); `FatalError` on heat conductivity (`table`
properties are unsupported — use `constant`); divergence with "negative initial temperature"
(the mousetrap case needs `Gauss linear limited corrected 0.33`, which irflow now writes);
golden-test mismatches if the LUMI OpenFOAM is 12/13 rather than `dev`
([section 12](#12-openfoam-on-lumi-optional-off-the-critical-path)).

---

## 15. Slurm job scripts for LUMI

Modelled on LUMI's own LUMI-C examples **[LUMI docs]** and on the real scripts in the repos
(`cases/west/run_chain.slm`, `cases/iter_icrh/run_chain.slm`).

Set the account once, as LUMI's documentation suggests **[LUMI docs]**:

```bash
# in ~/.bashrc
export SBATCH_ACCOUNT=project_465XXXXXX
export SALLOC_ACCOUNT=project_465XXXXXX
```

### 15.1 Container route (recommended) — `run_irflow.slm`

```bash
#!/bin/bash -l
# Run one irflow case script on one LUMI-C node, inside the cotainr container.
#
#   sbatch --chdir=/project/project_465XXXXXX/irflow-src/irflow \
#          run_irflow.slm cases/west/riptrace_simple1d_raysect.py
#
# All output goes to /scratch/project_<id>/<user>; nothing heavy runs on a login node.
#SBATCH --job-name=irflow
#SBATCH --account=project_465XXXXXX          # <<PROJECT_ID>>
#SBATCH --partition=small                    # LUMI-C, by-core, max 4 nodes / 3 days
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16                   # <= 128 on LUMI-C
#SBATCH --mem=32G                            # 2 GB/core -> no memory billing surcharge
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/project_465XXXXXX/%u/irflow/logs/%x-%j.out
#SBATCH --error=/scratch/project_465XXXXXX/%u/irflow/logs/%x-%j.err
# #SBATCH --hint=nomultithread               # LUMI-C has 2-way SMT; see the note below

set -euo pipefail

PROJID=465XXXXXX
SRC=/project/project_$PROJID/irflow-src
SCRATCH_DIR=/scratch/project_$PROJID/$USER
CONTAINER=/project/project_$PROJID/containers/irflow.sif
BINDS="-B /project/project_$PROJID -B /scratch/project_$PROJID"

# --- irflow source: route 5a, PYTHONPATH instead of an editable install -------------
export PYTHONPATH="$SRC/irflow/src:${PYTHONPATH:-}"

# --- threads: never let a library guess from the node's 128 cores -------------------
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_PLACES=cores                      # LUMI's recommended starting point
export OMP_PROC_BIND=spread

# --- writable caches: $HOME is 20 GB / 100k files and may not be bound --------------
export XDG_CACHE_HOME="$SCRATCH_DIR/.cache"
export MPLCONFIGDIR="$SCRATCH_DIR/.mplconfig"
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$SCRATCH_DIR/irflow/logs"

# --- irflow / riptrace specifics -----------------------------------------------------
ulimit -s unlimited                          # riptrace's depth-48 recursive KD-tree
export PYTHONNOUSERSITE=1                    # no stale ~/.local riptrace
# export RIPTRACE_REQUIRE=mpi                # raise at import, not after an hour of setup
export IRFLOW_CODE_PATHS=/project/project_$PROJID/irflow-config/code_paths.toml

echo "Host $(hostname), ${SLURM_CPUS_PER_TASK:-?} cores, started $(date)"
srun singularity exec $BINDS "$CONTAINER" python3 "$@"
echo "Finished $(date)"
# Afterwards: sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,MaxRSS,State
```

### 15.2 Venv route — the two lines that differ

Replace the container block with:

```bash
module load LUMI/25.03 partition/C            # NOT module --force purge
module load cray-python
source /project/project_$PROJID/irflow-venv/bin/activate
...
srun python3 "$@"
```
Keep everything else — the thread limits, the caches, the `ulimit`, the `PYTHONNOUSERSITE`.

### 15.3 Notes, each of which comes from a real mistake or from LUMI's docs

- **Match three numbers:** `--cpus-per-task`, `OMP_NUM_THREADS` (riptrace's `"mpi"` backend)
  and the optical step's `"processes"`. raysect's default `processes` is **all CPUs of the
  node**, which on LUMI-C is 128 — on `small` that oversubscribes your allocation by 8× and
  on `standard` it wastes nothing but still ignores your intent.
  `cases/iter_icrh/run_chain.slm` says so explicitly.
- **`--mem` and billing** **[LUMI docs]**: on `small`/`debug` you are billed per core unless
  memory exceeds **2 GB per core**. `--cpus-per-task=16 --mem=32G` is the free combination;
  go higher only when a run actually needs it. Recorded footprints: the WEST chain (460k
  triangles, simple1d + 80×80 image) used **16 MB** peak RSS; the WEST limiter case with a
  200×200 image used **2.7 GB**; rung 4a uses 173 MB. **irflow is not memory-hungry** —
  32 GB is generous.
- **`--hint=nomultithread`**: LUMI-C has 2-way SMT **[LUMI docs]**, so 128 cores present as 256
  threads. **Whether Slurm on LUMI exposes SMT by default is [UNVERIFIED]** — LUMI's own
  example scripts use `--cpus-per-task=128` without the hint, which suggests cores rather than
  threads, but confirm with `scontrol show partition small` (`CoreSpecCount` / `ThreadSpec`)
  or by printing `nproc` inside a job. For this workflow the distinction is minor: `simple1d`
  is NumPy-bound and raysect is process-parallel, neither of which benefits from SMT.
- **One node is enough.** The chain is a single Python process; irflow has no MPI path
  (riptrace is driven with `mode="inprocess"`). Do not ask for `--nodes>1` — you would pay for
  idle nodes. If you need more throughput, run independent cases as separate jobs or a job
  array (`small` allows 220 jobs **[LUMI docs]**).
- **Start small, then scale.** Begin with a cut-down target (a few thousand triangles) and a
  small image (64×64, `pixel_samples` 4, `max_reflections` 1); measure; then scale. raysect
  materials are Python (~60 µs per reflection per core).
- **Output size:** every saved time step rewrites the whole mesh in VTK. 201 time steps on a
  132k-triangle mesh = 241 MB. Always write to `/scratch`, where you have 50 TB and 2000k
  files **[LUMI docs]**, and use a coarser `time_step` for a first run. Note the file *count*
  too: a `.pvd` series is one `.vtp` per time step, so 201 times = 202 files per case.
- **Report after each run**: wall time, `MaxRSS` from `sacct`, heat-flux max/integral,
  temperature range, image range, and any warnings. That is the project's standing reporting
  rule. Also check `lumi-allocations` to see what the run cost.

---

## 16. Conflicts found between documentation and code

Each of these was verified by reading the local repositories. **Nothing was changed** —
riptrace is read-only from this environment and irflow was not to be modified. Items 1, 2, 5,
6 and 10 were re-verified for this revision.

| # | Documented | Actually | Impact |
|---|---|---|---|
| 1 | riptrace `README.md:466-468` / `docs/reference/build_options.md:121`: "`RIPTRACE_ALPAKA3_ACC` ... `hip` for AMD GPUs on LUMI — add `-DCMAKE_HIP_ARCHITECTURES=gfx90a`" | `CMakeLists.txt:4-5` enables the **CUDA language** whenever `BUILD_ALPAKA3_GPU=ON`, regardless of the accelerator; `CMAKE_HIP_ARCHITECTURES` appears in **no** CMake file (only in those two doc files); there is no `enable_language(HIP)` anywhere in riptrace's own CMake | **The documented AMD path cannot configure without `nvcc`, and LUMI has none.** Now a confirmed blocker, not a risk: [section 10](#10-riptrace-on-lumi-g-a-porting-task-not-a-build-step) |
| 2 | riptrace `env.sh`: `MOD_ROCM=ROCm/6.0.0`, comment "LUMI/AMD; version may need site override" | LUMI's supported ROCm modules are `6.2.2`, `6.2.4`, `6.3.4-extras`, `6.4.4`, `7.0.3` **[LUMI docs]** — `6.0.0` is not among them, and the comment confirms it was never run on an AMD machine | the pinned module name is wrong for LUMI; `module spider rocm` and pick per the stack version |
| 3 | riptrace `README.md` §Verify: expected symbols `['FLTNumericalParameters', 'Output', 'run', 'run_minimal', 'run_serial', 'trace']` | the current build also exports **`trace_lines`** | harmless; don't treat the extra symbol as a bad build |
| 4 | riptrace `build_options.md`: the pybind module "exports as `available_backends`"; `setup_eessi_py.sh` prints `riptrace.available_backends` in its final check | the installed module has **no** `available_backends` attribute (checked: `AttributeError`) | `setup_eessi_py.sh`'s verification line would fail on this build; use `riptrace_py.capabilities` instead |
| 5 | irflow `CLAUDE.md` §HPC instructions: "`opencv-python` is needed only for `opencv` cameras" | `raysect_cameras.py:25` imports `cv2` at module level and `raysect.py:34` imports that module unconditionally (re-verified) | **OpenCV is required for every raysect run**, including pinhole cameras. It must be in the container image / venv |
| 6 | irflow `CLAUDE.md`: "175 tests pass" | **`187 passed`** (measured again for this revision: `187 passed, 2 warnings in 4.70s`) | update the expected count when you report |
| 7 | riptrace `docs/how_to/run_benchmarks.md` lists `mast_u_{phi,r,z,Br,Bz,Bphi}_total.txt` among the MNEW8 runner's inputs | the Python driver reads `MNEW8.equ` + `testov5.txt` via `read_magtfm_data`; the `*_total.txt` grids are what the **standalone** `riptrace_runner` reads, and they are generated by `scripts/generate_bfield_data.py` | you do **not** need `generate_bfield_data.py` for the Python rung-3 check; you do for the C++ `riptrace_runner` |
| 8 | the brief for the first version of this guide assumed `benchmarks/case_analytic_step` is a small self-contained CPU rung | its `case.conf` is parsed only by `backends/alpaka3/src/main_alpaka3_mgpu.cpp`, and `check_case.py` needs a `*.lineinfo.bin` sidecar from a `RIPTRACE_COUNTERS` build | it is a GPU/multi-GPU analytic check, so irrelevant on LUMI; rung 3 uses MNEW8 |
| 9 | ElmerFEM upstream `compilation_instructions/Ubuntu.md`: `cmake ... ../..` from `elmerfem/build`, with `WITH_ELMERGUI=TRUE` | the source dir one level up is `..`; ElmerGUI pulls Qt5/Qwt, useless headless | use `..` and `-DWITH_ELMERGUI=FALSE` |
| 10 | raysect "prefer 0.9.1 unless the environment is pinned to numpy 1" (irflow `CLAUDE.md`) | PyPI metadata: **0.9.1 requires `numpy>=2`** | the two valid pairs are (raysect 0.9.1 + numpy 2) and (raysect 0.8.1 + numpy 1); there is no mixed option. On LUMI's venv route, `cray-python`'s numpy decides for you |
| 11 | riptrace README/docs: `pip install --user pybind11 scikit-build-core ...` | `env_eessi.sh` sets `PYTHONNOUSERSITE=1` *to stop* user site-packages shadowing the build; `riptrace/CLAUDE.md` documents the shadowing problem | inside a venv, install without `--user`. On LUMI, `~/.local` also eats a 100k-inode home quota |
| 12 | riptrace `compile_cpu.sh` / `compile_alpaka.sh` use `-j"$(nproc)"` | `nproc` reports the node's cores (128 on LUMI-C), not `--cpus-per-task` | compile inside a job; LUMI terminates login-node fair-use violations "without warning" **[LUMI docs]** |
| 13 | the previous revision of **this** document used `module --force purge` in every snippet | LUMI's module documentation: *"using `module --force purge` will have consequences and may cause other modules on the system to fail as essential modules for configuring the system will also be unloaded"* **[LUMI docs]** | all `--force purge` calls removed; `module load LUMI/<ver> partition/C` is the way to a known state. The one documented `--force` is `module --force unload LUMI` before changing `EBU_USER_PREFIX` |

---

## 17. Sources

### LUMI / CSC official sources fetched for this revision

| URL | Used for |
|---|---|
| <https://docs.lumi-supercomputer.eu/hardware/lumic/> | LUMI-C: EPYC 7763, 2×64 = 128 cores, 8 CCDs × 8 cores, 2-way SMT, 4 NUMA quadrants, 2048 nodes at 256/512/1024 GiB, AVX2, Slingshot-11, **no local disk** |
| <https://docs.lumi-supercomputer.eu/hardware/lumig/> | LUMI-G: 4 × MI250X = 8 GCDs, CDNA 2 / `gfx90a`, 128 GB per module, EPYC 7A53 64 cores, 512 GB, 2978 nodes |
| <https://docs.lumi-supercomputer.eu/hardware/> | partition overview LUMI-C/G/D/K/P/F/O; LUMI-D 4 TB + NVIDIA A40 |
| <https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/partitions/> | the partition table: `standard` 512 nodes/2 d, `small` 4 nodes/3 d by core, `debug` 4 nodes/30 min, `standard-g`, `small-g`, `dev-g` ≤ 3 h, `largemem`, `lumid`; whole-node vs by-core |
| <https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/batch-job/> | `--account=project_<id>` is mandatory; `SBATCH_ACCOUNT`/`SALLOC_ACCOUNT`; the `--mem`/`--mem-per-cpu`/`--cpus-per-task` definitions; **"Only 56 cores and 480 GB of memory available on LUMI-G"** |
| <https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/lumic-job/> | the four LUMI-C example batch scripts (verbatim in [section 15](#15-slurm-job-scripts-for-lumi)); `export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK`; "224 GB on standard nodes and 992 GB on the small partition" |
| <https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/slurm-quickstart/> | `--time` formats; `--mem=2G` example; no documented default memory per core |
| <https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/distribution-binding/> | `--cpu-bind`, `OMP_PLACES=cores`, `OMP_PROC_BIND=spread|close`; LUMI-C "each core has 2 logical threads" |
| <https://docs.lumi-supercomputer.eu/runjobs/lumi_env/billing/> | `small`/`debug` "billed per allocated core" unless memory > 2 GB/core; `standard` bills all 128 cores; LUMI-F 3×, LUMI-O 0.25×; `lumi-allocations` |
| <https://docs.lumi-supercomputer.eu/runjobs/> | the login-node fair-use policy, quoted in [section 1.2](#12-already-known-from-lumis-documentation): 336 h walltime, 24 CPU-core-hour cap, "terminated without warning" |
| <https://docs.lumi-supercomputer.eu/firststeps/loggingin/> | `lumi.csc.fi` → `lumi-uan01..04.csc.fi`; external IP block `193.167.209.128/26` covering login nodes and compute-node NAT |
| <https://docs.lumi-supercomputer.eu/storage/> | the full quota table (capacity **and** file counts), "There are **no** backups for any storage systems of LUMI", purge policy, recommended use per tier |
| <https://docs.lumi-supercomputer.eu/runjobs/lumi_env/dailymanagement/> | `lumi-workspaces`, `lumi-quota [-v] [--project ...]`, `lumi-allocations`, `lumi-check-quota`, `lumi-ldap-*`; the file-count-quota justification policy |
| <https://docs.lumi-supercomputer.eu/software/installing/python/> | **the whole basis of [section 5](#5-the-python-environment-on-lumi)**: the four "Don't install …" rules verbatim, the "tens to hundreds of thousands of relatively small files" rationale, the recommended order (containers → `cray-python` for < 5 packages → venv on a container → container wrapper → CSC stack), the Slingshot/MPI caveat for pre-built containers |
| <https://docs.lumi-supercomputer.eu/software/installing/container-wrapper/> | `pip-containerize new --prefix <dir> req.txt`, `conda-containerize new/update`, `--slim`, `--mamba`, `--post-install`, `wrap-container -w`; `export PATH="<install_dir>/bin:$PATH"`; **"The LUMI container wrapper is NOT generally recommended for managing Conda/pip installations"** |
| <https://docs.lumi-supercomputer.eu/software/containers/singularity/> | `cotainr` via `module load CrayEnv cotainr`; `--system=lumi-c|lumi-g|rocm-6.2|rocm-6.4`; `--conda-env`, `--base-image`, `--accept-licenses`; the Conda-yml format with a `pip:` section; "no pip requirements.txt directly"; `singularity build` needs root → **PRoot** for custom definition files; `/appl/local/containers/sif-images/lumi-rocm-rocm-6.0.3.sif` as a base image |
| <https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/container-jobs/> | `srun singularity exec` syntax; **"`/scratch/<project_name>` and `/project/<project_name>` are symlinks on LUMI, you must bind these full paths"**; `-B`; `singularity-bindings` for host MPI |
| <https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/python/> | the `cray-python` serial batch script; the container MPI script with `/appl/local/containers/sif-images/lumi-mpi4py-rocm-6.2.0-python-3.12-mpi4py-3.1.6.sif`; the array-job pattern; "the venv … is small in terms of number of files" |
| <https://docs.lumi-supercomputer.eu/software/installing/easybuild/> | `EBU_USER_PREFIX=/project/project_<id>/EasyBuild`, `module --force unload LUMI` before changing it, `module load LUMI/25.03`, `partition/C` vs `partition/G`, `module load EasyBuild-user`, `eb <recipe> -r`, `-D` dry run, recipe naming `Package-Version-Toolchain-Suffix.eb`, `partition/container` |
| <https://docs.lumi-supercomputer.eu/runjobs/lumi_env/softwarestacks/> | `CrayEnv` vs `LUMI/<ver>`; the partition module auto-detection; `PrgEnv-cray/gnu/aocc/amd` ↔ `cpeCray/cpeGNU/cpeAOCC/cpeAMD` |
| <https://docs.lumi-supercomputer.eu/runjobs/lumi_env/Lmod_modules/> | `partition/L|C|G|D` and `partition/common`; `module spider` vs `module avail`; **the `module --force purge` warning** |
| <https://lumi-supercomputer.github.io/LUMI-EasyBuild-docs/> | the LUMI Software Library package index: `VTK`, `h5py`, `SciPy-bundle`, `Cython`, `pybind11`, `mpi4py`, `PyTorch`, `TensorFlow`, `jax` exist; **no raysect, no pyvista, no OpenCV** |
| <https://lumi-supercomputer.github.io/LUMI-EasyBuild-docs/o/OpenFOAM/> | the OpenFOAM recipe inventory in [section 12.1](#121-use-lumis-easybuild-recipes--do-not-build-from-source): `.org` 10/12/13 and dated dev snapshots, `.com` v2312/v2506, toolchains `cpeGNU-23.09…26.03`; the "do not scale to thousands of MPI ranks" warning |
| <https://lumi-supercomputer.github.io/LUMI-EasyBuild-docs/r/rocm/> | the supported ROCm module list and which stack each goes with |
| <https://lumi-supercomputer.github.io/LUMI-EasyBuild-docs/b/buildtools/> | `buildtools/<ver>` contains CMake, Ninja, Flex, Bison, autotools, patchelf, Meson/SCons (now in `buildtools-python`); versions 23.09, 24.03, 25.03, 25.09, 26.03 with `bootstrap`/`CMake3` variants |
| <https://lumi-supercomputer.github.io/LUMI-EasyBuild-docs/l/lumi-container-wrapper/> | the wrapper builds on `cray-python` 3.8–3.11 |

### Non-LUMI URLs fetched

| URL | Used for |
|---|---|
| <https://openfoam.org/download/source/software-for-compilation/> | OpenFOAM prerequisites (gcc ≥ 5.5 / clang ≥ 16, flex, cmake, OpenMPI) |
| <https://openfoam.org/download/source/downloading-source-code/> | the two `git clone` URLs and the dev→14 substitution rule |
| <https://openfoam.org/download/source/setting-environment/> | the `source .../etc/bashrc` line, `echo $WM_PROJECT_DIR` |
| <https://openfoam.org/download/source/third-party/> | system packages by default, `prefs.sh` with `ParaView_TYPE=none` |
| <https://openfoam.org/download/source/compiling-openfoam/> | `./Allwmake -q -j <n>`, the ~4 min / ~2 h timings, `-update`, `wcleanPlatform` |
| <https://raw.githubusercontent.com/ElmerCSC/elmerfem/devel/compilation_instructions/Ubuntu.md> | the ElmerFEM prerequisites + cmake command |
| <https://pypi.org/pypi/raysect/json> | raysect versions, wheels, `numpy>=2` requirement for 0.9.1 |
| <https://www.eessi.io/docs/systems/> | LUMI is listed among systems with native EESSI — see the caveat below |
| <https://www.eessi.io/docs/getting_access/is_eessi_accessible/> | `ls /cvmfs/software.eessi.io`, expected contents, autofs behaviour |

### Local repositories (read in full or in the relevant part)

| File | Used for |
|---|---|
| `irflow/README.md`, `pyproject.toml`, `.gitmodules`, `.gitignore` | install, layout, dependencies, what is not in git |
| `irflow/CLAUDE.md` | known issues, the "Instructions for an AI agent on an HPC machine" section, work log, verified numbers |
| `irflow/templates/code_paths.toml`, `src/irflow/code_paths.py` | the code-paths mechanism and its lookup order |
| `irflow/src/irflow/backends/flt/riptrace.py` | `mode="inprocess"`, the `hpc` config, mesh/equilibrium types |
| `irflow/src/irflow/backends/flt/gyrohit.py` | the `Heat-flux[W/m^2]` array name, VTK-only |
| `irflow/src/irflow/backends/optical/raysect.py:34`, `raysect_cameras.py:25,233` | `processes`, the module-level `cv2` import, `undistortPointsIter` — **re-verified for this revision** |
| `irflow/src/irflow/backends/tm/openfoam/backend.py`, `templates.py` | which OpenFOAM executables are called, how the bashrc is sourced, the `WM_PROJECT_VERSION` check |
| `irflow/src/irflow/backends/tm/elmerfem.py` | `ElmerGrid`/`ElmerSolver` resolution via `bin_dir` |
| `irflow/src/irflow/steps/thermal_model.py`, `steps/optical_model.py` | required/optional config keys |
| `irflow/tests/`, `tests/conftest.py` | test count (**187 passed**, re-measured), `importorskip`, the synthetic target mesh pattern reused in rung 4a |
| `irflow/cases/west/run_chain.slm`, `cases/iter_icrh/run_chain.slm` | the Slurm template, `MPLCONFIGDIR`/`XDG_CACHE_HOME`, the `processes` warning |
| `irflow/cases/*/ *.py` | hard-coded data paths that must be edited |
| `riptrace/README.md` | **the full rebuild-from-scratch procedure**, CPU/alpaka/alpaka3 builds, `hpc_params`, expected results; lines 466-468 for the HIP claim |
| `riptrace/CLAUDE.md` | HPC build summary, which `riptrace` Python imports, `ulimit`, the memory-leak cut-off commit |
| `riptrace/compile_cpu.sh`, `compile_alpaka.sh`, `scripts/env.sh`, `env.sh` | the exact CMake invocations; the EESSI environment; `MOD_ROCM=ROCm/6.0.0` |
| `riptrace/build_eessi.sh`, `env_eessi.sh`, `setup_eessi_py.sh` | the Vega EESSI precedent: Lmod shadowing, `LD_LIBRARY_PATH` surgery, driver injection, `io_utils` offline install, `PYTHONNOUSERSITE=1` |
| `riptrace/CMakeLists.txt:1-8`, `backends/alpaka3/CMakeLists.txt:46-66`, `backends/alpaka/CMakeLists.txt:18` | the CUDA-language finding, the inert `CMAKE_HIP_ARCHITECTURES`, the pinned alpaka 3 commit `0aa3c74…`, alpaka 2.1.1, FetchContent — **all re-verified for this revision** |
| `riptrace/docs/installation.md`, `docs/reference/build_options.md:121`, `docs/how_to/run_benchmarks.md` | prerequisites, all build flags, the HIP claim, the MNEW8 procedure |
| `riptrace/benchmarks/case_MNEW8_sha12_res12/` (`riptrace_mnew8_sha12_res12.py`, `expected_values.txt`) | rung 3 command and reference numbers |
| `riptrace/benchmarks/case_analytic_step/{make_case,check_case}.py` | why it is not a CPU rung |
| `riptrace/scale_mastu.slm`, `slurm_scale_west_1gpu.slm` | real GPU job scripts (CUDA only — part of finding 3) |

### Fetches that failed, were blocked, or returned nothing usable

| URL | Result |
|---|---|
| <https://docs.lumi-supercomputer.eu/runjobs/lumi_env/> | **HTTP 403** — the software-stack landing page could not be read; the content was recovered from `.../lumi_env/softwarestacks/`, `.../lumi_env/Lmod_modules/` and `.../software/installing/easybuild/` instead |
| <https://docs.lumi-supercomputer.eu/computing/> | **HTTP 403** |
| <https://docs.lumi-supercomputer.eu/storage/parallel-filesystems/> | **HTTP 403** — so the Lustre striping guidance for `/scratch` is **not** covered in this document |
| <https://docs.lumi-supercomputer.eu/storage/parallel-filesystems/lumip-filesystem/> | **404** |
| <https://docs.lumi-supercomputer.eu/storage/quota/> | **404** — quota facts come from `/storage/` and `/runjobs/lumi_env/dailymanagement/` |
| <https://docs.lumi-supercomputer.eu/software/modules/> and `/software/modules/lmod/` | **404** — module facts come from `/runjobs/lumi_env/Lmod_modules/` and `/runjobs/lumi_env/softwarestacks/` |
| <https://docs.lumi-supercomputer.eu/software/installing/cotainr/> | **404** — there is no dedicated cotainr page; its documentation lives inside `/software/containers/singularity/` |
| <https://docs.lumi-supercomputer.eu/software/packages/openfoam/> | **404** — OpenFOAM facts come from the LUMI Software Library page instead |
| <https://docs.lumi-supercomputer.eu/firststeps/getstarted/> | redirect stub, no content |
| <https://docs.csc.fi/computing/containers/tykky/> | redirect stub, no content — so the Tykky details in [section 5.5](#55-routes-considered-and-rejected) rest only on LUMI's own container-wrapper page |
| LUMI + EESSI availability | **unresolved.** `eessi.io/docs/systems/` lists LUMI as natively available, but an EESSI blog post of 2026-03-09 describes the CSC integration as still in progress, and **no page on `docs.lumi-supercomputer.eu` mentions `/cvmfs/software.eessi.io` at all**. Marked **[UNVERIFIED]**; settle it with `ls /cvmfs/software.eessi.io` |
| `cray-python` version and its bundled numpy version | **not documented** on any page fetched. This matters — it decides raysect 0.8.1 vs 0.9.1 in the venv route. Marked **[UNVERIFIED]**; settle it with `module spider cray-python` and `python3 -c "import numpy; print(numpy.__version__)"` |
| Login-node CPU/memory hardware and any per-user memory cgroup | **not documented**; only the walltime/CPU-time policy is published. **[UNVERIFIED]** |
| `dev-g` exact node/time matrix | the partitions page gives "varies by time, up to 3 h" without the full table. **[UNVERIFIED]**; `scontrol show partition dev-g` |
| Whether Slurm on LUMI-C presents SMT threads or cores by default | not stated on the pages fetched. **[UNVERIFIED]** |
| Exact OpenFOAM easyconfig filenames | the Software Library gives versions + toolchains, not filenames. **[UNVERIFIED]**; `eb --search OpenFOAM` |
| An ElmerFEM EasyBuild recipe on LUMI | not seen in the package index that was read (which was read for Python packages). **[UNVERIFIED]**; `module spider Elmer` |
| <https://openfoam.org/download/source/> | page is only a 5-step index; no commands |
| <https://raw.githubusercontent.com/OpenFOAM/OpenFOAM-dev/master/doc/Build.md>, `doc/Requirements.md` | **404** (no such files in that repo) |
| <https://raw.githubusercontent.com/raysect/source/master/README.md> | fetched but contains no install instructions or dependency list; raysect version facts therefore come from PyPI metadata and from `irflow/external/README.md` |
| pybind11 / alpaka upstream docs | not fetched: riptrace vendors pybind11 as a submodule and fetches alpaka with CMake `FetchContent` at pinned versions. The only operational consequence — **`cmake` configure needs outbound network for the alpaka backends** — is moot on LUMI, where those backends do not build at all |

---

## 18. Troubleshooting, keyed to the actual message

#### `ValueError: numpy.dtype size changed, may indicate binary incompatibility. Expected 96 from C header, got 88`
raysect 0.8.1 wheels against numpy 2. → `pip install raysect==0.9.1` (or pin `numpy<2` and keep
0.8.1). On LUMI's venv route this usually means `cray-python` gave you numpy 1 while you
installed raysect 0.9.1, or the reverse.
[Section 8](#8-raysect-numpy-and-opencv-the-version-traps).

#### `AttributeError: module 'cv2' has no attribute 'undistortPointsIter'`
OpenCV 5 removed it; it is used at `raysect_cameras.py:233`. →
`pip install "opencv-python-headless<5"`, or pin `opencv-python-headless<5` in the container's
`pip:` section.

#### `ModuleNotFoundError: No module named 'cv2'`
The optical step needs OpenCV even for a pinhole camera. → install
`opencv-python-headless<5`. This is the most common consequence of trusting irflow's
`CLAUDE.md` over its code ([conflict 5](#16-conflicts-found-between-documentation-and-code)).

#### `ModuleNotFoundError: No module named 'irflow'` — but only inside the container
The container does not see `/project` or `/scratch` by default; LUMI's project paths are
symlinks **[LUMI docs]**. → add
`-B /project/project_$PROJID -B /scratch/project_$PROJID` to every `singularity exec`, and set
`PYTHONPATH=$SRC/irflow/src`.

#### `FileNotFoundError` / `No such file or directory` on `/scratch/project_...` inside a container
Same cause as above. Bind the **full** path, not a parent.

#### `ModuleNotFoundError: No module named 'io_utils'`
pip could not fetch riptrace's `git+https` dependency (typically: no network, or a proxy). This
is the documented cause of *every* failed Python-driven campaign job on Vega. →
`pip install --no-build-isolation --no-deps -e $SRC/riptrace/external/io_utils`.

#### `CMake Error ... No CMAKE_CUDA_COMPILER could be found`
You passed `-DBUILD_ALPAKA_GPU=ON` or `-DBUILD_ALPAKA3_GPU=ON`. **On LUMI this happens even
with `-DRIPTRACE_ALPAKA3_ACC=hip`** — the CUDA language is enabled at `project()` regardless of
the accelerator ([conflict 1](#16-conflicts-found-between-documentation-and-code)). → build the
CPU path. There is no flag that avoids this; it needs a code change
([section 10.3](#103-scope-of-the-port-if-the-user-ever-asks-for-it)).

#### `CMake 3.22.1 or higher is required` / "CMake too old"
riptrace needs ≥ 3.25. → `module load buildtools/<ver>` **[LUMI docs]** and check
`cmake --version`. riptrace's own fallback `pip install cmake` also works (drop `--user` in a
venv). If instead you hit CMake **4** policy errors, try the `buildtools/<ver>-CMake3` variant.

#### `Could NOT find MPI`
Only happens with `-DUSE_MPI=ON`, which is **not** the default and which irflow does not need.
→ leave it off. If you really want it, `cray-mpich` comes with `PrgEnv-*`; note that setting
`CMAKE_CXX_COMPILER` to a compiler different from the one MPI was built with can make
`find_package(MPI)` fail — on Cray, use the `CC`/`cc` wrappers rather than a bare `g++`.

#### `error: pybind11 ... not found` / `ModuleNotFoundError: No module named 'pybind11'`
`compile_cpu.sh` queries `python3 -c "import pybind11; print(pybind11.get_cmake_dir())"`. →
`pip install pybind11 scikit-build-core` into the **same** interpreter you build with. (LUMI
also has a `pybind11` EasyBuild recipe **[LUMI docs]**, but the pip one in your venv is what
the script will find.)

#### `RuntimeError: trace: backend 'alpaka3' is not available. Built backends: cpu, mpi.`
The installed `.so` lacks that backend. The message names what you have. On LUMI this is the
**expected** state. → use `"mpi"`. Pre-empt it in batch jobs with `RIPTRACE_REQUIRE=mpi`, which
raises at import instead of after an hour of setup.

#### Segfault in `build_kdtree_box`, or a silent crash during KD-tree construction
The recursive KD-tree (depth 48) overflows the default 8 MB stack. → `ulimit -s unlimited`, set
**inside each rank** (`srun` does not propagate it):
`srun bash -c 'ulimit -s unlimited; exec python3 my_case.py'`. The job template in
[section 15](#15-slurm-job-scripts-for-lumi) sets it in the script body, which covers the
single-task case.

#### `import riptrace` picks up the wrong build
The editable install's `.pth` hook in **user** site-packages beats `PYTHONPATH`. →
`export PYTHONNOUSERSITE=1`, and diagnose with
`python3 -s -c "import riptrace; print(riptrace.__file__)"` plus
`python3 -c "import riptrace_py; print(riptrace_py.capabilities)"`. If capabilities says
`registered build: <none -- every path below was GUESSED>` and lists several multi-GPU
binaries, pick one with `RIPTRACE_EXE` or `RIPTRACE_BUILD_DIR` — older trees can predate a
correctness fix and will silently produce plausible, wrong numbers.

#### riptrace imports fine on the login node but fails or misbehaves in a job
You built against `partition/L` (the login node's older processor and its libraries). LUMI's
documentation is explicit that LUMI-C compute nodes have a newer processor and their own
partition module **[LUMI docs]**. → `module load LUMI/<ver> partition/C` before building, or
build inside a job on the target partition.

#### <a id="lmod-shadowing-site-modules-win-over-a-cvmfs-stack"></a>Lmod shadowing: site modules win over a CVMFS stack
Relevant on LUMI only if you ever mix EESSI in. The best worked example in either repo is
`riptrace/env_eessi.sh`. Its problem statement, verbatim:
> "The site's login environment defines its own `module` command and pre-loads
> /cvmfs/sling.si modules, so `module load` after the EESSI init silently resolved to the site
> tree."

Its fix, the pattern to copy on any Lmod machine — **but note the first lines are exactly what
LUMI's documentation warns against, so do not run this on LUMI unless you are deliberately
leaving the LUMI stack**:

```bash
unset -f module ml 2>/dev/null                      # drop the site's shell function
unset MODULEPATH LOADEDMODULES _LMFILES_ MODULESHOME LMOD_CMD BASH_ENV ENV
unset LD_LIBRARY_PATH CPATH LIBRARY_PATH PYTHONPATH CMAKE_PREFIX_PATH PKG_CONFIG_PATH
for v in $(env | grep -oE '^EB(ROOT|VERSION|DEVEL)[A-Z0-9_]*'); do unset "$v"; done
export PATH=/usr/local/bin:/usr/bin:/bin
export LMOD_IGNORE_CACHE=1                          # a per-user cache from another version breaks Lmod
source /cvmfs/software.eessi.io/versions/<ver>/init/bash
_eessi_load() { eval "$("$LMOD_CMD" bash load "$@")"; }   # bypass the site wrapper entirely
_eessi_load foss/2023b CMake/3.27.6-GCCcore-13.2.0 ...
```
The symptom to watch for is subtle: `module load GCC/13.2.0` *succeeds* and you get the
**other** GCC. Always print what you got — `env.sh` ends with
`echo "[env.sh] backend=... cmake=$(command -v cmake) cxx=$CXX python=$(command -v python3)"`
for exactly this reason. Do the same in your LUMI job scripts.

Two more lessons from the same file, worth knowing before you debug for a day:

- binaries built outside EasyBuild carry no RPATH to a CVMFS stack's GCC runtime, so the loader
  falls back to an older `libstdc++`; `env_eessi.sh` prepends `$EBROOTGCCCORE/lib64` (and
  hwloc, pulled in by alpaka) to `LD_LIBRARY_PATH`;
- conversely, a *site* toolkit's own tools are linked against the host glibc and must **not**
  see the CVMFS `libstdc++`; `build_eessi.sh` strips that one entry while building. Expect this
  class of problem whenever you mix a CVMFS stack with site libraries — including LUMI's.

#### `ERROR: OpenFOAM environment not loaded.`
irflow's generated script sourced your bashrc (or module wrapper) and `WM_PROJECT_VERSION` was
still empty. → test it by hand:
`bash -c 'source <path>; echo $WM_PROJECT_VERSION; which foamMultiRun'`.
On LUMI the usual cause is a wrapper that does not load `partition/C` before the OpenFOAM
module, so the module is not visible.

#### `OpenFOAM bashrc is not set.` / `FileNotFoundError: OpenFOAM bashrc does not exist: ...`
No `[openfoam] bashrc` in the code-paths file, no `openfoam_bashrc` in the step config, or a
wrong path. → [Section 11](#11-the-code-paths-file).

#### `module load` succeeds but the module is not usable afterwards, or your EasyBuild install disappears
You re-loaded the `LUMI` module and it re-selected `partition/L`. The partition module must be
re-loaded every time **[LUMI docs]**. And if you changed `EBU_USER_PREFIX` without
`module --force unload LUMI` first, the old user module directories stay on the search path
**[LUMI docs]**.

#### Half the system's modules break after you "cleaned" the environment
You ran `module --force purge`. LUMI's documentation: it *"may cause other modules on the
system to fail as essential modules for configuring the system will also be unloaded"*
**[LUMI docs]**. → log out and back in, then
`module load LUMI/<ver> partition/C`.

#### `ValueError:` a list of missing / unknown config keys, with "did you mean ...?"
irflow validates configs **when the step object is created**, before anything runs
(`irflow/config.py`). It reports all problems at once. Read the list; do not work around it.

#### The overlap / mapping check stops the run
The thermal model's plasma surface must lie on the FLT surface. Default tolerance is 0.5 × the
longest edge of either mesh. Almost always a **mm vs m** or frame mismatch. → fix the units;
**do not** raise `mapping_tolerance`.

#### `... is not a writable directory` (matplotlib), or cache/config write errors in a job
`$HOME/.config` and `$HOME/.cache` are not reliably writable from the compute environment, are
not bound into a container, and on LUMI also consume a 100k-inode home quota. → export
`MPLCONFIGDIR` and `XDG_CACHE_HOME` to `/scratch/project_<id>/$USER/...` (both `run_chain.slm`
scripts do, and so does the template in [section 15](#15-slurm-job-scripts-for-lumi)).

#### `Disk quota exceeded` on `/users` or `/project`
You hit either the capacity or the **file-count** quota — 20 GB / 100k files on `/users`,
50 GB / 100k files on `/project` **[LUMI docs]**. → `lumi-quota -v` to see which; move the
offender to `/scratch` (50 TB / 2000k files). The usual culprits are a pip venv (~13 000 files
measured), a `~/.local` install, a pip cache, or a Ninja build tree. File-count increases must
be *"fully justified"* to the User Support Team **[LUMI docs]**, so prefer a container
([section 5](#5-the-python-environment-on-lumi)).

#### `Unable to allocate resources: Job violates accounting/QOS policy`
No `--account` **[LUMI docs]**, a wrong project, an exhausted allocation, or a partition your
project does not have (a CPU-only allocation cannot use `small-g`). → `--account=project_<id>`,
or `export SBATCH_ACCOUNT=project_<id>`; then `lumi-allocations`.

#### The job sits in the queue, or dies on the 128-core assumption
`standard` bills the whole node and queues behind big jobs; `small` allocates by core and
starts sooner **[LUMI docs]**. And on LUMI-**G** only 56 of the 64 cores are usable — "jobs
requesting 64 cores will not run" **[LUMI docs]**.

#### The job uses every core on the node / is throttled / costs more than expected
raysect's default `processes` is **all CPUs of the node** (128 on LUMI-C), and `nproc`-derived
`-j` in build scripts ignores your allocation. → set `"processes"` to `$SLURM_CPUS_PER_TASK`,
bound `-j`, and keep `--mem` at or below 2 GB per core to avoid the memory billing surcharge
**[LUMI docs]**.

#### Your login-node process is killed without warning
LUMI caps login-node processes at 336 h walltime and **24 CPU-core-hours**, and states that
fair-use violations are *"terminated without warning"* **[LUMI docs]**. → move the work into
`debug` (30 min) or `small`.

#### `fatal: unable to access` / CMake `FetchContent` hangs or fails
No outbound network, or a proxy. riptrace's alpaka backends fetch alpaka at **configure** time
— irrelevant on LUMI, where you build the CPU path only. For `pip` and `git clone`, work on a
login node. [Section 2, item 7](#2-before-you-start-confirm-these-on-lumi).

#### MPI start-up hangs in `MPI_Init`
Recorded on Vega with EESSI's libfabric and Mellanox IB; the fix in `env_eessi.sh` was
`export FI_PROVIDER="^psm3,psm2,opx"` ("3 of 5 single-rank starts completed without this,
10 of 10 with it"). **LUMI has a different fabric** (Slingshot-11, `cray-mpich`,
libfabric/CXI), so treat this as *a class of problem*, not a recipe. irflow needs no MPI at
all; if you meet this, you are doing something the workflow does not require — ask LUMI support.

#### A run dies with out-of-memory, or you want the real footprint
`sacct -j <jobid> --format=JobID,Elapsed,MaxRSS,State`. Recorded footprints for calibration:
the WEST chain (460k triangles, simple1d + 80×80 image) used **16 MB** peak RSS and 31 s; the
WEST limiter case with a 200×200 image used **2.7 GB** and 61 s; rung 4a uses 173 MB. If you
genuinely need more than ~250 GB, `small` includes the 512 GB and 1 TB LUMI-C nodes, and
`largemem` on LUMI-D has 4 TB **[LUMI docs]** — but nothing in this workflow should get there.

---

## 19. Open questions for the user

1. **Project and allocation.** The LUMI project ID (`project_465XXXXXX`), which partitions it
   covers, and how many core-hours are available. `lumi-workspaces` and `lumi-allocations`
   answer all three in one login.
2. **Python route.** Container (`cotainr`, [section 5.3](#53-route-a-recommended-a-cotainr-container))
   or venv ([section 5.4](#54-route-b-fallback-cray-python--a-venv))? The container is LUMI's
   documented recommendation and keeps one `.sif` instead of ~13 000 files on Lustre, but
   riptrace cannot be compiled inside it — which means either splitting the chain at the FLT
   step or accepting the venv. **This decision shapes everything else and should be made
   first.**
3. **Repository access.** The riptrace clone URL (Bitbucket `lecad-peg/riptrace`) and
   credentials; whether `external/io_utils` (private `mbrank/io_utils`) is reachable; which
   irflow branch (`main` or `iter-icrh-case`).
4. **GPU intent — now a definite answer is possible.** LUMI-G is AMD, and riptrace's documented
   HIP path **cannot configure** ([section 10](#10-riptrace-on-lumi-g-a-porting-task-not-a-build-step)).
   Porting it is a development project on a read-only repository. **Nothing in the irflow
   workflow needs a GPU.** Confirm that the GPU path is dropped, or commission the port
   explicitly as its own task.
5. **Which thermal backend.** `simple1d` is enough for a first campaign and scales to 10⁶
   triangles. OpenFOAM at WEST/ITER mesh sizes needs the Phase 4 item 2 rework (Python-side
   interpolation + stock BC, parallel runs) — a **physics-setup change** that needs explicit
   approval. On LUMI there is an extra wrinkle: the available `.org` recipes are OpenFOAM 12
   and 13, not `dev`, and irflow's golden-file tests were written against `dev`
   ([section 12](#12-openfoam-on-lumi-optional-off-the-critical-path)).
6. **Input data.** Where on LUMI are: the CEA mousetrap `target.vtk` (**absent on both machines
   checked so far**); the WEST riptrace studies, first-wall CAD and equilibria; the ITER ICRH
   SMARDDA results? And the physics parameters `power_loss`, `lambda_main`, `point_omp` for any
   new case? Also: who transfers them, and to `/scratch` or `/project`?
7. **Long-term output storage.** LUMI has **no backups**, scratch can be auto-cleaned, and
   project data is purged when the project ends (90 days of read access after expiry)
   **[LUMI docs]**. LUMI-O is the documented archive tier at 0.25× billing. Where should
   finished campaigns live? This is already an open question in the project's own notes.
8. **Documentation debt.** irflow's `CLAUDE.md` still says "175 tests" (it is 187) and
   "`opencv-python` is needed only for `opencv` cameras" (it is needed always). Both are
   [conflicts 5 and 6](#16-conflicts-found-between-documentation-and-code). Should they be
   fixed in the repo? This guide deliberately changed nothing outside `docs/`.
