# WEST case — synthetic IR image of the divertor and antennas

Full documentation of the WEST case: what it computes, how to run it, every parameter, the
results, and the traps found on the way. Written so that someone who has not seen this work
can reproduce it.

Run on the ITER SDCC cluster, 20–21 November 2026.

**Companion documents**

| File | Contents |
|---|---|
| `WEST_IR_REFERENCE.md` | the WEST optical reference data — camera band per view, emissivity per material with sources, angular dependence, reflection lobes, the emissivity = 1 convention, and what transfers to ITER |
| `../../CLAUDE.md` | project-wide status and work log |

---

## 1. What the case does

Chains the three irflow steps into a synthetic IR camera image of the inside of WEST:

```
riptrace field line tracing  ->  simple1d thermal model  ->  raysect ray tracing
   heat flux per triangle         surface temperature          camera image
```

Field line tracing is **not** run from inside irflow. It is a separate riptrace study whose
output VTK files are read as the starting point, so the irflow chain begins at the thermal
model with `input_data=`.

The end product is a 200 × 200 pixel brightness-temperature image at 21 time steps, comparable
to the published experimental IR image of WEST pulse 55210.

---

## 2. Files

### In git (this directory)

| File | Role |
|---|---|
| `riptrace_simple1d_raysect.py` | the chain: thermal model + optical model. `--equilibrium`, `--ploss` |
| `make_target.py` | merges the per-component riptrace maps into one heat flux surface. `--equilibrium`, `--ploss` |
| `run_riptrace_fullwall.py` | re-runs riptrace with full-wall shadowing. `--target`, `--equilibrium`, `--retract`, `--stride` |
| `run_chain.slm` | Slurm wrapper: runs any of the above on one node |
| `WEST_IR_REFERENCE.md` | optical reference data |
| `WEST_CASE.md` | this file |

### Not in git

- **`data/`** — the WEST first wall CAD, 15 legacy ASCII VTK meshes, 1.3 GB, plus
  `data_west.zip` (424 MB). Covered by `cases/*/data/` in `.gitignore`. Supplied by the user;
  not redistributable from here. File names are listed in §4.2.
- **All run outputs** — everything is written under `/scratch/users/brankm/`, never into the
  repository or the home filesystem (home was at 94 % of its 800 GB quota).

---

## 3. Environment

Python venv `/home/ITER/brankm/work/workpython` (Python 3.11.5):

| Package | Version | Note |
|---|---|---|
| numpy | 2.2.5 | |
| scipy | 1.13.0 | |
| pyvista | 0.49.2 | with vtk 9.7.2 |
| **raysect** | **0.9.1** | **not 0.8.1** — that wheel is built against numpy 1.x and fails to import with "numpy.dtype size changed … Expected 96, got 88". 0.9.1 keeps the barycentric `MeshIntersection` API irflow needs |
| **opencv-python-headless** | **< 5** | OpenCV 5 removed `cv2.undistortPointsIter`, which `raysect_cameras.py` calls. Only `opencv`/`vectors` cameras need it, but the module imports `cv2` unconditionally |
| riptrace, io_utils | editable | `/home/ITER/brankm/work/riptrace` |
| irflow | editable | this repository |

The venv is **read-only from the Claude Code sandbox**, including for `!`-prefixed commands, so
it has to be pip-installed from a plain terminal.

For the report only: `python-docx` is not in the venv; it is installed to
`/scratch/users/brankm/pylibs` and reached with `PYTHONPATH`.

ParaView, for rendering figures: use **`ParaView/6.0.1-foss-2025b`**. Version 5.12.0 segfaults
in `SaveScreenshot` under software rendering. See §8.3 for the launch traps.

---

## 4. Inputs

### 4.1 Field line tracing results

`/home/ITER/brankm/work/riptrace/studies/` — see its `README.md`. Heat flux is in the cell
array **`Q_cells`** [W/m²]. Each study writes two maps per component:

- `<prefix><component>.vtk` — plain exponential profile `exp(-|dr_sep|/lambda)`
- `<prefix><component>_eich.vtk` — Eich profile on the signed `dr_sep`

Use the **Eich** map for a diverted case and the **exponential** map for a limiter case (the
Eich S parameter is X-point divertor broadening and is the wrong model for a limiter).

Prefixes: `riptrace_west_` for the SN5358 equilibrium, `riptrace_west_limiter_` for the
WEST_limiter one.

### 4.2 WEST first wall CAD (`data/`)

Legacy ASCII VTK, metres, 12.5 M points and 23.9 M triangles in total. Used as shadowing
geometry, for the LCFS search, and as raysect scene components.

| File | Component | R [m] | Z [m] | φ [deg] | Cells |
|---|---|---|---|---|---|
| `dvt_3103_01_lower_div_sector_C.vtk` | lower divertor, full CAD body | 1.890–2.372 | −0.776…−0.563 | 360 | 6 976 008 |
| `dvt_3103_02_upper_div_sector_C_complet.vtk` | upper divertor, full CAD body | 1.890–2.557 | 0.563…0.919 | 360 | 8 287 992 |
| `dvt_3104_baffle_targets_complet.vtk` | baffle, full CAD body | 2.374–2.854 | −0.714…−0.672 | 360 | 339 671 |
| `hcs_9000_01_01_icrf_a1w_simp.vtk` | ICRF antenna A1W | 2.854–3.202 | ±0.537 | 31…49 | 719 856 |
| `hcs_9000_01_02_icrf_a2w_simp.vtk` | ICRF antenna A2W | 2.854–3.202 | ±0.537 | 91…109 | 733 598 |
| `hcs_9000_01_03_icrf_a3w_simp.vtk` | ICRF antenna A3W | 2.854–3.202 | ±0.537 | −169…−151 | 729 536 |
| `hcs_9500_01_01_c3_antenna_simp.vtk` | C3 antenna | 2.785–3.115 | ±0.540 | −50…−31 | 693 892 |
| `hcs_9500_01_02_c4_antenna_simp.vtk` | C4 antenna | 2.779–3.109 | ±0.540 | −30…−10 | 751 089 |
| `hfs_protection_simp_complet.vtk` | high field side protection | 1.690–1.881 | ±0.649 | 360 | 317 547 |
| `inner_bumpers_simp.vtk` | inner bumper limiter | 1.786–1.896 | ±0.595 | 360 | 1 531 200 |
| `ivp_3204_protect_ripple_jonction_complet.vtk` | ripple junction protection | 2.450–2.734 | 0.806…0.840 | 360 | 5 605 |
| `ivp_3206_outer_bumpers1.vtk` | outer bumpers, one sector | 2.947–3.331 | ±0.547 | 133…140 | 140 539 |
| `ivp_3207_lower_protection_panel.vtk` | lower protection panel | 2.501–2.591 | −0.909…−0.734 | 360 | 414 861 |
| `lfs_protection_simp_complet.vtk` | low field side protection | 2.461–3.658 | −0.864…0.917 | 360 | 2 204 525 |
| `vvc_vacuum_vessel_simp.vtk` | vacuum vessel | 1.480–3.413 | ±0.941 | 360 | 60 480 |

### 4.3 Equilibria

| Key | What | Where |
|---|---|---|
| `sn5358` | WEST shot **53585 at t = 8 s**, diverted (lower single null), PFCFlux 3D field | riptrace `benchmarks/case_WEST_SN5358_t8/` |
| `west_limiter` | WEST limiter equilibrium, `west_eq_v14.eqdsk` | `/home/ITER/brankm/work/WEST_limiter/` |

`west_eq_v14.eqdsk` is **byte-identical** to SMITER's `west_mag_eq.eqdsk` in
`~/smiter-compute/west_benchmark_id_43683_1/eqdsk/` (md5 `cfc24801`), so the riptrace and
SMITER limiter studies use the same field.

---

## 5. How to run

All steps go through `run_chain.slm`. Output goes to `/scratch/users/brankm/`.

### Step 1 — field line tracing with full-wall shadowing

One job per target (5–25 min each on 36 cores). The reference case is the diverted equilibrium
with the antennas retracted:

```bash
for t in dvt_low_sect dvt_up_sect dvt_baffle c3_antenna c4_antenna; do
  sbatch --chdir=/home/ITER/brankm/work/irflow \
         --output=/scratch/users/brankm/irflow_west/logs/%x-%j.out \
         --job-name=sn_$t --partition=sirius --cpus-per-task=36 --mem=250G \
         --time=02:30:00 \
         cases/west/run_chain.slm cases/west/run_riptrace_fullwall.py \
         --target $t --equilibrium sn5358 --retract 60
done
```

Submit each `sbatch` on its own line — on this cluster a Slurm command that is piped or
preceded by another command runs in a sandbox that cannot resolve the Slurm controller.

Smoke test first with `--stride 400` (traces every 400th target triangle, ~90 s): it exercises
the whole setup including the 8.7 M-triangle shadow build.

Output: `/scratch/users/brankm/irflow_west/sn5358_retract60mm/<target>/`.

### Step 2 — merge the per-component maps

```bash
srun --partition=all_debug --time=00:40:00 --cpus-per-task=2 --mem=64G \
     /home/ITER/brankm/work/workpython/bin/python \
     cases/west/make_target.py --equilibrium sn5358_retracted
```

Writes `/scratch/users/brankm/irflow_west/sn5358_retracted_heat_flux.vtp` with the cell array
`heat_flux`, and prints peak and integrated power per component for checking.

`--ploss <MW>` rescales the map (riptrace's deposition is linear in `Ploss`, so another SOL
power is an exact rescaling — no re-tracing needed) and writes a separate file.

### Step 3 — thermal plus optical chain

```bash
sbatch --chdir=/home/ITER/brankm/work/irflow \
       --output=/scratch/users/brankm/irflow_west/logs/%x-%j.out \
       --job-name=west_chain --partition=sirius --cpus-per-task=16 --mem=250G \
       --time=04:00:00 \
       cases/west/run_chain.slm cases/west/riptrace_simple1d_raysect.py \
       --equilibrium sn5358_retracted
```

About 11 min. Output: `/scratch/users/brankm/irflow_studies/WEST_sn5358_retracted_ir_images/`
with `ThermalModel/temperature.pvd` (21 times) and `OpticalModel/images.pvd` (21 images).

Keep `PROCESSES` in `riptrace_simple1d_raysect.py` equal to `--cpus-per-task`.

### Available `--equilibrium` values

| Key | Components | Profile | Notes |
|---|---|---|---|
| `sn5358` | 3 divertor | Eich | the original riptrace study, 4-component shadow |
| `west_limiter` | 3 divertor + Q6A | exponential | the original limiter study |
| `west_limiter_fullwall` | 3 divertor + Q6A | exponential | full-wall shadow, LCFS from the CAD |
| `west_limiter_fov` | 3 divertor + C3 + C4 | exponential | full wall, LCFS from plasma-facing surfaces |
| **`sn5358_retracted`** | 3 divertor + C3 + C4 | Eich | **the reference case**: full wall, antennas retracted 60 mm |

---

## 6. Configuration of the reference case (`sn5358_retracted`)

### 6.1 Field line tracing

| Parameter | Value |
|---|---|
| Equilibrium | WEST 53585 @ t = 8 s, diverted |
| Power into the SOL | 1 MW |
| Profile | Eich, `lambda_q` = 4 mm, `S` = 1.5 mm, `F` = 1/2 |
| Shadow geometry | 3 front surfaces + 12 CAD components = **8 762 626 triangles** |
| LCFS | from plasma-facing surfaces only |
| Antenna retraction | +60 mm radially |
| Numerics | max length 200 m, max 5000 points, offset 3e-5 m, RKF45 tol 1e-6, termination at the outboard midplane plane |

Two setup decisions that are not obvious and matter a lot:

**Full-wall shadowing.** The original study shadowed every target against only four
components, so the other antennas and the wall protections intercepted nothing. Here every
target is shadowed against the whole wall. The **full CAD bodies of surfaces that are already
targets** (`HIDDEN_BODIES` in `run_riptrace_fullwall.py`: `cad_dvt_low`, `cad_dvt_up`,
`cad_baffle`) are excluded from the shadow set — they sit within the 3e-5 m launch offset of
the target triangles and would shadow every trace at its first step.

**LCFS from plasma-facing surfaces only.** In a limiter configuration psi_LCFS is found
geometrically, as the largest psi any surface reaches. The same `HIDDEN_BODIES` are excluded
from that search: their psi maximum lies about 11 mm *behind* the front surface, on a tile side
or back face the plasma cannot see. Including them moves the LCFS inward by 4.22 mm and
suppresses every heat flux in the machine by `exp(-4.22/4)` = 0.35.

**Antenna retraction.** The antenna CAD sits at the deployed position, about 50 mm *inside*
the separatrix of shot 53585 — geometrically impossible, since a surface inside the separatrix
would itself limit the plasma. In that shot the real antennas were retracted. `--retract 60`
moves them radially outwards by 60 mm before tracing. This is a geometric correction, not a
measurement.

### 6.2 Thermal model (`simple1d`)

| Parameter | Value |
|---|---|
| Material | tungsten: ρ 19 250 kg/m³, c 132 J/(kg K), k 174 W/(m K) |
| Thickness | 10 mm |
| Back boundary | fixed 383.15 K (110 °C coolant) |
| Initial / unused-node temperature | 383.15 K |
| Time stepping | transient 0 → 5 s, step 0.25 s (21 outputs) |
| Grid | 51 points, graded towards the heated face |

Triangles with no heat flux stay at 110 °C by themselves. Slab diffusion time L²ρc/k ≈ 1.4 s,
so the surface is near steady state by 5 s. Lateral conduction is neglected.

### 6.3 Optical model (`raysect`)

| Parameter | Value |
|---|---|
| Camera | pinhole, R = 3.003 m, Z = 0.192 m, φ = 31.2°, fov 60°, 200 × 200 px |
| Band | 4300–4400 nm, flat, 10 spectral bins |
| W-coated surfaces | grey, ε = 0.15, `rough_specular`, `lobe_fwhm` 8° |
| Steel surfaces | grey, ε = 0.3, `rough_specular`, `lobe_fwhm` 8° |
| Reflections | 5 |
| Rays per pixel | 20 |
| `assumed_emissivity` | **1.0** |
| `temperature_source` | **`"cell"`** |

Ten machine components are raysect `scene` geometry at 383.15 K: A1W, A2W, A3W, LFS and HFS
protection, inner and outer bumpers, lower panel, ripple junction, vacuum vessel. They occlude,
emit and reflect but are not traced, because they sit 86–173 mm outside the LCFS where
`exp(-dr/lambda_q)` < 1e-9. Components outside the field of view are included because with
specular reflections they close the enclosure, so reflected rays land on real geometry instead
of escaping into a cold void.

---

## 7. Results

### 7.1 Heat flux

| Component | Triangles | Peak q [MW/m²] | Power [kW] | Wetted [%] |
|---|---|---|---|---|
| Lower divertor | 162 564 | **3.8280** | **927.52** | 7.93 |
| C4 antenna | 751 089 | 0.5955 | 0.031 | 0.40 |
| Baffle | 101 684 | 0.1396 | 0.484 | 7.79 |
| C3 antenna | 693 892 | 0.0090 | 0.0002 | 0.46 |
| Upper divertor | 195 650 | 0.0002 | 0.005 | 0.78 |
| **Merged** | **1 904 879** (1 066 823 nodes) | | **928.04** | |

**Power balance 93 %** (928 kW of 1 MW). For contrast the limiter configuration accounts for
0.67 %, because there the only near-separatrix area is a few antenna leading edges and the
profile model assigns flux from `dr_sep` without renormalising to the wetted area.

The baffle reproduces the validated riptrace study value (0.1396 vs 0.140 MW/m², 484 vs 501 W),
a useful check that the full-wall setup did not break anything. The retracted C4 antenna's
0.60 MW/m² is close to the 0.72 MW/m² of an independent SMITER calculation of the same
antenna — a cross-check between two codes.

### 7.2 Surface temperature at t = 5 s

- Per triangle: **110.0 to 329.8 °C**
- Hot spot on the lower divertor at **R = 2.243 m, Z = −0.711 m**; the strike line is
  toroidally continuous, so the maximum has no unique toroidal angle
- Node-averaged maximum is only **261.4 °C** — see §8.1

### 7.3 Camera image at t = 5 s

| Quantity | Value |
|---|---|
| Pixels with signal | 39 628 of 40 000 |
| Brightness temperature | −15.4 to 170.9 °C |
| Median | 98.9 °C |
| 5th–95th percentile | 92.5 to 103.0 °C |
| Inside the experimental 84–116 °C band | **98.5 %** |

The 372 pixels without signal, and the very low minimum, are pixels looking through genuine
gaps in the component set — geometry with no mesh, not physics.

**What the 98.5 % means.** The optical model produces physically sensible brightness
temperatures in the right range, by construction rather than by tuning. It is **not** a
validation: the plasma scenario is a different shot from pulse 55210, nothing was fitted to the
experiment, and the agreement is dominated by the large near-isothermal background rather than
by the hot features.

### 7.4 SOL power scan

`--ploss` rescales the merged map exactly. Node-averaged peak surface temperature:

| Ploss | peak q | surface T | pixels > 116 °C |
|---|---|---|---|
| 0.25 MW | 0.96 MW/m² | 148 °C | 18 005 |
| 0.50 MW | 1.91 MW/m² | 186 °C | 18 184 |
| 1.00 MW | 3.83 MW/m² | 261 °C | 18 344 |
| 2.00 MW | 7.66 MW/m² | 413 °C | 18 395 |

An 8× change in SOL power moves the pixel statistics by under 2 %, because the image is
dominated by unheated structure. (That scan was run with the earlier Fresnel-tungsten optical
setup, so its absolute pixel counts are not comparable with §7.3.)

---

## 8. Traps and findings

### 8.1 Per-triangle versus per-node temperature

`simple1d` solves per triangle. Averaging onto mesh nodes (area-weighted over the triangles
sharing each node) smooths a narrow peak: the node maximum is **261.4 °C** against **329.8 °C**
per triangle, a 68 °C difference. Set `temperature_source: "cell"` in the optical config so
raysect uses the unsmoothed values. (`TemperatureField.cell_temperature` is populated only by
backends that solve per triangle; OpenFOAM and ElmerFEM leave it `None`.)

### 8.2 The brightness-temperature convention

**WEST converts radiance to temperature assuming emissivity = 1, with no reflection
correction.** Documented in the camera papers, Mitteau 2021, and a 2020 thesis. Therefore
`assumed_emissivity = 1.0` here, and the image values are **brightness temperatures, not
surface temperatures**.

This also reinterprets published scales. In the Wien limit
`1/T_true = 1/T_measured − ln(1/ε)/C` with `C = hc/(λk)`; at 4.3 µm, **C = 3346 K**. With
ε = 0.15, an experimental 84 °C corresponds to ≈ **175 °C** true and 116 °C to ≈ **226 °C**.

An earlier conclusion that the model was "200× too hot" came from comparing our true
temperatures against their brightness temperatures, and was wrong.

### 8.3 ParaView on this cluster

- Use **`ParaView/6.0.1-foss-2025b`**; 5.12.0 segfaults in `SaveScreenshot` under software
  rendering.
- `pvpython` and `pvbatch` are MPI-linked and abort in `MPI_Init` when launched through `srun`.
  Call `pvpython` directly inside the batch script instead.
- The NoMachine session exports `LD_PRELOAD=libvglfaker.so` and a `DISPLAY`, which a batch job
  inherits and which fail with "Invalid EGL device" on a compute node. Unset them and set
  `LIBGL_ALWAYS_SOFTWARE=1`.
- ParaView's `Clip` keeps the side where the implicit function is **negative**, i.e. the
  normal points at the part that is kept. Getting this backwards renders the unheated upper
  divertor instead of the lower one.

### 8.4 Findings that are results, not method

1. **Shadowing changed area, the LCFS changed magnitude.** Re-tracing against the full wall cut
   the antenna peak from 18.77 to 6.51 MW/m², but every component's peak scaled by the *same*
   factor 0.347 = exp(−4.22/4) — that is the LCFS shift, not shadowing. Shadowing changed the
   wetted area (antenna 0.191 → 0.097 m²), not the peak.
2. **The inner bumpers do not limit this plasma.** Tested and disproved: they reach psi
   corresponding to R_omp = 3.082 m, about 175 mm out in the far SOL. The limiter is the lower
   divertor, and the antennas sitting 2–8 mm outside the LCFS is a real feature of the v14
   equilibrium, not an artefact of the component set.
3. **Emissivity sensitivity is weak once reflections are on.** ε = 0.10 / 0.12 / 0.15 gives a
   median brightness temperature of 96.7 / 97.8 / 99.2 °C — 2.5 °C for a 50 % change in ε. In a
   near-isothermal enclosure a lower ε emits less but reflects more and the two nearly cancel.
   Hot spots keep a real dependence (peak 128 → 141 °C). With reflections **off**, ε sets the
   apparent temperature directly and the sensitivity is strong.
4. **Reflections and an unphysical emissivity are incompatible.** With raysect's Fresnel
   tungsten (ε ≈ 0.026, 97 % reflective) and 5 bounces, the image went to 60.7–264.5 °C with
   96 % of pixels above 150 °C: the vessel acts as an integrating sphere and tends to a black
   body. Correct physics for that ε, and the reason realistic emissivity had to be settled
   before reflections could be used.
5. **Fresnel metal models produce a large angular artefact here.** With a fixed-emissivity
   inversion they gave a **+71 °C error on the upper divertor, a surface known to be exactly
   isothermal at 110.0 °C**, because ε(θ) rises above its normal-incidence value at oblique
   angles. Grey materials remove it, are valid for Ra > 1 µm surfaces, and match CEA practice
   (they fit n = 1.5 in a cos^n emission model but simulate with n = 1).
6. **The viewpoint decides whether hot spots are visible.** An earlier camera *outside* the
   vessel gave an image maximum of 454.8 °C while the surface reached 720 °C — and that maximum
   was identical with the vacuum vessel, the LFS protection or the nearest antenna removed. The
   antenna CAD bodies self-occlude: from outside, the camera sees their outboard side while the
   wetted faces point inboard. Only ~0.6 % of a closed CAD body's triangles are wetted.
7. **The camera has to be inside the vessel.** The original parameters came from a ParaView
   camera dialog with Position at R = 5.29 m, outside the vessel (R ≤ 3.41 m). ParaView is a
   renderer and ignores the wall; a ray tracer does not.

---

## 9. Limitations

- **Scenario mismatch.** The plasma is shot 53585 at 8 s, not pulse 55210, whose equilibrium
  and conducted SOL power were unavailable. The 1 MW is the riptrace study's value, not a
  measurement for either shot.
- **Antenna retraction** of 60 mm is a geometric correction. Two CAD models of the same antenna
  disagree by ~3 mm in how far they reach into the plasma (Q6A reaches psi 1.220705, C3 only
  1.218059), worth roughly a factor 2 in antenna load. **Resolve before quoting antenna
  numbers.**
- **Emissivity below 200 °C is extrapolated** — every published measurement starts there.
  Surface state (erosion, deposition, boronisation) moves ε by factors of several; no WEST
  boronisation measurement exists.
- **The 8° reflection lobe is a model parameter** from measured tungsten lobes reported as
  5–10° wide. No WEST-specific measurement.
- **One material for the whole traced surface.** irflow cannot yet assign per-region materials
  to the thermal-model surface, so divertor, baffle and antennas all use ε = 0.15 instead of
  0.15 / 0.1 / 0.15. Scene components do get their own.
- **Lateral conduction neglected**, constant material properties. An OpenFOAM or ElmerFEM run
  on the same heat flux would be the check.
- **The camera is reconstructed, not calibrated.** irflow supports `opencv` and `vectors`
  camera models once a real calibration exists.
- **Hardware vintage**: the antenna protection limiters were W-coated CFC at pulse 55210 and
  are being redesigned in CuCrZr with a boron coating; which the CAD represents is unconfirmed.
- **Sampling noise**: the reflection lobe is sampled one ray per hit, so some fine texture in
  the image is noise rather than structure.

---

## 10. Outputs on scratch

`/scratch` is purged after 60 days without access and is not long-term storage. Nothing here
has been copied to `/work/projects/` yet.

| Path | Contents |
|---|---|
| `/scratch/users/brankm/irflow_west/sn5358_retract60mm/<target>/` | the five full-wall traces |
| `/scratch/users/brankm/irflow_west/sn5358_retracted_heat_flux.vtp` | the merged heat flux surface |
| `/scratch/users/brankm/irflow_studies/WEST_sn5358_retracted_ir_images/` | the reference case: `ThermalModel/temperature.pvd`, `OpticalModel/images.pvd` |
| `/scratch/users/brankm/irflow_west/report/` | the report package and the scripts that build it |
| `/scratch/users/brankm/irflow_west/report/WEST_synthetic_IR_report.zip` | report, figures, the image matrix, a standalone replot script, and `REPORT_GUIDE.md` |
| `/scratch/users/brankm/irflow_west/logs/` | Slurm logs |

Also on scratch, superseded but kept: `WEST_divertor_ir_images`, `WEST_sn5358_ir_images`,
`WEST_west_limiter_ir_images`, `WEST_west_limiter_fullwall_ir_images`,
`WEST_west_limiter_fov_ir_images`, and the `fullwall/` and `fov_campaign/` trace directories.

---

## 11. Next steps

- **Resolve the two antenna CAD models** (Q6A vs C3) before quoting antenna heat flux.
- **Per-region materials** on the thermal-model surface, so divertor, baffle and antennas can
  take their own emissivities. Needs region tags through `TemperatureField`.
- **A narrow-lobe measurement** for WEST, to replace the assumed 8° FWHM.
- **A 3D thermal solver** on the same heat flux, to check `simple1d`. Note that the OpenFOAM
  backend's coded plasma BC is O(N_faces × N_FLT) per time step and will not survive a
  1.9 M-triangle surface without the Phase 4 rework.
- **A real camera calibration**, which would replace the reconstructed viewpoint.
- **The equilibrium and conducted SOL power of a pulse with a matching IR image**, which is
  what a genuine validation needs.
- **Copy the results worth keeping to `/work/projects/`** before the scratch purge.
