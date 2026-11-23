# ITER ICRH antenna / FWP 8-18 field-line tracing with riptrace

Redoes, in riptrace, the SMARDDA (SMITER) field-line-tracing cases behind
`~/smiter/study/icrh_antenna/flt_results/results/{FWP8_18,icrh}_elm_shift{0,4,6,8,10}cm.vtk`.
Conventions follow `riptrace/studies/common/west_study.py`.

## Files

| File | Role |
|---|---|
| `iter_icrh_study.py` | shared setup: the five shift cases, EQDSK loader, meshes, numerics, driver |
| `extract_smiter_meshes.py` | one-off: carve the four meshes out of `flt_results.hdf`, write them in metres |
| `verify_equilibrium.py` | no tracing: check the equilibrium of each shift against SMARDDA's `geoq.log` |
| `riptrace_fwp8_18.py` | case driver, first wall panels 8-18 |
| `riptrace_icrh_antenna.py` | case driver, ICRH Faraday screen |
| `smardda_q_profiles.py` | apply `calculate_q_perp.py`'s ELM / inter-ELM profiles to a riptrace map |
| `verify_q_profiles.py` | no tracing: check `smardda_q_profiles.py` against the q in the study's own results |
| `smardda_reference.py` | reduce a SMARDDA result to the numbers used as ground truth |
| `compare_to_smardda.py` | peak / power / wetted area of a riptrace map vs the SMARDDA one |
| `verify_wetted_criterion.py` | **cell by cell** confusion matrix of the wetted criterion vs SMARDDA, and a threshold sweep |
| `make_fwp_shadow.py` | one-off: rebuild the FWP shadow mesh with the target's own triangles |
| `compare_shadow_variants.py` | cell by cell comparison of the self-shadowing variants of one component |
| `run_flt.slm` | Slurm job for one component and one shift |
| `run_prep.slm`, `run_post.slm`, `run_smoke.slm`, `run_reference.slm`, `run_verify_*.slm`, `run_make_shadow.slm`, `run_compare_variants.slm` | Slurm wrappers for the steps above |

## Running

```bash
source ~/work/riptrace/studies/env_sdcc.sh     # riptrace_py + io_utils on PYTHONPATH
cd ~/work/irflow/cases/iter_icrh/flt

python3 -s extract_smiter_meshes.py            # once: ~500 MB of VTK on /scratch
sbatch --chdir=$PWD run_make_shadow.slm        # once: the rebuilt FWP shadow (10 min)
python3 -s verify_equilibrium.py               # cheap, do this before any trace

sbatch --chdir=$PWD --job-name=rt_fwp_4cm  run_flt.slm fwp8_18 4
sbatch --chdir=$PWD --job-name=rt_icrh_4cm run_flt.slm icrh_antenna 4

python3 -s smardda_q_profiles.py <result>.vtk --shift 4
```

`RIPTRACE_TARGET_STRIDE=500` traces every 500th target triangle against the full shadow:
use it to check the setup end to end in a couple of minutes, never for a result.
Both targets are large (584 262 and 235 230 triangles) and both shadows larger
(2 328 486 with the rebuilt FWP shadow, and 2 311 820), so nothing here belongs on the
login node.

## The five shifts

"Shift" is the outward displacement of the first separatrix at the outer midplane.
Everything in this table is read out of the SMITER study file or the exported SMARDDA run
directories; nothing is assumed.

| Delta_OMP | EQDSK | `beq_rmove` | `beq_bdryopt` | psi_bdry [Wb/rad] | R_sep,OMP [m] | Z_OMP [m] | B_pol [T] | B_tot [T] |
|---|---|---|---|---|---|---|---|---|
| 0 cm | `g900003_00230_ITER_15MA_eqdsk16HR.eqdsk` | - | 12 | -1.1276222 | 8.2034583 | 0.57633246 | 1.3914635 | 4.2404273 |
| 4 cm | `geqPullTo8cmDsep8cm_00000_RDHR.eqdsk` | -60 mm | 9 | -1.4763 | 8.2443853 | 0.66476740 | 1.3215637 | 4.1653990 |
| 6 cm | `geqPullTo8cmDsep8cm_00000_RDHR.eqdsk` | -40 mm | 9 | -1.4763 | 8.2643853 | 0.66476740 | 1.3183654 | 4.1670897 |
| 8 cm | `geqPullTo8cmDsep8cm_00000_RDHR.eqdsk` | -20 mm | 9 | -1.4763 | 8.2843853 | 0.66476740 | 1.3151827 | 4.1687760 |
| 10 cm | `geqPullTo8cmDsep8cm_00000_RDHR.eqdsk` | - | 9 | -1.4763 | 8.3043853 | 0.66476740 | 1.3120152 | 4.1704577 |

`beq_rmove` is a pure translation of the EQDSK R axis (RLEFT, RMAXIS, RLIM, RBBBS get
+ rmove, psi(R, Z) is untouched), as `EQDSK.mmMoveInR` in the study's `ELM_loss.py` shows.
The R_sep / B_pol / B_tot columns are SMARDDA *output* (`target/geoq.log`,
`SMITER-GEOQ rbdry / bpbdry / btotbdry`) and are exactly the `Rsep1OMPs`, `Bm` and `Btot`
lists hard-coded in `calculate_q_perp.py`. They are the acceptance criterion for the
riptrace equilibrium, which is why `verify_equilibrium.py` prints them side by side.

## Geometry

Four meshes, all in millimetres in the study, all divided by 1000 on extraction. Only the
first three have a copy outside `flt_results.hdf`.

| Mesh | Nodes | Triangles | Copy on disk |
|---|---|---|---|
| `FWP8_18` (target) | 297 164 | 584 262 | `~/smiter-compute/FWP8_18_elm_shift4cm/target/FWP8_18.vtk` |
| `FWP8_18_shadow` | 1 126 261 | 2 171 244 | `~/smiter-compute/FWP8_18_elm_shift4cm/shadow/FWP8_18_shadow.vtk` |
| `icrh_faraday_screen` (target) | 123 690 | 235 230 | `.../7_5_MA_SU_OUTBORD_1_new_target_new_shadow_g9000/target/ICRH_antenna_dec2019_transl_rot.vtk` |
| `icrh_faraday_screen_shadow` | 1 198 877 | 2 311 820 | none |

and one mesh built here, on scratch next to them, **used by default**:

| Mesh | Nodes | Triangles | Built by |
|---|---|---|---|
| `FWP8_18_shadow_rebuilt_m.vtk` | 1 205 605 | 2 328 486 | `make_fwp_shadow.py` (job 1335464) |

The ICRH shadow contains the antenna target itself node for node, which is harmless: a ray
launched 3e-5 m above a facet misses that same facet. The FWP shadow, **as it comes out of
the study**, instead contains the panels a second time as a *coarser re-mesh* whose facets
sit several millimetres off the target surface (median target-node to shadow-node distance
11.7 mm), far above the launch offset -- so a panel shadows itself.

### The self-shadowing error and the fix (resolved, 2026-11-21)

**Measured, and it was the main error of the FWP case.** At shift 10 cm with the original
shadow (job 1335359) the wetted fraction does not collapse -- 8.43 % against SMARDDA's
9.08 % -- but the loss sits exactly where it hurts: of SMARDDA's 100 hottest FWP cells,
**98 have a riptrace connection length of exactly 0.000 m**, their trace stopped by a
shadow facet within the launch offset. Those are the panel edges (|angle| 14-68 deg,
median 57 deg, against a median 4.9 deg over all loaded cells) and they carry SMARDDA's
peak, so the peak came out -18.9 % while the area was only -7.2 % off. The ICRH antenna
shows nothing of the kind: 6 cells of 38 809 and 0.00 % of the power.

**Adopted fix: rebuild the shadow mesh** (`make_fwp_shadow.py`, job 1335464, 10 min on
8 cores). It removes the 427 020 shadow facets that lie within 1 mm of the target surface
with a parallel normal (22.9214 m^2 of the target's own 22.9586 m^2) and appends the
target mesh itself: 2 171 244 -> **2 328 486 triangles**, 776.1573 -> 776.1946 m^2. The
rest of the torus, including the sides and backs of those same panel bodies (243 facets,
0.318 m^2), is kept, so inter-panel shadowing is unaffected -- only the duplicate surface
is gone. The mesh is on scratch as `meshes/FWP8_18_shadow_rebuilt_m.vtk` (95 MB) and is
selected by `ITER_ICRH_FWP_SHADOW` (default `rebuilt`; `original` reproduces the old run).
The twin is unambiguous: 17 of the shadow's 518 connected components hold any facet within
1 mm of the target, with on-surface area fractions 0.83-1.00, and the other 501 hold none;
412 577 facets are within 0.1 mm and 427 258 within 10 mm, so any tolerance between about
0.2 and 10 mm selects the same facets.

`SELF_SKIP = 0.005` was a **diagnostic, not the fix** (job 1335428). It reaches the same
numbers, but by ignoring every geometry hit within 5 mm of the launch point, including a
neighbouring panel's edge. `LAUNCH_OFFSET` is likewise untouched.

| at shift 10 cm | (a) original shadow | (b) `SELF_SKIP=5 mm`, original | (c) **rebuilt shadow (adopted)** |
|---|---|---|---|
| job | 1335359 | 1335428 | **1335491** |
| peak q_perp vs 2.0775 MW/m^2 | 1.6847, **-18.91 %** | 2.0469, -1.47 % | 2.0469, **-1.47 %** |
| power vs 767.80 kW | 674.31, **-12.18 %** | 727.42, -5.26 % | 727.39, **-5.26 %** |
| wetted area vs 2.0840 m^2 | 1.9343, -7.18 % | 1.9833, -4.83 % | 1.9831, **-4.84 %** |
| wetted fraction (SMARDDA 9.08 %) | 8.43 % | 8.64 % | 8.64 % |
| loaded cells vs 44 904 | 41 490, -7.60 % | 42 139, -6.16 % | 42 134, -6.17 % |
| Jaccard vs SMARDDA's loaded mask | 0.907 | 0.921 | **0.921** |
| power recall | 88.23 % | 95.23 % | **95.22 %** |
| false positives / false negatives [cells] | 405 / 3819 | 407 / 3172 | 406 / 3176 |
| of SMARDDA's 100 hottest cells, wetted | **2** | 100 | **100** |
| their riptrace \|angle\| vs SMARDDA | up to 67.84 deg off | <= 0.0695 deg | <= 0.0695 deg |
| SMARDDA-loaded cells killed at conn = 0 | 677 | 0 | 4 |

(c) reproduces (b) to **5 cells of 584 262 and 0.028 kW of 767.8 kW**
(`compare_shadow_variants.py`, job 1335509). That is the point of running both: the two
fixes are independent, so their agreement shows self-shadowing was the *whole* of the
former 17 % peak error and nothing else was hiding behind it. Remaining FWP error after
the fix: -1.5 % peak, -5.3 % power, which is the `conn:16` threshold, not the geometry
(the sweep below reaches 99.9 % recall at 10-12 m).

**Genuine inter-panel shadowing survives the rebuild** (same job). The histogram of the
length at which geometry stops a trace is unchanged except in the first bin:

| conn at the geometry hit | 0 | 5-20 mm | 20-100 mm | 0.1-1 m | 1-5 m | 5-16 m | > 16 m |
|---|---|---|---|---|---|---|---|
| original | 9504 | 11 429 | 100 951 | 316 573 | 61 367 | 42 948 | 41 490 |
| `SELF_SKIP=5 mm` | 2470 | 11 430 | 103 237 | 318 229 | 63 614 | 43 143 | 42 134 |
| rebuilt | 4151 | 11 436 | 103 132 | 317 069 | 63 246 | 43 094 | 42 134 |

All 584 262 cells still terminate on a geometry hit (`term_reason` 1) in every run. The
rebuilt run still stops 4151 traces at zero length, but only **4** of them are cells
SMARDDA loads (677 before): that geometry is real, not the twin --
`make_fwp_shadow.py`'s final check finds 948 target cells with a non-twin shadow facet
within 1 mm and 3253 within 5 mm, against `h_initial` = 10 mm. A 5 mm skip would fly
through all of it; the rebuild keeps it. 644 cells (0.0488 m^2, 53.7 kW of SMARDDA power)
change from shadowed to wetted between (a) and (c), and SMARDDA loads **643 of them**.

## SMARDDA vs riptrace

| | SMARDDA / SMITER | this setup |
|---|---|---|
| field | B computed from psi; SMITER applies an "override for ITER" and reports a raw central psi of -11.602480 against SIMAG = -13.835481 | B from psi: `B_R = -(1/R) dpsi/dZ`, `B_Z = (1/R) dpsi/dR`, `B_phi = F(psi)/R`, F clamped to its boundary value in the SOL |
| boundary | `beq_bdryopt` 9 (psi_ref) or 12 (EQDSK SIBRY) | `Pt_omp = (R_sep,OMP, Z_OMP)` taken from the SMARDDA log, so the same flux surface |
| profile | `profile_formula = 'samples'`, a 100-point tabulated q_par(r); `power_loss` and `decay_length` unused | riptrace has no tabulated profile: the comparable quantity is rebuilt by `smardda_q_profiles.py` from dr_sep and the angle |
| termination | `calculation_type = 'global'`, `termination_parameters(2) = 0.1` | `termination = "max_length"` + wetted iff connection length > 16 m (`WETTED_CRITERION`) -- **a free parameter with no SMARDDA counterpart**, always quote it with the sweep. `"omp_plane"` is available and **measured to be much worse**: Jaccard 0.11 / 0.09 against SMARDDA's loaded cells, 10 % of the power |
| integrator | `rel_error`/`abs_error` 1e-4, `initial_dt` 1e-4, `max_numsteps` 5000 | `tolerance` 1e-6, `h_initial` 0.01, `max_points` 5000, `max_length` 500 m |
| units | mm | m |
| dr_sep | mm, written per cell | `drsep_cells` in m, converted in the post-processing |

Two things SMARDDA pinned that this cannot: its ODE variable is not arc length, so
`initial_dt` and the error tolerances do not translate; and `'global'` tracing stops on the
flux-surface side rather than at the outer midplane, so "wetted" is defined differently.

## Heat flux

The SMARDDA runs produced geometry only. `calculate_q_perp.py` then appended

```
q_perp = (dr_sep + R_sep,OMP) / R_triangle * |sin(angle)| * q_par(dr_sep)
```

with the ELM filament profile (f_ELM 33 Hz, dW_ELM 0.6 MJ, 10 filaments, v_ELM 500 m/s,
sigma_r 30 mm, sigma_z 0.45 m, lambda_W 21.3 mm, gap-to-filament 2, n0 0.375e20 m^-3,
Te0 = Ti0 = 2500 eV, A 2.5) and the inter-ELM profile (P_SOL 100 MW, lambda_near 5 mm,
lambda_far 170 mm, break at 25 mm). `smardda_q_profiles.py` applies exactly that to a
riptrace result; it imports `ELM_loss.py` from the study directory rather than copying it.

## Result: shift 10 cm against SMARDDA

Full targets, `termination = max_length`, `WETTED_CRITERION = conn:16`, q_perp from
`smardda_q_profiles.py`. FWP with the **rebuilt** shadow, job 1335491 (28 cores, 19 min
25 s, kernel 1132.6 s) and ICRH job 1335360 (28 cores, 11 min 48 s). The FWP run with the
original shadow (job 1335359, 17 min 38 s, 6.6 GB) is in the third column for comparison.

| | SMARDDA | riptrace | diff | riptrace, original shadow |
|---|---|---|---|---|
| **FWP8_18** peak q_perp [MW/m^2] | 2.0775 | 2.0469 | **-1.5 %** | 1.6847 (-18.9 %) |
| FWP8_18 power [kW] | 767.80 | 727.39 | **-5.3 %** | 674.31 (-12.2 %) |
| FWP8_18 wetted area [m^2] | 2.0840 | 1.9831 | -4.8 % | 1.9343 (-7.2 %) |
| FWP8_18 wetted fraction | 9.08 % | 8.64 % | - | 8.43 % |
| **ICRH** peak q_perp [MW/m^2] | 2.3055 | 2.2716 | -1.5 % | - |
| ICRH power [kW] | 132.51 | 136.39 | +2.9 % |
| ICRH wetted area [m^2] | 0.6312 | 0.6557 | +3.9 % |
| ICRH wetted fraction | 19.88 % | 20.65 % | - |
| ICRH Faraday screen loaded cells | 22 009 | 22 585 | +2.6 % |
| ICRH Faraday screen power [kW] | 73.106 | 74.308 | +1.6 % |
| ICRH Faraday screen peak [MW/m^2] | 1.565 | 1.554 | -0.7 % |

Both components now agree within 5.5 % on every quantity. The FWP disagreement above 10 %
had a single measured cause, the coarse FWP shadow re-mesh, and the rebuilt shadow removes
it (see "The self-shadowing error and the fix").

**What is left is the wetted threshold, not the geometry.** At `conn:16` the
power-weighted recall is 95.22 % and the Jaccard index 0.921 (job 1335493); the sweep rises
to 97.66 % at 14 m and 99.93 % at 10 m, where the wetted area overshoots by 32 %. 16 m is a
**free parameter with no SMARDDA counterpart** -- SMARDDA stops at a flux-surface
termination surface, riptrace keeps going -- so every number taken from it must be quoted
with that sweep, never alone:

| threshold | 10 m | 12 m | 14 m | **16 m** | 18 m | 20 m |
|---|---|---|---|---|---|---|
| wetted area / SMARDDA | 1.323 | 1.119 | 1.004 | **0.952** | 0.846 | 0.704 |
| Jaccard | 0.721 | 0.872 | 0.942 | **0.921** | 0.796 | 0.675 |
| power recall | 99.93 % | 99.38 % | 97.66 % | **95.22 %** | 85.09 % | 74.01 % |

Geometry itself was never the problem. On the 41 728 cells both codes load, riptrace minus
SMARDDA is **-0.070 .. +0.044 deg in |angle|** (p5-p95 -0.004 .. +0.012) and
**+0.4 .. +3.8 mm in dr_sep** (median +1.0 mm); at dr_sep 52-236 mm the far-SOL exponential
(lambda_far 170 mm) dominates, so a +1 mm offset is a -0.6 % bias.

## Open questions for the user

1. **ICRH 0 cm.** `icrh_ss_shift0cm` in the study uses the *pulled* EQDSK with
   `beq_bdryopt = 12` and `beq_rmove = -60`, while `FWP8_18_ss_shift0cm` uses the baseline
   EQDSK with no move; `calculate_q_perp.py` then applies the baseline profile
   (R_sep = 8.203458 m) to both. The default here is the baseline equilibrium;
   `ITER_ICRH_SHIFT0_AS_IN_STUDY=1` reproduces the study's settings instead.
2. **`power_split`** is absent from all ten cases in the study, so SMARDDA's default was
   used and is not recorded. `F_SPLIT = 1/2` is riptrace's default; the later
   `~/smiter-compute/FWP8_18_elm_shift*cm` runs set `power_split = 1`. **This does not
   affect the comparison**: it only scales riptrace's own `Q_cells`, while the compared
   q_perp comes from `smardda_q_profiles.py`, which carries the study's own 0.5 factor and
   reproduces the study's q to 4e-6 % when fed SMARDDA's geometry (job 1335345).
3. ~~**`max_length`**~~ **resolved, not an issue.** Three independent measurements:
   (a) 0 of 819 492 traced cells on the two full targets reach the cap, and the longest
   trace of either is 111.3 m against the 500 m cap (jobs 1335359 / 1335360);
   (b) SMARDDA's own `lenpath` maxes at 16.6 m (FWP) / 18.0 m (ICRH);
   (c) `data/lconn_profile_10cm_outer.dat` gives 34 m at dr_sep 52 mm falling to 8.4 m at
   78.5 mm. The ">1000 m" worry is real only for dr_sep < ~1 mm; the closest cell on
   either target sits at dr_sep 52.5 mm. (`lenpath` and the `.dat` column are in
   millimetres and metres respectively -- reading `lenpath` as metres is what created the
   worry in the first place.)
4. **B at the separatrix.** `verify_equilibrium.py` (run 2026-11-21) reproduces SMARDDA's
   `rbdry` to within 7 um for all five shifts, so dr_sep is right, but B_pol comes out
   0.4 % low everywhere (`np.gradient` against SMARDDA's splines) and B_tot drifts from
   +0.77 % at 4 cm to -0.08 % at 10 cm, because here B_phi = F(psi)/R with F clamped in
   the SOL while SMARDDA's B_phi is not proportional to 1/R. Is that good enough, or
   should psi be differentiated with a spline?
