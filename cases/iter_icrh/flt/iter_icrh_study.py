"""Shared setup for the ITER ICRH antenna / first-wall-panel field-line-tracing study.

This module redoes, in riptrace, the SMARDDA (SMITER) field-line-tracing cases whose
results are

    ~/smiter/study/icrh_antenna/flt_results/results/FWP8_18_elm_shift{0,4,6,8,10}cm.vtk
    ~/smiter/study/icrh_antenna/flt_results/results/icrh_elm_shift{0,4,6,8,10}cm.vtk

and which the JNME 2021 paper "Assessment of plasma power deposition on the ITER ICRH
antennas" is based on. Conventions follow ``riptrace/studies/common/west_study.py``.

Where the SMARDDA setup came from
---------------------------------
The SMITER study file ``~/smiter/study/icrh_antenna/flt_results.hdf`` stores every case
as a JSON blob of SMARDDA namelist keys. Ten cases are in it, named
``FWP8_18_ss_shift{0,4,6,8,10}cm`` and ``icrh_ss_shift{0,4,6,8,10}cm``; their geometry
(four meshes) is in the embedded SMESH/MED component. Four of the FWP cases were also
exported to ``~/smiter-compute/FWP8_18_elm_shift*cm*/`` with the full ``*.ctl`` /
``*.log`` set, which is where the reference numbers in ``SHIFT_CASES`` below come from
(``target/geoq.log``, keys ``SMITER-GEOQ rbdry/zbdry/bpbdry/btotbdry``).

The ELM / inter-ELM heat-flux profiles are *not* part of the field-line tracing: the
SMARDDA run only produced the geometry fields (psi, incidence angle, connection length,
dr_sep) and ``calculate_q_perp.py`` turned those into q_perp afterwards. The same split
is kept here -- see ``smardda_q_profiles.py``.

The five "shifts"
-----------------
"Shift" is the outward displacement Delta_OMP of the first separatrix at the outer
midplane relative to the baseline 15 MA equilibrium. It is produced in two ways:

* 0 cm   : the baseline equilibrium ``g900003_00230_ITER_15MA_eqdsk16HR.eqdsk``, with
           SMARDDA ``beq_bdryopt = 12`` (plasma boundary taken from the EQDSK, i.e.
           psi_bdry = SIBRY = -1.1276222) and no radial move.
* 4-10 cm: the pulled equilibrium ``geqPullTo8cmDsep8cm_00000_RDHR.eqdsk`` with
           ``beq_bdryopt = 9`` and ``beq_psiref = -1.4763``, moved radially inwards by
           ``beq_rmove`` = 0 / -20 / -40 / -60 mm for 10 / 8 / 6 / 4 cm.

``beq_rmove`` is a pure translation of the EQDSK R axis (RLEFT, RMAXIS, RLIM, RBBBS all
get + rmove; psi(R, Z) itself is untouched) -- see ``EQDSK.mmMoveInR`` in the study's own
``ELM_loss.py``. ``load_equilibrium`` does exactly that.

How close this gets to SMARDDA (measured, ``verify_equilibrium.py``, 2026-11-21)
-------------------------------------------------------------------------------
The separatrix position is reproduced exactly: R where psi = psi_bdry on the OMP line
comes out within 7 um of SMARDDA's ``rbdry`` for all five shifts, so dr_sep -- the one
quantity the heat flux depends on -- agrees. The field at that point does not quite:

    shift   B_pol riptrace / SMARDDA      B_tot riptrace / SMARDDA
     0 cm   1.38644 / 1.39146  (-0.36%)   4.23871 / 4.24043  (-0.04%)
     4 cm   1.31595 / 1.32156  (-0.42%)   4.19737 / 4.16540  (+0.77%)
     6 cm   1.31277 / 1.31837  (-0.42%)   4.18721 / 4.16709  (+0.48%)
     8 cm   1.30960 / 1.31518  (-0.42%)   4.17710 / 4.16878  (+0.20%)
    10 cm   1.30644 / 1.31202  (-0.43%)   4.16704 / 4.17046  (-0.08%)

B_pol is low by a constant 0.4 %: ``np.gradient`` is a second-order central difference on
a 257 x 513 grid where SMARDDA uses splines. B_tot drifts with the radial move because
here B_phi = F(psi)/R with F clamped to its boundary value in the SOL -- the vacuum 1/R
field -- while SMARDDA's logged B_phi is not proportional to 1/R across the four shifted
cases (it also prints ``beq_m:beq_readequil:49:- override for ITER`` and reports a raw
central psi of -11.602480 against the EQDSK's SIMAG = -13.835481, so it rescales psi).
B_pol and B_tot enter the inter-ELM profile as B_tot / B_pol, where the two errors partly
cancel; they do not enter dr_sep. Rerun ``verify_equilibrium.py`` on any new machine.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from riptrace_py import RipTraceHPCParams
from riptrace_py.magnetic_field import MagneticField, MagneticFlux
from riptrace_py.riptrace_case import RipTraceCase, RipTraceNumericalParams
from riptrace_py.riptrace_mesh import Shadow, Target

_HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
#  Inputs
# ---------------------------------------------------------------------------
# The SMARDDA study: EQDSKs, connection-length profiles and the ELM model live here.
SMARDDA_DIR = Path(os.environ.get(
    "ITER_ICRH_SMARDDA_DIR",
    Path.home() / "smiter" / "study" / "icrh_antenna" / "flt_results"))
SMARDDA_DATA = SMARDDA_DIR / "data"
SMARDDA_RESULTS = SMARDDA_DIR / "results"
SMITER_STUDY_HDF = SMARDDA_DIR.parent / "flt_results.hdf"

# Target and shadow meshes in metres, produced by extract_smiter_meshes.py out of
# SMITER_STUDY_HDF. Nothing large is written into the repository.
MESH_DIR = Path(os.environ.get(
    "ITER_ICRH_MESH_DIR",
    Path("/scratch/users") / os.environ.get("USER", "brankm") / "iter_icrh_flt" / "meshes"))

# ---------------------------------------------------------------------------
#  Components -- the two SMARDDA targets and their shadow meshes
# ---------------------------------------------------------------------------
# Mesh sizes are the ones in the SMITER study (and, where a copy exists on disk, in
# ~/smiter-compute); they are asserted on load so a wrong file is noticed immediately.
# The FWP shadow mesh exists in two versions and the choice is a *physics* choice, so it
# is explicit and it is printed with every run (see FWP_SHADOW below and make_fwp_shadow.py):
#
#   "rebuilt" (default)  FWP8_18_shadow_rebuilt_m.vtk -- the coarse twin of the panels
#                        replaced by the target mesh itself, rest of the torus untouched.
#   "original"           FWP8_18_shadow_m.vtk -- as it comes out of the SMITER study.
#
# The original makes the panels shadow themselves: the twin's facets sit a few millimetres
# off the target surface, i.e. far above the 3e-5 m launch offset, so 98 of SMARDDA's 100
# hottest cells get a connection length of exactly 0 m (see SELF_SKIP for the measurement).
FWP_SHADOW_FILES: dict[str, tuple[str, int]] = {
    "original": ("FWP8_18_shadow_m.vtk", 2_171_244),
    "rebuilt": ("FWP8_18_shadow_rebuilt_m.vtk", 2_328_486),
}
FWP_SHADOW = os.environ.get("ITER_ICRH_FWP_SHADOW", "rebuilt")
if FWP_SHADOW not in FWP_SHADOW_FILES:
    raise ValueError(f"ITER_ICRH_FWP_SHADOW must be one of {sorted(FWP_SHADOW_FILES)}, "
                     f"got {FWP_SHADOW!r}")

COMPONENTS: dict[str, dict[str, Any]] = {
    "fwp8_18": dict(
        label="ITER first wall panels 8-18, one sector (phi 2.0-29.9 deg)",
        smiter_mesh="FWP8_18",
        target_file="FWP8_18_m.vtk",
        shadow_file=FWP_SHADOW_FILES[FWP_SHADOW][0],
        n_target_triangles=584_262,
        n_shadow_triangles=FWP_SHADOW_FILES[FWP_SHADOW][1],
        result_pattern="FWP8_18_elm_shift{shift}cm.vtk"),
    "icrh_antenna": dict(
        label="ITER ICRH antenna Faraday screen (front faces of the Faraday bars)",
        smiter_mesh="icrh_faraday_screen",
        target_file="icrh_faraday_screen_m.vtk",
        shadow_file="icrh_faraday_screen_shadow_m.vtk",
        n_target_triangles=235_230,
        n_shadow_triangles=2_311_820,
        result_pattern="icrh_elm_shift{shift}cm.vtk"),
}


# ---------------------------------------------------------------------------
#  The five equilibrium shifts
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ShiftCase:
    """One Delta_OMP case, with the SMARDDA settings and its reference numbers.

    ``psi_bdry``, ``r_sep_omp``, ``z_omp``, ``r_axis``, ``bpol_omp`` and ``btot_omp`` are
    *SMARDDA output*, read from ``<case>/target/geoq.log`` of the exported runs in
    ~/smiter-compute (``SMITER-GEOQ psibdry / rbdry / zbdry / rcen / bpbdry / btotbdry``).
    They are not inputs here: they are what the riptrace equilibrium must reproduce, and
    the same five (R_sep, B_pol, B_tot) triples that ``calculate_q_perp.py`` hard-codes.
    """

    shift_cm: int
    eqdsk: str
    r_move_mm: float          # SMARDDA beq_rmove [mm], a pure radial translation
    bdry_opt: int             # SMARDDA beq_bdryopt: 12 = psi from EQDSK, 9 = psiref
    psi_bdry: float           # SMARDDA psibdry [Wb/rad]
    r_sep_omp: float          # R of the first separatrix at the OMP [m]
    z_omp: float              # Z of the OMP line (= magnetic axis Z in SMARDDA) [m]
    r_axis: float             # R of the magnetic axis after the move [m]
    bpol_omp: float           # |B_pol| at (r_sep_omp, z_omp) [T]
    btot_omp: float           # |B| at (r_sep_omp, z_omp) [T]
    lconn_file: str           # connection-length profile used by the ELM model

    @property
    def r_shift_m(self) -> float:
        """Radial translation applied to the EQDSK grid [m]."""
        return self.r_move_mm * 1e-3


BASELINE_EQDSK = "g900003_00230_ITER_15MA_eqdsk16HR.eqdsk"
PULLED_EQDSK = "geqPullTo8cmDsep8cm_00000_RDHR.eqdsk"

SHIFT_CASES: dict[int, ShiftCase] = {
    0: ShiftCase(0, BASELINE_EQDSK, 0.0, 12, -1.1276222,
                 8.2034583, 0.57633246, 6.4182694, 1.3914635, 4.2404273,
                 "lconn_profile_shift_0cm.dat"),
    4: ShiftCase(4, PULLED_EQDSK, -60.0, 9, -1.4763,
                 8.2443853, 0.66476740, 6.3505264, 1.3215637, 4.1653990,
                 "lconn_profile_shift_4cm.dat"),
    6: ShiftCase(6, PULLED_EQDSK, -40.0, 9, -1.4763,
                 8.2643853, 0.66476740, 6.3705264, 1.3183654, 4.1670897,
                 "lconn_profile_shift_6cm.dat"),
    8: ShiftCase(8, PULLED_EQDSK, -20.0, 9, -1.4763,
                 8.2843853, 0.66476740, 6.3905264, 1.3151827, 4.1687760,
                 "lconn_profile_shift_8cm.dat"),
    10: ShiftCase(10, PULLED_EQDSK, 0.0, 9, -1.4763,
                  8.3043853, 0.66476740, 6.4105264, 1.3120152, 4.1704577,
                  "lconn_profile_shift_10cm.dat"),
}

# The ICRH 0 cm case is the one inconsistency in the original study: unlike
# FWP8_18_ss_shift0cm (baseline EQDSK, no move) the SMITER study defines
# icrh_ss_shift0cm with the *pulled* EQDSK, beq_bdryopt = 12 and beq_rmove = -60.
# With bdryopt 12 that takes psi_bdry = SIBRY = -1.5999191 of the pulled EQDSK, which is
# neither the baseline separatrix nor any of the four shifted ones, while
# calculate_q_perp.py applies the baseline profile (R_sep = 8.203458) to the result.
# Reproducing it bit-for-bit needs the user's decision, so it is opt-in.
ICRH_SHIFT0_AS_IN_STUDY = ShiftCase(
    0, PULLED_EQDSK, -60.0, 12, -1.5999191,
    float("nan"), 0.66476740, 6.3505264, float("nan"), float("nan"),
    "lconn_profile_shift_0cm.dat")


# ---------------------------------------------------------------------------
#  Physics
# ---------------------------------------------------------------------------
# SMARDDA powcal settings of the ten cases in flt_results.hdf:
#   calculation_type 'global', shadow_control 1, profile_formula 'samples',
#   power_loss 100e6, decay_length 0.026, coord_of_positions 'radius',
#   number_of_positions 100 (+ the tabulated positions / deposition_profile arrays).
# Because the profile is 'samples', power_loss and decay_length do NOT set the
# deposition there -- the table does. They are kept here only because riptrace's
# compute_power_deposition needs a profile of its own; the quantity to compare with the
# paper is produced by smardda_q_profiles.py from dr_sep and the incidence angle.
PLOSS = 100e6           # [W] SMARDDA power_loss
LAMBDA_MAIN = 0.026     # [m] SMARDDA decay_length
# SMARDDA power_split is absent from all ten cases in the study, so SMARDDA's own default
# applies; it is NOT recorded anywhere we can read. riptrace's F has the same meaning.
# (The separate, later ~/smiter-compute/FWP8_18_elm_shift*cm runs set power_split = 1.)
#
# This value affects *only* riptrace's own Q_cells array, which is not the quantity
# compared with the study: smardda_q_profiles.py carries the study's own split (the
# factor 0.5 in its steady_profile) and reproduces the q_perp in the study's result files
# to 4e-6 % when fed SMARDDA's own drsep and angle (verify_q_profiles.py, job 1335345).
# So the validation table does not depend on F_SPLIT; anyone using Q_cells instead does,
# linearly, and would have to establish the SMARDDA default first.
F_SPLIT = 1 / 2

# ---------------------------------------------------------------------------
#  Numerics
# ---------------------------------------------------------------------------
# SMARDDA &odesparameters of these cases: rel_error 1e-4, abs_error 1e-4,
# initial_dt 1e-4, max_numsteps 5000, termination_parameters(2) = 0.1.
# Only max_numsteps maps one-to-one (-> max_points). SMARDDA integrates in its own
# field-line coordinate, so its initial_dt and tolerances are not riptrace's h_initial and
# tolerance; the riptrace values validated in benchmarks/case_WEST_57757_t30 are used.
#
# Neither cap binds, measured on the *full* targets at shift 10 cm (jobs 1335359 /
# 1335360): term_reason 2 (max_length cap) is reached by 0 of 584262 FWP and 0 of 235230
# ICRH cells, and the longest trace of either is 111.3 m against the 500 m cap. The worry
# that SMARDDA connection lengths reach ~1000 m came from reading its `lenpath` array as
# metres; it is millimetres (see smardda_reference.py), so SMARDDA's longest trace is
# 16.6 m (FWP) / 18.0 m (ICRH) and the 500 m cap is ~30x the distance needed.
#
# Measured, not assumed (smoke tests of 2026-11-21, shift 10 cm, both components):
# raising max_points 5000 -> 60000 and max_length 500 -> 2000 m changes **nothing** --
# the same 470 of 4901 ICRH cells still stop with term_reason 3 at 34-40 m, and no cell
# of either component ever reaches term_reason 2. So neither cap binds here: those cells
# are genuine *domain exits*. The ICRH shadow mesh spans only Z [-3.11, 4.86] m while the
# field grid goes to Z = -5.5 m, so a field line heading for the divertor leaves the grid
# through that hole. Caps are kept overridable to make that re-measurable, not because
# they are suspected.
MAX_POINTS = int(os.environ.get("ITER_ICRH_MAX_POINTS", "5000"))
MAX_LENGTH = float(os.environ.get("ITER_ICRH_MAX_LENGTH", "500.0"))      # [m]
LAUNCH_OFFSET = 3e-5    # [m] riptrace default; SMARDDA has no direct equivalent
# Hits closer than SELF_SKIP to the launch point (measured along the trace) are ignored.
# Both shadow meshes here contain the target surface itself; the ICRH one node for node,
# which is harmless (the launch point is 3e-5 m above the facet the ray belongs to, so it
# misses it), and the FWP one -- *before* make_fwp_shadow.py -- as a coarser re-mesh whose
# facets can sit several millimetres *above* the launch point, which is not harmless.
#
# Kept at 0, deliberately. The self-shadowing it could mask was the largest single error
# of the FWP case and has been removed in the *geometry* instead, by rebuilding the shadow
# mesh (FWP_SHADOW = "rebuilt", make_fwp_shadow.py): the coarse twin of the panels is
# replaced by the target mesh itself (2 171 244 -> 2 328 486 triangles) and the rest of the
# torus is untouched. Full target, shift 10 cm, same numerics throughout, reduced by
# compare_to_smardda.py and verify_wetted_criterion.py:
#
#   shadow / self_skip            peak q_perp   power    wetted area  Jaccard  P recall  job
#   original, 0 mm                 -18.91 %   -12.18 %    -7.18 %      0.907    88.23 %  1335359
#   original, 5 mm (diagnostic)     -1.47 %    -5.26 %    -4.83 %      0.921    95.23 %  1335428
#   rebuilt,  0 mm (ADOPTED)        -1.47 %    -5.26 %    -4.84 %      0.921    95.22 %  1335491
#
# The two fixes land on the same answer -- they differ on 5 cells of 584 262 and 0.028 kW
# of 767.8 kW (compare_shadow_variants.py, job 1335509) -- which is what identifies
# self-shadowing as the *whole* of the former 17 % peak error, with nothing else hiding
# behind it. The rebuild is adopted because it removes the cause; the skip hides it.
#
# The mechanism, measured rather than inferred. With the original shadow, 98 of SMARDDA's
# 100 hottest FWP cells have a riptrace connection length of exactly 0.000 m -- stopped by
# the panels' own coarse shadow twin within the 3e-5 m launch offset. They are panel-edge
# cells (|angle| 14-68 deg) and they carry the peak, which is why the peak error was 13x
# the area error. With the rebuilt shadow, at self_skip 0, all 100 are wetted (connection
# length 16.05-27.75 m, median 19.9 m) and their |angle| matches SMARDDA to 0.0695 deg;
# over all 44 904 cells SMARDDA loads, the ones killed at zero length fall from 677 to 4.
# The launch offset alone is therefore enough once the shadow and the target are the same
# mesh, which is how the ICRH case always behaved.
#
# Why the skip is not adopted, measured on the same three runs (job 1335509). A 5 mm skip
# is blind to *all* geometry within 5 mm of the launch point, not only to the twin. With
# the rebuilt shadow the twin is gone, and yet 4 151 traces are still stopped at zero
# length: that geometry is real (make_fwp_shadow.py's final check finds 948 target cells
# with another, non-twin shadow facet within 1 mm and 3 253 within 5 mm, against an
# h_initial of 10 mm), and a 5 mm skip would fly straight through all of it. At this shift
# those cells are dry either way -- the two columns differ by 5 cells -- so the aggregate
# numbers do not punish the skip; the objection is physical, not numerical, and a
# different equilibrium or a tighter inter-panel gap would make it numerical. The gaps
# between adjacent panel facets are themselves below 5 mm, so the skip has no margin to
# work in. It is kept available only to re-measure the table above.
SELF_SKIP = float(os.environ.get("ITER_ICRH_SELF_SKIP", "0.0"))          # [m]
H_INITIAL = 0.01        # [m]
H_MIN = 1e-6            # [m]
H_MAX = float(os.environ.get("ITER_ICRH_H_MAX", "0.1"))                  # [m]
# SMARDDA used rel_error = abs_error = 1e-4; 1e-6 is the value validated in riptrace's own
# benchmarks/case_WEST_57757_t30. Measured: 1e-6 -> 1e-4 changes no result here at all
# (the ICRH smoke test is identical in every printed figure), so the integrator is not
# what limits this case.
TOLERANCE = float(os.environ.get("ITER_ICRH_TOLERANCE", "1e-6"))
KDTREE_MAX_DEPTH = 48

# How a trace ends, and therefore what "wetted" means. This is the one *model* difference
# with SMARDDA and it dominates the comparison, so it is a run-time choice:
#
# "omp_plane"  -- wetted iff the field line crosses Z = z_omp on the outboard side. For
#                 the ICRH antenna (Z in [-0.37, 1.63] m, straddling z_omp = 0.665 m)
#                 this is nearly a geometric test on the launch point, and a cell whose
#                 field line runs the other way, towards the divertor, can never qualify.
# "max_length" -- the trace runs until it hits a shadow surface, the length cap or the
#                 domain edge; riptrace then calls a cell wetted iff its connection
#                 length exceeds 10 m (hard-coded in riptrace_case.py). That is much
#                 closer to SMARDDA's calculation_type = 'global', which ends a trace on
#                 the flux-surface side and calls a cell shadowed only on a geometry hit.
#
# "max_length" is the default because the difference is measured, not argued. Per cell
# against SMARDDA's loaded mask at shift 10 cm (verify_wetted_criterion.py), the
# omp_plane mask (jobs 1335410 / 1335411) scores Jaccard 0.112 (FWP) / 0.086 (ICRH) and
# carries 10.45 % / 9.94 % of SMARDDA's power, with roughly half of its wetted cells not
# loaded in SMARDDA at all -- it selects the *wrong* cells, not merely fewer of them.
# The reason is visible in the output: the omp_plane test fires after a median 1.05 m
# (FWP) / 0.45 m (ICRH) of trace, so for a target straddling Z = z_omp it is close to a
# geometric test on the launch point. max_length + WETTED_CRITERION below scores 0.921 /
# 0.958 and 95.2 % / 99.8 % of the power on the same cells. (The omp_plane measurement
# predates the shadow rebuild and was not repeated: it loses by a factor 8 in Jaccard, far
# outside anything the shadow mesh does.)
TERMINATION = os.environ.get("ITER_ICRH_TERMINATION", "max_length")

# Which cells count as wetted, i.e. get a heat flux. riptrace decides this itself inside
# compute_wetted_area (``term_reason == 0`` in omp_plane mode, ``connection_length > 10 m``
# in max_length mode) and then zeroes drsep and angle on the dry cells, so the choice has
# to be made before compute_power_deposition -- hence here and not in post-processing.
#
# "code"       -- leave riptrace's own mask alone.
# "conn:<L>"   -- wetted iff the connection length exceeds L metres.
#
# The second one exists because SMARDDA's loaded cells are exactly the cells whose trace
# survived a certain distance. Measured on the study's own results (smardda_reference.py;
# lenpath is in millimetres like every SMARDDA length): every loaded cell has
# lenpath 7.94-16.63 m on FWP8_18 and 15.90-17.97 m on the ICRH antenna, while the
# cells SMARDDA leaves unloaded sit at a median of 0.39 m / 0.18 m. There is a clean gap.
#
# The threshold is a *free parameter with no SMARDDA counterpart* -- SMARDDA stops at a
# flux-surface termination surface, riptrace keeps going -- so it is not justified by the
# wetted area it reproduces (two different sets of cells can have the same area) but by
# per-cell agreement with SMARDDA's loaded mask on the same mesh. verify_wetted_criterion
# sweeps it and prints the confusion matrix; at shift 10 cm (jobs 1335493 / 1335404, FWP
# with the rebuilt shadow) the Jaccard index against SMARDDA's loaded cells is
#     L [m]    12     14     16     18     20     24
#     FWP     0.872  0.942  0.921  0.796  0.675  0.519
#     ICRH    0.895  0.895  0.958  0.962  0.962  0.962
# i.e. FWP peaks at 14 m and ICRH plateaus from 16 m; 16 m is the compromise used for both
# and no value is good for both to better than ~0.92. Report the sensitivity, never a
# single number: at 14 m the FWP wetted area is 1.00x SMARDDA's and the ICRH 1.11x, at
# 16 m 0.95x and 1.04x. The sweep is printed with every verification run for that reason.
WETTED_CRITERION = os.environ.get("ITER_ICRH_WETTED", "conn:16")


def numerical_params(case: ShiftCase) -> RipTraceNumericalParams:
    """Integrator and termination settings for one shift case.

    See ``TERMINATION`` for the one model difference with SMARDDA.
    """
    params = RipTraceNumericalParams()
    params.max_length = MAX_LENGTH
    params.offset = LAUNCH_OFFSET
    params.max_points = MAX_POINTS
    params.kdtree_max_depth = KDTREE_MAX_DEPTH
    params.h_initial = H_INITIAL
    params.tolerance = TOLERANCE
    params.h_min = H_MIN
    params.h_max = H_MAX
    params.self_skip = SELF_SKIP
    if TERMINATION not in ("omp_plane", "max_length"):
        raise ValueError(f"ITER_ICRH_TERMINATION must be 'omp_plane' or 'max_length', "
                         f"got {TERMINATION!r}")
    params.termination = TERMINATION
    # SMARDDA's outer midplane is the height of the magnetic axis, not Z = 0.
    params.omp_z = case.z_omp
    params.omp_r_center = case.r_axis
    return params


# ---------------------------------------------------------------------------
#  EQDSK
# ---------------------------------------------------------------------------
_FLOAT_RE = r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[Ee][+-]?\d+)?"


def read_eqdsk(path: Path) -> dict[str, Any]:
    """Parse a G-EQDSK file into the quantities this study needs.

    ``riptrace_py.io_reader.read_eqdsk_file`` is deliberately not used: it passes br and
    bz to ``MagneticField(phi, z, r, bphi, br, bz)`` the wrong way round, gives phi in
    radians where ``MagneticField`` documents degrees, and its ``force_negative_psi``
    negates psi (hence B_R, B_Z) without negating B_phi, which reverses the helicity.
    The same three bugs are listed in riptrace's ``studies/common/west_study.py``.
    """
    lines = path.read_text(errors="ignore").splitlines()
    ints = [tok for tok in lines[0].split() if re.fullmatch(r"\d+", tok)]
    nw, nh = int(ints[-2]), int(ints[-1])

    values = np.array([float(v) for v in re.findall(_FLOAT_RE, "\n".join(lines[1:]))])
    cursor = 0

    def take(count: int) -> np.ndarray:
        nonlocal cursor
        out = values[cursor:cursor + count]
        cursor += count
        return out

    scalars = take(20)
    rdim, zdim, rcentr, rleft, zmid = scalars[0:5]
    rmaxis, zmaxis, simag, sibry, bcentr = scalars[5:10]
    current = scalars[10]
    fpol = take(nw)
    take(nw)            # pres
    take(nw)            # ffprim
    take(nw)            # pprime
    psi = take(nw * nh).reshape((nh, nw))       # (Z, R)
    return dict(nw=nw, nh=nh, rdim=rdim, zdim=zdim, rcentr=rcentr, rleft=rleft,
                zmid=zmid, rmaxis=rmaxis, zmaxis=zmaxis, simag=simag, sibry=sibry,
                bcentr=bcentr, current=current, fpol=fpol, psi=psi)


def load_equilibrium(case: ShiftCase, nphi: int = 37) -> tuple[MagneticField, MagneticFlux]:
    """Build the riptrace equilibrium of one shift case from its EQDSK.

    The radial shift of SMARDDA's ``beq_rmove`` is applied as a translation of the R
    axis, exactly as ``EQDSK.mmMoveInR`` in the study's ELM_loss.py does: RLEFT and
    RMAXIS move, psi(R, Z) does not.

    B is derived from psi, as SMARDDA does for these cases:
        B_R = -(1/R) dpsi/dZ,  B_Z = (1/R) dpsi/dR,  B_phi = F(psi)/R
    with F linearly interpolated on psi in [SIMAG, SIBRY] and clamped to its boundary
    value outside -- i.e. the vacuum 1/R field in the SOL. psi is left exactly as the
    file has it (negative on axis, rising outwards); fpol is negative here, so B_phi < 0
    and B_Z > 0 outboard, the helicity SMARDDA reports ("Right-handed helical field like
    ITER").

    ``nphi`` only sets how finely the axisymmetric field is sampled in phi. Linear
    interpolation between identical slices is exact, so this is a memory knob
    (nphi x nh x nw doubles per component), not a physics one. It must span the full
    0-360 degrees inclusive, or traces end at the wrap-around as a domain exit.
    """
    eq = read_eqdsk(SMARDDA_DATA / case.eqdsk)
    nw, nh = eq["nw"], eq["nh"]
    dr = case.r_shift_m

    r_1d = np.linspace(eq["rleft"] + dr, eq["rleft"] + dr + eq["rdim"], nw)
    z_1d = np.linspace(eq["zmid"] - eq["zdim"] / 2, eq["zmid"] + eq["zdim"] / 2, nh)
    psi = eq["psi"]

    dpsi_dz, dpsi_dr = np.gradient(psi, z_1d[1] - z_1d[0], r_1d[1] - r_1d[0])
    rr = np.tile(r_1d, (nh, 1))
    br = -dpsi_dz / rr
    bz = dpsi_dr / rr

    psi_1d = np.linspace(eq["simag"], eq["sibry"], nw)
    fpol = eq["fpol"]
    if psi_1d[0] > psi_1d[-1]:
        psi_1d, fpol = psi_1d[::-1], fpol[::-1]
    bphi = np.interp(psi.ravel(), psi_1d, fpol).reshape((nh, nw)) / rr

    phi_1d = np.linspace(0.0, 360.0, nphi)      # degrees, endpoint included
    tile = lambda a: np.repeat(a[None, :, :], nphi, axis=0).ravel()  # noqa: E731

    field = MagneticField(phi_1d, z_1d, r_1d, tile(bphi), tile(br), tile(bz))
    field.calc_field_properties()
    flux = MagneticFlux(phi_1d, z_1d, r_1d, tile(psi))
    flux.calc_flux_properties()

    print(f"[field] {case.eqdsk}  {nw} x {nh}  R [{r_1d[0]:.4f}, {r_1d[-1]:.4f}] m  "
          f"Z [{z_1d[0]:.4f}, {z_1d[-1]:.4f}] m  beq_rmove {case.r_move_mm:+.0f} mm",
          flush=True)
    print(f"[field] psi_axis {eq['simag']:.6f}, psi_bdry(file) {eq['sibry']:.6f}, "
          f"SMARDDA psi_bdry {case.psi_bdry:.6f} Wb/rad; "
          f"R_axis {eq['rmaxis'] + dr:.6f} m, Ip {eq['current']:.4g} A", flush=True)
    return field, flux


def omp_reference(field: MagneticField, case: ShiftCase) -> dict[str, float]:
    """B at the OMP separatrix point, next to the value SMARDDA's geoq.log reports."""
    br = float(field.interp_br_3d((0.0, case.z_omp, case.r_sep_omp)))
    bz = float(field.interp_bz_3d((0.0, case.z_omp, case.r_sep_omp)))
    bphi = float(field.interp_bphi_3d((0.0, case.z_omp, case.r_sep_omp)))
    bpol = float(np.hypot(br, bz))
    btot = float(np.sqrt(br * br + bz * bz + bphi * bphi))
    print(f"[omp] shift {case.shift_cm:2d} cm  R_sep {case.r_sep_omp:.6f} m, "
          f"Z {case.z_omp:.6f} m", flush=True)
    print(f"[omp]   riptrace B_pol {bpol:.6f} T, B_tot {btot:.6f} T "
          f"(B_phi {bphi:.6f} T)", flush=True)
    print(f"[omp]   SMARDDA  B_pol {case.bpol_omp:.6f} T, B_tot {case.btot_omp:.6f} T",
          flush=True)
    return dict(br=br, bz=bz, bphi=bphi, bpol=bpol, btot=btot)


# ---------------------------------------------------------------------------
#  Meshes
# ---------------------------------------------------------------------------
def read_legacy_vtk_triangles(path: Path) -> dict[str, np.ndarray]:
    """Read an ASCII legacy VTK UNSTRUCTURED_GRID of triangles.

    ``io_utils.read_vtk`` parses line by line into Python lists; these meshes have up to
    1.2 M points and 2.3 M triangles, where that costs minutes and gigabytes. The block
    layout written by extract_smiter_meshes.py is fixed, so numpy can take it in one go.
    """
    with path.open() as handle:
        for _ in range(4):
            handle.readline()
        header = handle.readline().split()
        if header[0] != "POINTS":
            raise ValueError(f"{path}: expected POINTS, got {header[0]!r}")
        n_points = int(header[1])
        nodes = np.fromstring("".join(handle.readline() for _ in range(n_points)),
                              sep=" ").reshape(n_points, 3)
        header = handle.readline().split()
        while not header:
            header = handle.readline().split()
        if header[0] != "CELLS":
            raise ValueError(f"{path}: expected CELLS, got {header[0]!r}")
        n_cells = int(header[1])
        cells = np.fromstring("".join(handle.readline() for _ in range(n_cells)),
                              sep=" ", dtype=float).reshape(n_cells, 4)[:, 1:]
    return {"nodes": nodes, "cells": cells.astype(np.int64)}


def _mesh_path(component: str, role: str) -> Path:
    path = MESH_DIR / COMPONENTS[component][f"{role}_file"]
    if not path.exists():
        raise FileNotFoundError(
            f"{component} {role} mesh {path} not found. Build the meshes once with\n"
            f"    python3 {_HERE / 'extract_smiter_meshes.py'}\n"
            f"which carves them out of {SMITER_STUDY_HDF} and writes them in metres to "
            f"{MESH_DIR} (ITER_ICRH_MESH_DIR overrides).")
    return path


def load_target(component: str) -> Target:
    """Target mesh of one component, in metres."""
    spec = COMPONENTS[component]
    mesh = read_legacy_vtk_triangles(_mesh_path(component, "target"))
    _check_size(component, "target", len(mesh["cells"]), spec["n_target_triangles"])
    target = Target(name=component)
    target.set_nodes(mesh["nodes"])
    target.set_triangles(mesh["cells"])
    return target


def load_shadow(component: str) -> Shadow:
    """Shadow mesh of one component, in metres.

    Each component keeps the shadow mesh SMARDDA used for it; they are different meshes
    (2 171 244 and 2 311 820 triangles) and are not interchangeable.
    """
    spec = COMPONENTS[component]
    mesh = read_legacy_vtk_triangles(_mesh_path(component, "shadow"))
    _check_size(component, "shadow", len(mesh["cells"]), spec["n_shadow_triangles"])
    shadow = Shadow(name=f"{component}_shadow")
    shadow.set_nodes(mesh["nodes"])
    shadow.set_triangles(mesh["cells"])
    return shadow


def _check_size(component: str, role: str, got: int, expected: int) -> None:
    if got != expected:
        raise ValueError(f"{component} {role}: {got} triangles, expected {expected} "
                         f"(the mesh in the SMITER study). Wrong file?")


# ---------------------------------------------------------------------------
#  Driver
# ---------------------------------------------------------------------------
def apply_wetted_criterion(target: Target) -> None:
    """Replace riptrace's wetted mask by ``WETTED_CRITERION``, in place.

    Must run between ``compute_wetted_area`` and ``compute_power_deposition``: the latter
    multiplies drsep, angle and Q by the mask, so a mask changed afterwards would leave
    zeroed geometry on the cells it newly admits.
    """
    if WETTED_CRITERION == "code":
        return
    if not WETTED_CRITERION.startswith("conn:"):
        raise ValueError(f"ITER_ICRH_WETTED must be 'code' or 'conn:<metres>', "
                         f"got {WETTED_CRITERION!r}")
    threshold = float(WETTED_CRITERION.split(":", 1)[1])
    conn = np.asarray(target.connection_length, dtype=float)
    # Length only. The criterion deliberately does *not* also require term_reason != 1
    # ("the trace did not end on a geometry hit"), which is the natural-looking reading of
    # "unshadowed" and is wrong here.
    #
    # Why: SMARDDA ends a trace at its termination surface, riptrace (in max_length mode)
    # has no such surface and keeps integrating until it hits the wall somewhere else
    # entirely. So a geometry hit at the *end* of a long trace says nothing about whether
    # the target cell is shadowed. Measured per cell against the SMARDDA result on the
    # same mesh (verify_wetted_criterion.py, shift 10 cm, jobs 1335404 / 1335407):
    # riptrace's connection length is a median 1.72x (FWP) / 2.26x (ICRH) SMARDDA's
    # lenpath on the cells SMARDDA loads, and on those cells riptrace's termination reason
    # is 44904/44904 "shadow hit" (FWP) and 12141 shadow hit + 26668 domain exit (ICRH).
    # Adding term_reason != 1 therefore scores, against SMARDDA's loaded mask:
    #   FWP   0 of 44904 loaded cells found, 0.00 % of the power, Jaccard 0.000
    #   ICRH  26668 of 38809 found,         64.76 % of the power, Jaccard 0.676
    # against the length-only criterion at the same threshold:
    #   FWP   41085 of 44904 found,         88.23 % of the power, Jaccard 0.907
    #   ICRH  38734 of 38809 found,         99.83 % of the power, Jaccard 0.958
    wetted = conn > threshold
    before = int(np.asarray(target.wetted).sum())
    target.wetted = wetted.astype(int)
    print(f"[wetted] criterion {WETTED_CRITERION!r}: connection length > {threshold} m "
          f"-> {int(wetted.sum())} cells (riptrace's own mask had {before})", flush=True)


def shift_values() -> Iterator[int]:
    """The five Delta_OMP values of the study, in the order the paper uses them."""
    yield from (0, 4, 6, 8, 10)


def run_case(component: str, shift_cm: int, out_dir: Path | None = None,
             nphi: int = 37) -> RipTraceCase:
    """Trace one component in one shifted equilibrium and write the per-cell maps.

    Writes ``<out_dir>/iter_<component>_shift<shift>cm<component>.vtk`` with
    connection_length_cells, wetted_cells, angle_cells, Psi_cells, drsep_cells and
    Q_cells -- the riptrace counterparts of the SMARDDA fields ``lenpath``, ``psista``,
    ``angle`` and ``drsep`` that calculate_q_perp.py reads.
    """
    if component not in COMPONENTS:
        raise KeyError(f"unknown component {component!r}; have {sorted(COMPONENTS)}")
    case = SHIFT_CASES[shift_cm]
    if component == "icrh_antenna" and shift_cm == 0 and \
            os.environ.get("ITER_ICRH_SHIFT0_AS_IN_STUDY") == "1":
        case = ICRH_SHIFT0_AS_IN_STUDY

    spec = COMPONENTS[component]
    out_dir = Path(out_dir or os.environ.get(
        "RIPTRACE_OUT_DIR", MESH_DIR.parent / "out" / f"{component}_shift{shift_cm}cm"))
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== {component}: {spec['label']} ===", flush=True)
    print(f"=== Delta_OMP = {shift_cm} cm "
          f"(SMARDDA {spec['result_pattern'].format(shift=shift_cm)}) ===", flush=True)
    print(f"[numerics] termination {TERMINATION}, max_points {MAX_POINTS}, "
          f"max_length {MAX_LENGTH} m, h [{H_MIN}, {H_MAX}] m, tol {TOLERANCE}, "
          f"offset {LAUNCH_OFFSET} m, self_skip {SELF_SKIP} m", flush=True)
    print(f"[physics] P_loss {PLOSS:.3g} W, lambda {LAMBDA_MAIN} m, F_split {F_SPLIT} "
          f"(riptrace's in-code exponential profile -- NOT the study's tabulated one; "
          f"use smardda_q_profiles.py for the comparable q_perp)", flush=True)

    field, flux = load_equilibrium(case, nphi=nphi)
    omp_reference(field, case)

    target = load_target(component)
    # Smoke-test knob, as in riptrace's west_study: trace every Nth target triangle.
    # The shadow is untouched, so the maps are real on a sparse subset -- never a result.
    stride = int(os.environ.get("RIPTRACE_TARGET_STRIDE", "1"))
    if stride > 1:
        target.set_triangles(target.triangles[::stride])
        print(f"[smoke] RIPTRACE_TARGET_STRIDE={stride}: "
              f"{len(target.triangles)} target triangles", flush=True)
    shadow = load_shadow(component)
    print(f"target: {len(target.triangles)} triangles, "
          f"shadow: {len(shadow.triangles)} triangles "
          f"({spec['shadow_file']})", flush=True)

    riptrace_case = RipTraceCase(f"iter_{component}_shift{shift_cm}cm",
                                 target, shadow, field, flux,
                                 PLOSS, LAMBDA_MAIN, case_path=str(out_dir))
    riptrace_case.riptrace_num_params = numerical_params(case)

    hpc = riptrace_case.hpc_params = RipTraceHPCParams()
    hpc.backend = os.environ.get("RIPTRACE_BACKEND", "mpi")
    hpc.mode = "inprocess"
    if hpc.backend in ("mpi", "cpu_mpi"):
        hpc.omp_threads = int(os.environ.get("OMP_NUM_THREADS", "4"))
    print(hpc.describe(), flush=True)

    riptrace_case.compute_wetted_area()
    apply_wetted_criterion(target)
    riptrace_case.compute_power_deposition(PLOSS, LAMBDA_MAIN, F_SPLIT,
                                           [case.r_sep_omp, case.z_omp])
    summarise(target, case)
    return riptrace_case


#: riptrace's per-cell termination reason (``FLT_END_*`` in
#: ``riptrace/include/field_line_tracing.h``). Only reason 0 counts as wetted.
CONN_PERCENTILES = (0, 5, 50, 95, 100)

TERM_REASONS = {
    0: "reached OMP plane",
    1: "shadow hit",
    2: "max_length cap",
    3: "domain exit / max_points cap",
}


def triangle_areas(target: Target) -> np.ndarray:
    """Area of every target triangle [m^2]."""
    nodes = np.asarray(target.nodes)
    tris = np.asarray(target.triangles).astype(int)
    v0, v1, v2 = nodes[tris[:, 0]], nodes[tris[:, 1]], nodes[tris[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)


def summarise(target: Target, case: ShiftCase | None = None) -> None:
    """Print the numbers worth reporting after a trace.

    Besides the wetted area this measures the three things that can silently invalidate
    the result, all of them from riptrace's per-cell termination reason:

    * **truncation** -- traces that stopped on a cap (reason 2 or 3) instead of on a
      surface or at the OMP. They are counted as dry, so a large fraction means the
      wetted area and the power are *under*-estimated and the caps must be raised.
    * **self-shadowing** -- shadow hits (reason 1) a few millimetres from the launch
      point. Both shadow meshes contain the target surface itself, so a facet of the
      shadow copy can sit above the 3e-5 m launch offset and stop the trace at once.
    * **inside the separatrix** -- riptrace's ``drsep`` is ``abs(R - R_sep)``, so a cell
      *inside* the last closed flux surface is reported at a large positive dr_sep and
      its heat flux is suppressed instead of being the largest on the target.
    """
    area = triangle_areas(target)
    wetted = np.asarray(target.wetted) > 0
    conn = np.asarray(target.connection_length, dtype=float)
    print(f"[summary] cells {len(area)}, wetted {int(wetted.sum())} "
          f"({100 * wetted.mean():.2f} %)", flush=True)
    print(f"[summary] area {area.sum():.4f} m^2, wetted area {area[wetted].sum():.4f} m^2",
          flush=True)

    term = np.asarray(getattr(target, "term_reason", np.empty(0)), dtype=int)
    if term.size == len(area):
        print("[term] per-cell termination reason (count, % of cells, area):", flush=True)
        for reason in sorted(TERM_REASONS):
            mask = term == reason
            print(f"[term]   {reason} {TERM_REASONS[reason]:30s} {int(mask.sum()):8d}  "
                  f"{100 * mask.mean():6.2f} %  {area[mask].sum():9.4f} m^2", flush=True)
            if mask.any():
                pcts = np.percentile(conn[mask], CONN_PERCENTILES)
                body = " ".join(f"p{p}={v:.3f}" for p, v in zip(CONN_PERCENTILES, pcts))
                print(f"[term]     connection length [m]: {body}", flush=True)
        # The quantity that decides agreement with SMARDDA, whose loaded cells all have
        # lenpath between 7.9 and 18 m (mm in the file; see smardda_reference.py).
        for limit in (1.0, 5.0, 8.0, 16.0):
            long_lines = conn > limit
            print(f"[conn] cells with connection length > {limit:5.1f} m: "
                  f"{int(long_lines.sum()):8d} ({100 * long_lines.mean():6.2f} %), "
                  f"{area[long_lines].sum():9.4f} m^2", flush=True)
        truncated = (term == 2) | (term == 3)
        fate = "DRY" if TERMINATION == "omp_plane" else "wetted iff length > 10 m"
        print(f"[term] stopped on a cap or the domain edge: {int(truncated.sum())} cells "
              f"({100 * truncated.mean():.2f} %), {area[truncated].sum():.4f} m^2 -- "
              f"counted as {fate} in termination mode {TERMINATION!r}", flush=True)
        if truncated.any():
            print(f"[term]   their connection length: min {conn[truncated].min():.2f} m, "
                  f"median {np.median(conn[truncated]):.2f} m, "
                  f"max {conn[truncated].max():.2f} m "
                  f"(caps: max_length {MAX_LENGTH} m, max_points {MAX_POINTS})", flush=True)
        # Self-shadowing: a hit within a few launch offsets / integrator steps.
        hit = term == 1
        for limit in (1e-3, 1e-2, 5e-2):
            near = hit & (conn < limit)
            print(f"[self] shadow hits with connection length < {limit * 1e3:5.1f} mm: "
                  f"{int(near.sum())} cells ({100 * near.mean():.2f} % of all cells, "
                  f"{100 * near.sum() / max(int(hit.sum()), 1):.2f} % of shadow hits)",
                  flush=True)
    else:
        print("[term] no per-cell termination reason from this riptrace build; "
              "truncation and self-shadowing cannot be measured", flush=True)

    if wetted.any():
        print(f"[summary] connection length on wetted cells: min {conn[wetted].min():.3f} m, "
              f"median {np.median(conn[wetted]):.3f} m, max {conn[wetted].max():.3f} m",
              flush=True)
        drsep = np.asarray(target.drsep, dtype=float)[wetted]
        print(f"[summary] dr_sep on wetted cells: {drsep.min() * 1e3:.3f} .. "
              f"{drsep.max() * 1e3:.3f} mm", flush=True)
        angle = np.asarray(target.angle, dtype=float)[wetted]
        print(f"[summary] |angle| on wetted cells: {np.abs(angle).min():.4f} .. "
              f"{np.abs(angle).max():.4f} deg", flush=True)
        if case is not None:
            # psi rises outwards here (negative on axis), so psi < psi_bdry is inside the
            # last closed flux surface. abs() in riptrace's drsep hides those cells.
            psi = np.asarray(target.psi, dtype=float)[wetted]
            inside = psi < case.psi_bdry
            print(f"[summary] wetted cells inside the separatrix (psi < "
                  f"{case.psi_bdry:.6f}): {int(inside.sum())} "
                  f"({100 * inside.mean():.2f} % of wetted); riptrace's drsep is "
                  f"abs(R - R_sep), so these get a positive dr_sep", flush=True)
