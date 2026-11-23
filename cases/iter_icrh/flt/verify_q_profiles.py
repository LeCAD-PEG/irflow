#!/usr/bin/env python3
"""Check ``smardda_q_profiles.py`` against the profiles SMARDDA's own result file carries.

``calculate_q_perp.py`` stored both the parallel heat flux it evaluated
(``q_elm_profile_parallel``, ``q_ss_profile_parallel``) and the ``drsep`` it evaluated it
at, per cell. Re-evaluating this module's ``elm_profile`` and ``steady_profile`` at the
same drsep therefore tests the profile reimplementation on its own, with no field line
tracing involved: any disagreement here is a profile bug, not a geometry difference.

The projection is checked the same way: ``q_*_profile_perp`` must equal
``(drsep + R_sep) / R * |sin(angle)| * q_*_profile_parallel`` cell by cell.

    python3 verify_q_profiles.py --component icrh_antenna --shift 10
"""

from __future__ import annotations

import argparse

import numpy as np
from compare_to_smardda import read_mesh_and_cell_arrays
from iter_icrh_study import COMPONENTS, SHIFT_CASES, SMARDDA_RESULTS
from smardda_q_profiles import elm_profile, steady_profile

TOLERANCE_PCT = 1.0      # pass mark for the profile reimplementation


def relative_error(mine: np.ndarray, theirs: np.ndarray) -> np.ndarray:
    """Relative difference where SMARDDA's value is non-zero."""
    good = np.isfinite(mine) & np.isfinite(theirs) & (np.abs(theirs) > 0)
    out = np.full(mine.shape, np.nan)
    out[good] = (mine[good] - theirs[good]) / theirs[good]
    return out


def report(name: str, mine: np.ndarray, theirs: np.ndarray) -> bool:
    """Print the agreement of one array and say whether it passes."""
    err = 100 * np.abs(relative_error(mine, theirs))
    finite = err[np.isfinite(err)]
    if finite.size == 0:
        print(f"[{name}] nothing to compare")
        return False
    worst = float(finite.max())
    print(f"[{name}] {finite.size} cells: median {np.median(finite):.4g} %, "
          f"p99 {np.percentile(finite, 99):.4g} %, max {worst:.4g} %  "
          f"-> {'OK' if worst < TOLERANCE_PCT else 'MISMATCH'}")
    if worst >= TOLERANCE_PCT:
        bad = int(np.nanargmax(err))
        print(f"[{name}]   worst cell {bad}: mine {mine[bad]:.6g}, "
              f"SMARDDA {theirs[bad]:.6g}")
    return worst < TOLERANCE_PCT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--component", required=True, choices=sorted(COMPONENTS))
    parser.add_argument("--shift", type=int, required=True, choices=sorted(SHIFT_CASES))
    args = parser.parse_args()

    case = SHIFT_CASES[args.shift]
    pattern = COMPONENTS[args.component]["result_pattern"]
    path = SMARDDA_RESULTS / pattern.format(shift=args.shift)
    print(f"file   : {path}")
    print(f"R_sep  : {case.r_sep_omp} m, B_pol {case.bpol_omp} T, B_tot {case.btot_omp} T")

    arrays = {"drsep", "angle", "q_elm_profile_parallel", "q_ss_profile_parallel",
              "q_elm_profile_perp", "q_ss_profile_perp", "q_ss_and_elm_perp"}
    data = read_mesh_and_cell_arrays(path, arrays)
    drsep_mm = data["drsep"]
    # Only the loaded cells carry a meaningful profile value.
    loaded = data["q_ss_and_elm_perp"] > 0
    print(f"cells  : {len(drsep_mm)}, loaded {int(loaded.sum())}, "
          f"drsep {drsep_mm[loaded].min():.3f} .. {drsep_mm[loaded].max():.3f} mm")

    ok = True
    mine_ss = steady_profile(args.shift)(drsep_mm[loaded])
    ok &= report("q_ss_profile_parallel ", mine_ss, data["q_ss_profile_parallel"][loaded])
    mine_elm = elm_profile(args.shift)(drsep_mm[loaded])
    ok &= report("q_elm_profile_parallel", mine_elm, data["q_elm_profile_parallel"][loaded])

    # The projection, with SMARDDA's own parallel values so only the geometry factor is
    # under test. SMARDDA worked in millimetres.
    nodes_mm = data["nodes"]
    cells = data["cells"]
    radius = np.hypot(nodes_mm[:, 0], nodes_mm[:, 1])
    mean_r = radius[cells].mean(axis=1)
    geometry = ((drsep_mm + case.r_sep_omp * 1e3) / mean_r
                * np.abs(np.sin(np.deg2rad(data["angle"]))))
    ok &= report("projection (ss)      ",
                 geometry[loaded] * data["q_ss_profile_parallel"][loaded],
                 data["q_ss_profile_perp"][loaded])
    ok &= report("projection (elm)     ",
                 geometry[loaded] * data["q_elm_profile_parallel"][loaded],
                 data["q_elm_profile_perp"][loaded])
    ok &= report("sum (MW/m^2)         ",
                 (geometry[loaded] * (data["q_ss_profile_parallel"][loaded]
                                      + data["q_elm_profile_parallel"][loaded])) / 1e6,
                 data["q_ss_and_elm_perp"][loaded])

    print(f"\n{'all profiles reproduced' if ok else 'PROFILE REIMPLEMENTATION DIFFERS'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
