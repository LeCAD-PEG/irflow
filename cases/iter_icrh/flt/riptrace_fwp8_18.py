#!/usr/bin/env python3
"""ITER first wall panels 8-18: riptrace field-line tracing for one equilibrium shift.

Reproduces the SMARDDA case ``FWP8_18_ss_shift<shift>cm`` of
``~/smiter/study/icrh_antenna/flt_results.hdf``, whose result is
``flt_results/results/FWP8_18_elm_shift<shift>cm.vtk``.

    OMP_NUM_THREADS=28 RIPTRACE_BACKEND=mpi python3 -s riptrace_fwp8_18.py --shift 4

``--shift`` accepts 0, 4, 6, 8 or 10 (cm of outward displacement of the first separatrix
at the outer midplane), or ``all`` to run the five in one process. Everything else --
meshes, equilibrium, numerics -- is in ``iter_icrh_study.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from iter_icrh_study import run_case, shift_values

COMPONENT = "fwp8_18"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shift", default="4",
                        help="equilibrium shift in cm: 0, 4, 6, 8, 10 or 'all'")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="output directory (default: $RIPTRACE_OUT_DIR)")
    parser.add_argument("--nphi", type=int, default=37,
                        help="toroidal sampling of the axisymmetric field (memory only)")
    args = parser.parse_args()

    shifts = list(shift_values()) if args.shift == "all" else [int(args.shift)]
    for shift in shifts:
        run_case(COMPONENT, shift, out_dir=args.out_dir, nphi=args.nphi)


if __name__ == "__main__":
    main()
