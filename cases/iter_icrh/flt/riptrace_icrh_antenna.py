#!/usr/bin/env python3
"""ITER ICRH antenna Faraday screen: riptrace field-line tracing for one shift.

Reproduces the SMARDDA case ``icrh_ss_shift<shift>cm`` of
``~/smiter/study/icrh_antenna/flt_results.hdf``, whose result is
``flt_results/results/icrh_elm_shift<shift>cm.vtk``.

    OMP_NUM_THREADS=28 RIPTRACE_BACKEND=mpi python3 -s riptrace_icrh_antenna.py --shift 4

The 0 cm case is the one place where this setup deliberately differs from the study.
``icrh_ss_shift0cm`` there uses the *pulled* EQDSK with ``beq_bdryopt = 12`` and
``beq_rmove = -60``, which is neither the baseline equilibrium nor any of the four
shifted ones, while calculate_q_perp.py applies the baseline profile to its result. By
default the baseline equilibrium is used, i.e. the same definition as
``FWP8_18_ss_shift0cm``. Set ``ITER_ICRH_SHIFT0_AS_IN_STUDY=1`` to reproduce the study's
own settings instead -- see README.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from iter_icrh_study import run_case, shift_values

COMPONENT = "icrh_antenna"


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
