#!/usr/bin/env python3
"""Check the riptrace equilibrium of each shift against the SMARDDA geoq.log numbers.

No field-line tracing and no mesh is involved, so this is cheap and is the first thing to
run on a new machine. For every Delta_OMP it builds the equilibrium the way
``iter_icrh_study.load_equilibrium`` does and prints, at the OMP separatrix point that
SMARDDA reports:

* psi, against SMARDDA's ``SMITER-GEOQ psibdry``;
* |B_pol| and |B| against ``SMITER-GEOQ bpbdry`` and ``btotbdry`` -- the same five pairs
  that calculate_q_perp.py hard-codes as ``Bm`` and ``Btot``;
* the R at which psi equals SMARDDA's psi_bdry along the OMP line, against
  ``SMITER-GEOQ rbdry`` (``Rsep1OMPs`` in calculate_q_perp.py).

A disagreement here propagates straight into dr_sep and therefore into every heat flux,
so it has to be understood before any trace is run. One is expected: SMITER applies an
"override for ITER" to psi (its log reports a raw central psi of -11.602480 where the
EQDSK's SIMAG is -13.835481), and the logged B_phi is not proportional to 1/R across the
four shifted cases, which F(psi)/R cannot reproduce.

    python3 -s verify_equilibrium.py
"""

from __future__ import annotations

import argparse

import numpy as np
from iter_icrh_study import SHIFT_CASES, load_equilibrium, shift_values


def r_of_psi_on_omp(flux, case, n_samples: int = 20000) -> float:
    """R where psi equals SMARDDA's psi_bdry on the OMP line, searching outward."""
    r_line = np.linspace(case.r_axis, float(np.max(flux.r_1d)), n_samples)
    z_line = np.full_like(r_line, case.z_omp)
    phi_line = np.zeros_like(r_line)
    psi_line = np.asarray(flux.interp_psi_3d((phi_line, z_line, r_line)), dtype=float)
    order = np.argsort(psi_line)
    return float(np.interp(case.psi_bdry, psi_line[order], r_line[order]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nphi", type=int, default=5,
                        help="toroidal samples; the field is axisymmetric, so few suffice")
    args = parser.parse_args()

    print(f"{'shift':>6} {'psi(R_sep) riptrace':>21} {'psi SMARDDA':>13} "
          f"{'R(psi_bdry)':>12} {'R_sep SMARDDA':>14} "
          f"{'Bpol rt':>9} {'Bpol SM':>9} {'Btot rt':>9} {'Btot SM':>9}")
    for shift in shift_values():
        case = SHIFT_CASES[shift]
        field, flux = load_equilibrium(case, nphi=args.nphi)
        psi = float(flux.interp_psi_3d((0.0, case.z_omp, case.r_sep_omp)))
        r_found = r_of_psi_on_omp(flux, case)
        br = float(field.interp_br_3d((0.0, case.z_omp, case.r_sep_omp)))
        bz = float(field.interp_bz_3d((0.0, case.z_omp, case.r_sep_omp)))
        bphi = float(field.interp_bphi_3d((0.0, case.z_omp, case.r_sep_omp)))
        bpol = float(np.hypot(br, bz))
        btot = float(np.sqrt(br * br + bz * bz + bphi * bphi))
        print(f"{shift:>4} cm {psi:>21.6f} {case.psi_bdry:>13.6f} "
              f"{r_found:>12.6f} {case.r_sep_omp:>14.6f} "
              f"{bpol:>9.5f} {case.bpol_omp:>9.5f} {btot:>9.5f} {case.btot_omp:>9.5f}")


if __name__ == "__main__":
    main()
