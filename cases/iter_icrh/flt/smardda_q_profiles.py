#!/usr/bin/env python3
"""Turn a riptrace FLT map into the q_perp maps of the JNME 2021 ICRH antenna paper.

The SMARDDA runs did not produce the heat flux that the paper shows. They produced the
geometry fields only -- psi, incidence angle, connection length and dr_sep -- and
``~/smiter/study/icrh_antenna/flt_results/calculate_q_perp.py`` then appended five cell
arrays to each result file:

    q_elm_profile_parallel   q_par of the ELM filament model at dr_sep        [W/m^2]
    q_elm_profile_perp       the same, projected onto the surface             [W/m^2]
    q_ss_profile_parallel    q_par of the inter-ELM (stationary) profile      [W/m^2]
    q_ss_profile_perp        the same, projected                              [W/m^2]
    q_ss_and_elm_perp        (q_elm_perp + q_ss_perp) / 1e6                   [MW/m^2]

with, per triangle,

    q_perp = (dr_sep + R_sep_OMP) / R_triangle * |sin(angle)| * q_par(dr_sep)

where dr_sep and R are in millimetres and ``angle`` is the field-to-surface angle in
degrees. This module applies exactly that to a riptrace result, so the two codes are
compared on the same quantity.

Units differ between the codes: riptrace writes ``drsep_cells`` in metres and the mesh in
metres, SMARDDA wrote both in millimetres. The conversion is done here.

The ELM model itself is not reimplemented -- ``ELM_loss.py`` is imported from the SMARDDA
study directory (``ITER_ICRH_SMARDDA_DIR``), with the parameters calculate_q_perp.py
uses. The inter-ELM profile is a two-exponential formula and is written out in full.

    python3 smardda_q_profiles.py RESULT.vtk --shift 4 [--out RESULT_q.vtk]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
from iter_icrh_study import SHIFT_CASES, SMARDDA_DATA, SMARDDA_DIR
from scipy.interpolate import interp1d

# ---------------------------------------------------------------------------
#  Parameters, verbatim from calculate_q_perp.py / plot_q_profiles.py
# ---------------------------------------------------------------------------
# ELM filament model
F_ELM = 33.0          # ELM frequency [Hz]
W_ELM0 = 0.6          # energy lost per ELM [MJ]
N_FIL = 10            # number of ELM filaments
POLO_WIDTH = 0.6      # poloidal width of a filament [m]
AVE_FAC = 1.7         # averaging factor
A_ION = 2.5           # 2.5 for a DT plasma
N0 = 0.375            # filament peak density at R = R_sep [1e20 m^-3]
TE0 = 2500.0          # filament peak electron temperature at R = R_sep [eV]
TI0 = TE0             # filament peak ion temperature [eV]
V_ELM = 500.0         # radial propagation speed [m/s]
E_TOT = 0.6e6         # total energy released per ELM, dW_ELM [J]
SIGMA_R = 3e-2        # filament radial width [m]
SIGMA_Z = 0.45        # filament vertical height [m]
RG2F = 2.0            # gap-to-filament ratio
LAMBDA_W = 0.0213     # radial e-folding length of the ELM energy [m]

# Inter-ELM (stationary) profile
P_SOL_MW = 100.0      # full SOL power [MW]
LAMBDA_NEAR = 0.005   # near-SOL decay length [m]
LAMBDA_FAR = 0.17     # far-SOL decay length [m]
R_BREAK = 0.025       # break point measured from the first separatrix [m]
R_SS = np.linspace(0.0, 0.4, 500)   # radial grid of the stationary profile [m]


def _load_elm_loss_module():
    """Import ELM_loss.py from the SMARDDA study directory.

    It is the user's own code and is left where it is rather than copied into the repo;
    the directory is configurable through ITER_ICRH_SMARDDA_DIR.
    """
    path = SMARDDA_DIR / "ELM_loss.py"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. It holds the ELM filament model of the JNME 2021 paper; "
            f"point ITER_ICRH_SMARDDA_DIR at the flt_results directory.")
    spec = importlib.util.spec_from_file_location("elm_loss_smardda", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def steady_profile(shift_cm: int) -> interp1d:
    """Inter-ELM parallel heat flux q_par(dr_sep [mm]) -> [W/m^2].

    The formula of calculate_q_perp.py: a near-SOL exponential inside ``R_BREAK`` and a
    far-SOL one outside, continuous at the break point, scaled by B_tot / B_pol at the
    OMP separatrix (the field-line pitch) and by 1 / (2 pi R_sep lambda_near).
    """
    case = SHIFT_CASES[shift_cm]
    pre = (0.5 * P_SOL_MW * case.btot_omp
           / (2 * np.pi * case.r_sep_omp * case.bpol_omp * LAMBDA_NEAR))
    near = pre * np.exp(-R_SS / LAMBDA_NEAR)
    far = pre * np.exp(-R_SS / LAMBDA_FAR + R_BREAK / LAMBDA_FAR - R_BREAK / LAMBDA_NEAR)
    q_mw = np.where(R_SS < R_BREAK, near, far)
    return interp1d(R_SS * 1e3, q_mw * 1e6)


def elm_profile(shift_cm: int) -> interp1d:
    """ELM parallel heat flux q_par(dr_sep [mm]) -> [W/m^2], from the filament model."""
    case = SHIFT_CASES[shift_cm]
    elm_loss_module = _load_elm_loss_module()
    lcon_data = np.loadtxt(SMARDDA_DATA / case.lconn_file)
    r_out = lcon_data[:, 0]
    l_mean = lcon_data[:, 1]

    model = elm_loss_module.ELM_loss(V_ELM, N0, TE0, TI0, A_ION, F_ELM, N_FIL,
                                     POLO_WIDTH, AVE_FAC, lcon_data, r_out)
    _n, _te, _ti, _ee, _ei, w_fil, t_out, _m = model.ELM_loss_profile(
        V_ELM, N0, TE0, TI0, r_out, lcon_data, l_mean)
    data = model.calculate_ELM_profile(w_fil, r_out, lcon_data, W_ELM0, F_ELM, N_FIL,
                                       POLO_WIDTH, AVE_FAC, t_out, V_ELM, E_TOT,
                                       SIGMA_R, SIGMA_Z, LAMBDA_W)
    return interp1d(data[0] * 1e3, data[1] * 1e6, kind="linear")


#: Cell arrays carried over from the riptrace result into the q file.
CARRIED_ARRAYS = ("angle_cells", "drsep_cells", "wetted_cells",
                  "connection_length_cells", "Psi_cells", "term_reason_cells")


def read_riptrace_result(path: Path) -> dict[str, np.ndarray]:
    """Mesh plus the cell arrays this post-processing needs, from a riptrace VTK.

    ``io_utils.read_vtk`` parses line by line into Python lists, which costs minutes and
    gigabytes on the full targets (584 262 cells x 18 arrays), so the streaming reader of
    ``compare_to_smardda`` is used instead. ``term_reason_cells`` is optional: older
    riptrace builds do not write it.
    """
    from compare_to_smardda import read_mesh_and_cell_arrays

    required = {"angle_cells", "drsep_cells", "wetted_cells"}
    try:
        data = read_mesh_and_cell_arrays(path, set(CARRIED_ARRAYS))
    except KeyError:
        data = read_mesh_and_cell_arrays(path, required)
    missing = required - set(data)
    if missing:
        raise KeyError(f"{path}: cell arrays {sorted(missing)} missing; "
                       f"is this a riptrace save_flt_results_to_vtk output?")
    return data


def q_perp(result: dict[str, np.ndarray], shift_cm: int) -> dict[str, np.ndarray]:
    """Apply calculate_q_perp.py's projection to a riptrace result.

    riptrace units are metres; SMARDDA's were millimetres, so dr_sep and the triangle
    radius are converted before the (dr_sep + R_sep) / R factor is formed.
    """
    case = SHIFT_CASES[shift_cm]
    nodes_mm = result["nodes"] * 1e3
    tris = result["cells"].astype(int)
    radius = np.hypot(nodes_mm[:, 0], nodes_mm[:, 1])
    mean_r = (radius[tris[:, 0]] + radius[tris[:, 1]] + radius[tris[:, 2]]) / 3.0

    drsep_mm = result["drsep_cells"] * 1e3
    angle_deg = result["angle_cells"]
    geometry = (drsep_mm + case.r_sep_omp * 1e3) / mean_r * np.abs(
        np.sin(np.deg2rad(angle_deg)))

    q_elm_par = elm_profile(shift_cm)(drsep_mm)
    q_ss_par = steady_profile(shift_cm)(drsep_mm)
    return {
        "q_elm_profile_parallel": q_elm_par,
        "q_elm_profile_perp": geometry * q_elm_par,
        "q_ss_profile_parallel": q_ss_par,
        "q_ss_profile_perp": geometry * q_ss_par,
        "q_ss_and_elm_perp": (geometry * q_elm_par + geometry * q_ss_par) / 1e6,
    }


def write_q_vtk(path: Path, result: dict[str, np.ndarray],
                profiles: dict[str, np.ndarray]) -> None:
    """Write the mesh, the carried geometry arrays and the q arrays as legacy ASCII VTK.

    The same layout ``extract_smiter_meshes.write_legacy_vtk`` produces, so
    ``compare_to_smardda`` and riptrace's own reader can read it back.
    """
    nodes = result["nodes"]
    cells = result["cells"]
    arrays = {name: result[name] for name in CARRIED_ARRAYS if name in result}
    arrays.update(profiles)
    block = np.column_stack([np.full(len(cells), 3, dtype=np.int64), cells])
    with path.open("w") as out:
        out.write("# vtk DataFile Version 3.0\n")
        out.write("riptrace FLT result with the SMARDDA study q profiles\n")
        out.write("ASCII\nDATASET UNSTRUCTURED_GRID\n")
        out.write(f"POINTS {len(nodes)} double\n")
        np.savetxt(out, nodes, fmt="%.9g")
        out.write(f"CELLS {len(cells)} {4 * len(cells)}\n")
        np.savetxt(out, block, fmt="%d")
        out.write(f"CELL_TYPES {len(cells)}\n")
        out.write("5\n" * len(cells))
        out.write(f"CELL_DATA {len(cells)}\n")
        for name, values in arrays.items():
            out.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n")
            np.savetxt(out, np.asarray(values, dtype=float), fmt="%.7g")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("result", type=Path, help="riptrace FLT result VTK")
    parser.add_argument("--shift", type=int, required=True, choices=sorted(SHIFT_CASES),
                        help="equilibrium shift of that result, in cm")
    parser.add_argument("--out", type=Path, default=None,
                        help="output VTK (default: <result stem>_q.vtk next to it)")
    args = parser.parse_args()

    result = read_riptrace_result(args.result)
    profiles = q_perp(result, args.shift)
    for name, values in profiles.items():
        finite = values[np.isfinite(values)]
        print(f"[q] {name:24s} min {finite.min():.6g}, max {finite.max():.6g}")

    out = args.out or args.result.with_name(args.result.stem + "_q.vtk")
    write_q_vtk(out, result, profiles)
    print(f"[q] wrote {out}")


if __name__ == "__main__":
    main()
