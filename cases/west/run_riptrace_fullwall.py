"""Re-trace WEST components against the full first wall, in the limiter equilibrium.

riptrace's ``studies/common/west_study.py`` shadows every target against only four
components (baffle, lower/upper divertor, ICRH Q6A bumpers) and takes psi_LCFS as the largest
psi any of those four reaches. The antenna is one of them, so it sits on the LCFS by
construction and takes 18.8 MW/m^2, and the power balance closes to only 13 % of the 1 MW put
into the SOL -- the rest lands on surfaces that are not in the mesh set.

This driver adds the WEST first wall CAD in ``cases/west/data`` (put there by the user) as
shadowing geometry and as the set that determines the LCFS. It does not modify the riptrace
repository, which is read-only here: it extends ``west_study``'s module tables in place.

    python run_riptrace_fullwall.py --target icrh_q6a [--stride 400]

Two things to know about the component choice:

* The CAD meshes of the divertors, the baffle and the C3 antenna are *not* put in the shadow.
  They are finer re-meshes of the same surfaces as the targets, so they would sit within the
  3e-5 m launch offset of the target triangles and shadow every trace at its first step. The
  targets keep shadowing themselves with their own mesh, as riptrace's convention requires.
* They *are* used for the LCFS, where near-coincidence is harmless. The CAD lower divertor
  reaches slightly deeper than its front-surface mesh, which moves psi_LCFS in by 4.2 mm at
  the outboard midplane.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, "/home/ITER/brankm/work/riptrace/studies/common")
sys.path.insert(0, "/home/ITER/brankm/work/riptrace")

import west_study  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
LCFS_CACHE = Path("/scratch/users/brankm/irflow_west/limiter_lcfs_plasma_facing.json")
OUT_ROOT = Path("/scratch/users/brankm/irflow_west/fov_campaign")

# WEST first wall CAD, key -> (file stem, label). These are added to west_study.COMPONENTS.
WALL_CAD = {
    "icrf_a1w": ("hcs_9000_01_01_icrf_a1w_simp", "ICRF antenna A1W (phi 31-49 deg)"),
    "icrf_a2w": ("hcs_9000_01_02_icrf_a2w_simp", "ICRF antenna A2W (phi 91-109 deg)"),
    "icrf_a3w": ("hcs_9000_01_03_icrf_a3w_simp", "ICRF antenna A3W (phi -169..-151 deg)"),
    "c3_antenna": ("hcs_9500_01_01_c3_antenna_simp", "C3 antenna (phi -50..-31 deg)"),
    "c4_antenna": ("hcs_9500_01_02_c4_antenna_simp", "C4 antenna (phi -30..-10 deg)"),
    "hfs_protection": ("hfs_protection_simp_complet", "High field side protection"),
    "inner_bumpers": ("inner_bumpers_simp", "Inner bumper limiter, full 360 deg"),
    "lfs_protection": ("lfs_protection_simp_complet", "Low field side protection"),
    "outer_bumpers": ("ivp_3206_outer_bumpers1", "Outer bumpers (one sector)"),
    "ripple_junction": ("ivp_3204_protect_ripple_jonction_complet", "Ripple junction protection"),
    "lower_panel": ("ivp_3207_lower_protection_panel", "Lower protection panel"),
    "vacuum_vessel": ("vvc_vacuum_vessel_simp", "Vacuum vessel"),
    "cad_dvt_low": ("dvt_3103_01_lower_div_sector_C", "Lower divertor sector C (full CAD)"),
    "cad_dvt_up": ("dvt_3103_02_upper_div_sector_C_complet", "Upper divertor sector C (full CAD)"),
    "cad_baffle": ("dvt_3104_baffle_targets_complet", "Baffle targets (full CAD)"),
}

# Full CAD bodies of surfaces whose plasma-facing front is already a target. They are left out
# of the shadow (they sit within riptrace's 3e-5 m launch offset of the target triangles and
# would shadow every trace at its first step) and out of the LCFS set: their psi maximum lies
# about 11 mm behind the front surface, i.e. on a tile side or back face the plasma cannot see.
HIDDEN_BODIES = ("cad_dvt_low", "cad_dvt_up", "cad_baffle")

# Everything the camera sees, traced as a target. The ICRH Q6A bumper mesh is deliberately not
# used: it is the same surface as the C3 antenna CAD, which covers the whole antenna front
# (6.0 % of the image against Q6A's 1.5 %) and belongs to the same CAD set as the rest.
TARGETS = (
    "dvt_low_sect", "dvt_up_sect", "dvt_baffle",     # front surfaces, as in the riptrace study
    "c3_antenna", "c4_antenna", "icrf_a1w",          # antennas in view
    "lfs_protection", "hfs_protection", "inner_bumpers", "lower_panel",
    "ripple_junction", "vacuum_vessel",
)


# The divertor and baffle targets keep the front-surface meshes of the riptrace study: they
# are the plasma-facing surfaces, and the matching CAD bodies are in HIDDEN_BODIES.
FRONT_SURFACE_TARGETS = ("dvt_low_sect", "dvt_up_sect", "dvt_baffle")


def wall_keys() -> list[str]:
    """CAD components used for shadowing and for the LCFS."""
    return [key for key in WALL_CAD if key not in HIDDEN_BODIES]


def register_wall_components() -> None:
    """Add the CAD meshes to west_study.COMPONENTS and widen the shadow set."""
    for key, (stem, label) in WALL_CAD.items():
        path = DATA / f"{stem}.vtk"
        if not path.is_file():
            raise FileNotFoundError(f"{key}: {path} not found")
        west_study.COMPONENTS[key] = dict(label=label, kind="vtk", path=path)

    west_study.SHADOW_COMPONENTS = FRONT_SURFACE_TARGETS + tuple(wall_keys())


# Antennas that can be retracted radially. In the diverted SN5358 shot the real antennas were
# pulled back, but the CAD sits at its deployed position, about 50 mm *inside* the separatrix
# (dr_sep -47.5 mm for Q6A). That is geometrically inconsistent with a diverted equilibrium --
# a surface inside the separatrix would limit the plasma -- and gives an unusable 63 MW/m^2.
# Retracting them puts the bumpers in the SOL where they belong.
RETRACTABLE = ("c3_antenna", "c4_antenna")


def patch_retraction(retract: float) -> None:
    """Move the antennas radially outwards by ``retract`` metres, everywhere they are read."""
    if not retract:
        return
    original = west_study.read_component

    def read_component(key: str) -> dict:
        mesh = original(key)
        if key not in RETRACTABLE:
            return mesh
        nodes = np.array(mesh["nodes"], dtype=float)
        radius = np.hypot(nodes[:, 0], nodes[:, 1])
        scale = (radius + retract) / radius
        nodes[:, 0] *= scale
        nodes[:, 1] *= scale
        print(f"[retract] {key}: R {radius.min():.4f}..{radius.max():.4f} -> "
              f"{radius.min() + retract:.4f}..{radius.max() + retract:.4f} m", flush=True)
        return {"nodes": nodes, "cells": mesh["cells"]}

    west_study.read_component = read_component


def read_points(path: Path) -> np.ndarray:
    """Points (N, 3) [m] of a legacy ASCII VTK, without building the cell table."""
    with path.open() as stream:
        for line in stream:
            if line.startswith("POINTS"):
                n_points = int(line.split()[1])
                break
        return np.fromstring(
            "".join(next(stream) for _ in range(n_points)), sep=" "
        ).reshape(n_points, 3)


def compute_lcfs() -> dict:
    """psi_LCFS and the OMP separatrix radius from every surface, targets and CAD alike."""
    if LCFS_CACHE.is_file():
        cached = json.loads(LCFS_CACHE.read_text())
        print(f"[lcfs] cached: {cached['component']} psi_LCFS {cached['psi_lcfs']:.6f}, "
              f"R_omp {cached['r_sep']:.5f} m", flush=True)
        return cached

    _mf, _mx, info = west_study._load_west_limiter()
    z_1d, r_1d, psi = info["_psi_rz"]
    interp = RegularGridInterpolator((z_1d, r_1d), psi, bounds_error=False, fill_value=-np.inf)

    best = None
    for key in list(FRONT_SURFACE_TARGETS) + wall_keys():
        if key in WALL_CAD:
            nodes = read_points(DATA / f"{WALL_CAD[key][0]}.vtk")
        else:
            nodes = west_study.read_component(key)["nodes"]
        r = np.hypot(nodes[:, 0], nodes[:, 1])
        psi_at = interp(np.column_stack([nodes[:, 2], r]))
        j = int(np.argmax(psi_at))
        print(f"[lcfs] {key:16s} psi_max {psi_at[j]:.6f} at R = {r[j]:.4f} m", flush=True)
        if best is None or psi_at[j] > best[1]:
            best = (key, float(psi_at[j]), float(r[j]))

    iz = int(np.argmin(np.abs(z_1d)))
    outboard = r_1d > info["rmaxis"]
    r_sep = float(np.interp(-best[1], -psi[iz, outboard], r_1d[outboard]))
    result = dict(component=best[0], psi_lcfs=best[1], r_sep=r_sep)
    print(f"[lcfs] limiting surface {best[0]}: psi_LCFS {best[1]:.6f}, R_omp {r_sep:.5f} m",
          flush=True)

    LCFS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    LCFS_CACHE.write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument("--equilibrium", choices=("west_limiter", "sn5358"),
                        default="west_limiter")
    parser.add_argument("--retract", type=float, default=0.0,
                        help="move the antennas radially outwards by this many mm")
    parser.add_argument("--stride", type=int, default=1,
                        help="trace only every Nth target triangle (smoke test)")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    register_wall_components()
    patch_retraction(args.retract / 1000.0)

    if args.equilibrium == "west_limiter":
        # run_study calls limiter_contact(info) with its own default component list, bound
        # when the module was imported; replace it with the plasma-facing answer. SN5358 is
        # diverted, so its Pt_omp comes from the equilibrium and limiter_contact is not used.
        lcfs = compute_lcfs()
        west_study.limiter_contact = lambda info, components=None: lcfs

    os.environ["RIPTRACE_EQUILIBRIUM"] = args.equilibrium
    if args.stride > 1:
        os.environ["RIPTRACE_TARGET_STRIDE"] = str(args.stride)
    suffix = f"_retract{args.retract:g}mm" if args.retract else ""
    out_dir = args.out_dir or str(OUT_ROOT.parent / f"{args.equilibrium}{suffix}" / args.target)

    west_study.run_study(args.target, equilibrium=args.equilibrium, out_dir=out_dir)


if __name__ == "__main__":
    main()
