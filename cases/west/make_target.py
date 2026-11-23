"""Merge the WEST field line tracing results of one equilibrium into a single heat flux mesh.

The riptrace studies in ``/home/ITER/brankm/work/riptrace/studies`` trace every component on
its own (each shadowed against all four components merged). An IR camera sees several of them
at once, so the thermal and optical steps need them as a single surface. This script
concatenates the per-component maps into one ``.vtp`` with the cell array ``heat_flux``
[W/m^2] that irflow reads by default.

The heat flux profile follows the riptrace README: the Eich profile for the diverted SN5358
shot, the plain exponential one for the WEST_limiter equilibrium, where the Eich form is the
wrong model (its S is the X-point divertor broadening).

The ICRH Q6A bumpers are only in the limiter set. In SN5358 the antennas were retracted
(dr_sep down to -47.5 mm), so their 63.7 MW/m^2 peak there is not a usable number.

    python make_target.py --equilibrium west_limiter

Run it once per equilibrium; it reads 100 to 160 MB of ASCII VTK and takes a few minutes.
"""

import argparse
from pathlib import Path

import numpy as np

# merge_surfaces only concatenates nodes and triangles; it has nothing OpenFOAM-specific.
from irflow.backends.tm.openfoam.polymesh import merge_surfaces
from irflow.backends.tm.simple1d import triangle_areas
from irflow.data import HeatFluxField
from irflow.io.vtk import load_heat_flux, to_polydata

STUDY_DIR = Path("/home/ITER/brankm/work/riptrace/studies/results")
# Re-traced against the full WEST first wall by run_riptrace_fullwall.py; one directory per
# target instead of one flat results folder.
FULLWALL_DIR = Path("/scratch/users/brankm/irflow_west/fullwall")
HEAT_FLUX_ARRAY = "Q_cells"  # riptrace's name for the heat flux [W/m^2]
DIVERTOR = ["dvt_baffle", "dvt_low_sect", "dvt_up_sect"]

# equilibrium -> (file prefix, profile suffix, components, per-component directory or None)
EQUILIBRIA = {
    "sn5358": ("riptrace_west_", "_eich.vtk", DIVERTOR, None),
    "west_limiter": ("riptrace_west_limiter_", ".vtk", DIVERTOR + ["icrh_q6a"], None),
    "west_limiter_fullwall": (
        "riptrace_west_limiter_", ".vtk", DIVERTOR + ["icrh_q6a"], FULLWALL_DIR),
    # Everything in the camera's field of view that the SOL model puts power on. The other
    # seven components in view sit 86-173 mm outside the LCFS, where exp(-dr/lambda_q) is
    # below 1e-9, so they stay at the coolant temperature and are scene geometry instead.
    "west_limiter_fov": (
        "riptrace_west_limiter_", ".vtk",
        DIVERTOR + ["c3_antenna", "c4_antenna"],
        Path("/scratch/users/brankm/irflow_west/fov_campaign")),
    # The diverted shot with the antennas retracted 60 mm to their physical position: the
    # lower divertor carries the strike point and the antenna bumpers take a modest load,
    # which is the qualitative picture of the experimental IR image.
    "sn5358_retracted": (
        "riptrace_west_", "_eich.vtk",
        DIVERTOR + ["c3_antenna", "c4_antenna"],
        Path("/scratch/users/brankm/irflow_west/sn5358_retract60mm")),
}

# Written to scratch, not into the repository: the home filesystem is nearly full.
OUTPUT_DIR = Path("/scratch/users/brankm/irflow_west")


# The riptrace studies deposit 1 MW into the SOL, and riptrace's power deposition is linear
# in that number, so another SOL power is an exact rescaling of the merged map -- no retrace.
STUDY_PLOSS_MW = 1.0


def target_file(equilibrium: str, ploss_mw: float = STUDY_PLOSS_MW) -> Path:
    """Path of the merged heat flux file of ``equilibrium`` for ``ploss_mw`` into the SOL."""
    if ploss_mw == STUDY_PLOSS_MW:
        return OUTPUT_DIR / f"{equilibrium}_heat_flux.vtp"
    return OUTPUT_DIR / f"{equilibrium}_P{ploss_mw:g}MW_heat_flux.vtp"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equilibrium", choices=sorted(EQUILIBRIA), default="west_limiter")
    parser.add_argument("--ploss", type=float, default=STUDY_PLOSS_MW,
                        help="SOL power [MW]; the map is rescaled from the study's 1 MW")
    args = parser.parse_args()
    prefix, suffix, components, per_target_dir = EQUILIBRIA[args.equilibrium]

    fields = []
    for component in components:
        directory = STUDY_DIR if per_target_dir is None else per_target_dir / component
        path = directory / f"{prefix}{component}{suffix}"
        field = load_heat_flux(path, array_name=HEAT_FLUX_ARRAY)
        power = float(np.sum(field.heat_flux * triangle_areas(field.mesh)))
        print(
            f"{component:14s} {field.mesh.n_cells:7d} triangles, "
            f"peak {field.heat_flux.max() / 1e6:8.4f} MW/m^2, power {power / 1e3:8.2f} kW"
        )
        fields.append(field)

    scale = args.ploss / STUDY_PLOSS_MW
    merged = HeatFluxField(
        mesh=merge_surfaces([field.mesh for field in fields]),
        heat_flux=scale * np.concatenate([field.heat_flux for field in fields]),
    )
    if scale != 1.0:
        print(f"\nrescaled to {args.ploss} MW into the SOL (factor {scale:g})")
    total_power = float(np.sum(merged.heat_flux * triangle_areas(merged.mesh)))

    output = target_file(args.equilibrium, args.ploss)
    output.parent.mkdir(parents=True, exist_ok=True)
    polydata = to_polydata(merged.mesh)
    polydata.cell_data["heat_flux"] = merged.heat_flux
    polydata.save(output)

    print(
        f"\n{args.equilibrium}: wrote {merged.mesh.n_cells} triangles "
        f"({merged.mesh.n_nodes} nodes), total power {total_power / 1e3:.2f} kW, to {output}"
    )


if __name__ == "__main__":
    main()
