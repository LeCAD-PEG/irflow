"""Merge the ITER SMARDDA field line tracing results of one plasma shift into one target.

SMARDDA was run on two bodies separately, for five vertical/radial shifts of the separatrix
(0, 4, 6, 8, 10 cm):

- ``FWP8_18_elm_shift<S>cm.vtk``: first wall panels, rows 8 to 18 (584 262 triangles)
- ``icrh_elm_shift<S>cm.vtk``: the ICRH antenna (235 230 triangles)

An IR camera sees both at once, so this script merges them into a single ``.vtp`` surface with
the cell array ``Heat-flux[W/m^2]``, which irflow's *unmodified* gyrohit backend reads
(``irflow.backends.flt.gyrohit.HEAT_FLUX_ARRAY``). The bodies are disjoint (28.5 mm apart at
their closest), so merging is a plain concatenation and the FWP cells keep indices
``0 .. n_fwp - 1``, the ICRH cells the rest; the cell array ``body_id`` (0 = FWP, 1 = ICRH)
records this.

    python make_target.py --shift 0
    python make_target.py --shift 10

Two conversions are applied to the source data and nothing else:

- **Units.** The SMARDDA files are in **millimetres** (R ~ 8300); the points are scaled by
  1e-3. The flux arrays are not scaled by this.
- **The flux array.** ``q_ss_and_elm_perp`` is the only one of the five appended profiles that
  is stored in **MW/m^2** (``calculate_q_perp.py`` divides it by 1e6 before writing, while
  ``q_ss_profile_perp`` and ``q_elm_profile_perp`` are left in W/m^2), so it is multiplied by
  1e6 here. It is the inter-ELM steady load plus the ELM load averaged over the ELM cycle
  (0.6 MJ per ELM at 33 Hz), i.e. a *steady* load, not an instantaneous pulse.

``calculate_q_perp.py`` appends to the VTK files with ``open(file, "a")`` and was evidently run
eight times, so each of the five profile arrays appears **eight times** in every file. The
eight blocks were checked to be byte-identical (md5 ``361943ad...`` for the FWP 0 cm file), and
VTK keeps the last block of a repeated name, so the duplication is harmless.

Corrupted node coordinates
--------------------------
A handful of nodes per file have a mangled **x** coordinate, an artefact of SMARDDA's ASCII
writer: in the 0 cm FWP file node 96423 reads ``7004.0376`` where the other four shift files
all read ``6307.6211`` for the same node (y and z agree to the last digit). A node displaced by
0.7 m is invisible to the thermal model (the affected triangles carry no heat flux) but not to
a ray tracer, where it becomes a long sliver triangle that can occlude the view.

All five shift files describe the **same geometry** -- only the equilibrium moves -- so this
script takes the element-wise **median over the five files** as the node coordinates. For a
node all files agree on, the median is bit-exactly that value; for a node one file gets wrong,
the four correct files outvote it. The alternative, dropping the affected cells, was rejected:
it punches a hole in a panel and makes the meshes of different shifts non-comparable, while the
median repairs the geometry using four independent witnesses. Every repaired node is reported
with its displacement and the number and peak flux of the triangles it touches.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyvista as pv

from irflow.backends.tm.openfoam.polymesh import merge_surfaces
from irflow.backends.tm.simple1d import triangle_areas
from irflow.data import HeatFluxField, SurfaceMesh
from irflow.io.vtk import to_polydata

SOURCE_DIR = Path("/home/ITER/brankm/smiter/study/icrh_antenna/flt_results/results")
#: Written to scratch, never into the repository or the home disk.
OUTPUT_DIR = Path("/scratch/users/brankm/irflow_iter_icrh")

#: Separatrix shifts [cm] that SMARDDA was run for. All five are used for the median vote on
#: the node coordinates, whichever one is asked for.
ALL_SHIFTS = (0, 4, 6, 8, 10)

#: body -> file name stem; the order fixes the cell order of the merged target.
BODIES = {"fwp": "FWP8_18_elm_shift{shift}cm", "icrh": "icrh_elm_shift{shift}cm"}

#: Steady + ELM-cycle-averaged perpendicular heat flux, stored in MW/m^2 (see the module docs).
SOURCE_FLUX_ARRAY = "q_ss_and_elm_perp"
SOURCE_FLUX_TO_SI = 1.0e6  # [MW/m^2] -> [W/m^2]
MM_TO_M = 1.0e-3

#: The array name irflow's gyrohit backend looks for.
HEAT_FLUX_ARRAY = "Heat-flux[W/m^2]"

#: Node coordinates further than this from the median over the shift files count as corrupted
#: [mm]. The files are written with the same format, so sound nodes agree bit-exactly.
COORDINATE_TOLERANCE_MM = 1.0e-6
#: Refuse to "repair" if more than this fraction of the nodes disagrees: the files would then
#: not describe the same geometry and the median would be meaningless.
MAX_CORRUPTED_FRACTION = 1.0e-4


def source_file(body: str, shift: int) -> Path:
    """Path of the SMARDDA result of ``body`` ("fwp" or "icrh") at ``shift`` cm."""
    return SOURCE_DIR / f"{BODIES[body].format(shift=shift)}.vtk"


def target_file(shift: int) -> Path:
    """Path of the prepared merged target of ``shift`` cm."""
    return OUTPUT_DIR / f"iter_icrh_shift{shift}cm_heat_flux.vtp"


def read_points_mm(path: Path) -> np.ndarray:
    """(N, 3) node coordinates [mm] of the POINTS block of a legacy ASCII VTK file.

    Only the points are parsed, so this is cheap enough to run on all five shift files.
    """
    with open(path) as source:
        for line in source:
            if line.startswith("POINTS"):
                n_points = int(line.split()[1])
                break
        else:
            raise ValueError(f"No POINTS block in {path}")
        values = np.fromstring("".join(next(source) for _ in range(n_points)), sep=" ")
    if values.size != 3 * n_points:
        raise ValueError(
            f"{path}: read {values.size} coordinates for {n_points} points. The ASCII columns "
            "are probably run together somewhere; this needs a fixed-width parser."
        )
    return values.reshape(n_points, 3)


def consensus_points_mm(body: str, shifts: Sequence[int] = ALL_SHIFTS) -> np.ndarray:
    """Element-wise median [mm] of the node coordinates of ``body`` over the shift files.

    All shift files hold the same geometry, so the median repairs the nodes whose coordinates
    one file writes wrongly and reproduces every other node bit-exactly.
    """
    stack = np.array([read_points_mm(source_file(body, shift)) for shift in shifts])
    consensus: np.ndarray = np.median(stack, axis=0)

    differs = np.abs(stack - consensus) > COORDINATE_TOLERANCE_MM
    for index, shift in enumerate(shifts):
        n_bad = int(np.any(differs[index], axis=1).sum())
        if n_bad > MAX_CORRUPTED_FRACTION * consensus.shape[0]:
            raise ValueError(
                f"{source_file(body, shift)}: {n_bad} of {consensus.shape[0]} nodes differ from "
                "the median over the shift files. These files do not hold the same geometry, so "
                "the median vote is not a valid repair."
            )
    return consensus


def report_repairs(
    body: str, original_mm: np.ndarray, consensus_mm: np.ndarray, triangles: np.ndarray,
    heat_flux: np.ndarray,
) -> None:
    """Print every node the median vote moves, and the triangles it touches."""
    displacement = np.linalg.norm(original_mm - consensus_mm, axis=1)
    repaired = np.flatnonzero(displacement > COORDINATE_TOLERANCE_MM)
    if repaired.size == 0:
        print(f"{body}: no corrupted node coordinates, nothing repaired")
        return

    touched = np.flatnonzero(np.isin(triangles, repaired).any(axis=1))
    print(f"{body}: repaired {repaired.size} node(s) by the median over the shift files")
    for node in repaired:
        print(
            f"    node {node:7d}: {original_mm[node]} -> {consensus_mm[node]} mm "
            f"(moved {displacement[node]:.1f} mm)"
        )
    print(
        f"    they belong to {touched.size} triangle(s), peak heat flux on them "
        f"{heat_flux[touched].max() / 1e6:.4g} MW/m^2"
    )


def load_body(body: str, shift: int, consensus_mm: np.ndarray) -> HeatFluxField:
    """Heat flux field [W/m^2] of one body in metres, with the repaired node coordinates."""
    path = source_file(body, shift)
    # pyvista resolves the symlink, and the asset it points at has no extension, so the
    # reader cannot be inferred from the name.
    grid = pv.read(path, force_ext=".vtk")
    cell_types = np.unique(grid.celltypes)
    if list(cell_types) != [int(pv.CellType.TRIANGLE)]:
        raise ValueError(f"{path}: expected only triangles, got VTK cell types {cell_types}")
    triangles = grid.cells_dict[pv.CellType.TRIANGLE]

    if grid.n_points != consensus_mm.shape[0]:
        raise ValueError(
            f"{path}: {grid.n_points} points, but the median over the shift files has "
            f"{consensus_mm.shape[0]}"
        )
    heat_flux = SOURCE_FLUX_TO_SI * np.asarray(grid.cell_data[SOURCE_FLUX_ARRAY], dtype=float)
    # Re-read the ASCII points instead of using grid.points: VTK stores them as float32,
    # whose 5e-4 mm resolution at R = 8.3 m would drown the comparison. The consensus
    # coordinates are the full-precision ASCII values.
    report_repairs(body, read_points_mm(path), consensus_mm, triangles, heat_flux)

    mesh = SurfaceMesh(nodes=MM_TO_M * consensus_mm, triangles=triangles)
    return HeatFluxField(mesh=mesh, heat_flux=heat_flux)


def describe(name: str, field: HeatFluxField) -> float:
    """Print the triangle count, peak heat flux and integrated power of ``field``; return [W]."""
    power = float(np.sum(field.heat_flux * triangle_areas(field.mesh)))
    print(
        f"{name:9s} {field.mesh.n_cells:7d} triangles, {field.mesh.n_nodes:7d} nodes, "
        f"peak {field.heat_flux.max() / 1e6:8.4f} MW/m^2, power {power / 1e3:8.2f} kW"
    )
    return power


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shift", type=int, choices=ALL_SHIFTS, default=0,
                        help="separatrix shift [cm] of the equilibrium")
    args = parser.parse_args()

    fields = []
    for body in BODIES:
        fields.append(load_body(body, args.shift, consensus_points_mm(body)))
    print()
    powers = [describe(body, field) for body, field in zip(BODIES, fields)]

    merged = HeatFluxField(
        mesh=merge_surfaces([field.mesh for field in fields]),
        heat_flux=np.concatenate([field.heat_flux for field in fields]),
    )
    body_id = np.concatenate(
        [np.full(field.mesh.n_cells, index, dtype=np.int32)
         for index, field in enumerate(fields)]
    )

    output = target_file(args.shift)
    output.parent.mkdir(parents=True, exist_ok=True)
    polydata = to_polydata(merged.mesh)
    polydata.cell_data[HEAT_FLUX_ARRAY] = merged.heat_flux
    polydata.cell_data["body_id"] = body_id  # 0 = fwp, 1 = icrh
    polydata.save(output)

    print(
        f"\nshift {args.shift} cm: wrote {merged.mesh.n_cells} triangles "
        f"({merged.mesh.n_nodes} nodes), total power {sum(powers) / 1e3:.2f} kW, to {output}"
    )


if __name__ == "__main__":
    main()
