"""Coarse closed enclosure around the ITER ICRH sector, for the optical step's ``scene``.

Why this exists
---------------
The SMARDDA run gives heat flux on two bodies only (first wall panels 8-18 and the ICRH
antenna). Rendered on their own they sit in a **cold void**: every ray that misses them
escapes and contributes zero radiance, so the reflected part of the signal is missing. With
emissivity 0.12 the surface is 88 % reflective, which makes that missing term the single
largest error in the image: measured at the production settings, closing the scene moves the
whole image by **+45.1 K** in the mean and lifts the background from 307.9 K to 357.7 K
(``max_reflections`` 5) and to 380.3 K (20).

Why a coarse shell and not the real wall
----------------------------------------
Both options were measured at 1280 x 1024 / 10 samples (see the work log):

* The **SMARDDA shadow meshes cannot be used as scene geometry**: 19.6 % (FWP) and 28.6 %
  (Faraday screen) of their facets lie within 0.5 mm of the rendered target, median offset
  0.00 mm. They are the *same* surfaces as the target, re-meshed, so they interleave with it
  and occlude the loaded cells: the panel hot spot collapses from 469.7 K to 307.9 K.
* A 3.29 M-triangle hybrid (shadow meshes cut 50 mm clear of the target, plus this shell)
  is **indistinguishable** from this 8 928-triangle shell: median 357.7 K in both, mean
  +45.70 K against +45.12 K, for 60 % more render time (328.5 s against 208.6 s on 16 cores).

So the cheap shell wins: it supplies the one thing the void lacks, a wall at a known
temperature in every direction, and nothing measurable beyond that.

Geometry
--------
Two coaxial cylinders closed by two annular lids, 8 928 triangles / 4 464 nodes:
inner R 4.00 m, outer R 8.65 m, Z -3.35 to +5.10 m, 72 azimuthal x 24 axial cells.
The target mesh spans R 4.231-8.452 m, Z -3.106 to +4.859 m, so every wall is **150-250 mm
clear** of it and cannot interpenetrate the rendered surface (the failure mode that rules
the shadow meshes out).

The shell is **not** a model of the ITER vacuum vessel; it is a radiometric boundary. Its
two assumptions are stated where they are used in ``smardda_simple1d_raysect.py``: the wall
is at the 383.15 K coolant temperature, and it is the same grey tungsten (eps 0.12) as the
target.

Usage (the ``.vtk`` is data: it goes to scratch, never into the repository)::

    python make_enclosure.py --output /scratch/users/$USER/iter_icrh/coarse_enclosure.vtk
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv

#: Default location of the generated mesh. Scratch, because it is data, not source.
DEFAULT_PATH = Path("/scratch/users/brankm/iter_icrh_enclosure/coarse_enclosure.vtk")

R_INNER = 4.00  # [m], target reaches R 4.231 -> 231 mm clear
R_OUTER = 8.65  # [m], target reaches R 8.452 -> 198 mm clear
Z_LOW = -3.35  # [m], target reaches Z -3.106 -> 244 mm clear
Z_HIGH = 5.10  # [m], target reaches Z  4.859 -> 241 mm clear

SEGMENTS = 72  # azimuthal cells (5 deg each)
AXIAL = 24  # axial cells on the two cylinders
RADIAL = 8  # radial node rings on each lid (7 cells)


def _quad_grid(points: np.ndarray, n_rows: int, n_columns: int) -> pv.PolyData:
    """Triangulate a structured (rows x columns) grid of points, wrapping in the columns.

    ``points`` is ordered row-major, ``n_rows`` rings of ``n_columns`` points each; column
    ``n_columns`` is column 0 again (the azimuthal wrap), so the surface closes on itself.
    """
    faces: list[list[int]] = []
    for row in range(n_rows - 1):
        for column in range(n_columns):
            a = row * n_columns + column
            b = row * n_columns + (column + 1) % n_columns
            c = (row + 1) * n_columns + (column + 1) % n_columns
            d = (row + 1) * n_columns + column
            faces += [[3, a, b, c], [3, a, c, d]]
    return pv.PolyData(points, np.array(faces).ravel())


def coarse_enclosure(
    segments: int = SEGMENTS, axial: int = AXIAL, radial: int = RADIAL
) -> pv.PolyData:
    """Build the closed shell: inner and outer cylinder plus a lid at each end."""
    phi = np.linspace(0.0, 2 * np.pi, segments + 1)[:-1]
    pieces: list[pv.PolyData] = []

    for radius in (R_INNER, R_OUTER):
        grid_phi, grid_z = np.meshgrid(phi, np.linspace(Z_LOW, Z_HIGH, axial + 1))
        points = np.column_stack([
            (radius * np.cos(grid_phi)).ravel(),
            (radius * np.sin(grid_phi)).ravel(),
            grid_z.ravel(),
        ])
        pieces.append(_quad_grid(points, axial + 1, segments))

    for height in (Z_LOW, Z_HIGH):
        grid_phi, grid_r = np.meshgrid(phi, np.linspace(R_INNER, R_OUTER, radial))
        points = np.column_stack([
            (grid_r * np.cos(grid_phi)).ravel(),
            (grid_r * np.sin(grid_phi)).ravel(),
            np.full(grid_r.size, height),
        ])
        pieces.append(_quad_grid(points, radial, segments))

    shell = pieces[0]
    for piece in pieces[1:]:
        shell = shell.merge(piece)
    return shell.triangulate()


def enclosure_file(path: Path = DEFAULT_PATH, rebuild: bool = False) -> Path:
    """Path to the shell mesh, writing it first if it is not there yet."""
    if path.is_file() and not rebuild:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    shell = coarse_enclosure()
    shell.save(path)
    print(f"enclosure: {shell.n_cells} triangles, {shell.n_points} nodes -> {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_PATH,
                        help="where to write the mesh (scratch, not the repository)")
    parser.add_argument("--rebuild", action="store_true", help="overwrite an existing file")
    arguments = parser.parse_args()
    path = enclosure_file(arguments.output, rebuild=arguments.rebuild)
    shell = pv.read(path)
    bounds = shell.bounds
    print(f"{shell.n_cells} triangles, {shell.n_points} nodes, "
          f"bounds x {bounds[0]:.3f}..{bounds[1]:.3f}, y {bounds[2]:.3f}..{bounds[3]:.3f}, "
          f"z {bounds[4]:.3f}..{bounds[5]:.3f} m")


if __name__ == "__main__":
    main()
