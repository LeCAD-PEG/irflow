#!/usr/bin/env python3
"""Carve the four SMARDDA meshes out of the SMITER study file and write them in metres.

The ITER ICRH / FWP field-line-tracing study keeps its geometry inside
``~/smiter/study/icrh_antenna/flt_results.hdf``. Only two of the four meshes have a copy
on disk (as ``~/smiter-compute/FWP8_18_elm_shift4cm/{target,shadow}/*.vtk`` and
``~/smiter-compute/7_5_MA_SU_OUTBORD_1_new_target_new_shadow_g9000/target/
ICRH_antenna_dec2019_transl_rot.vtk``); the ICRH shadow exists nowhere else.

Layout of the study file (all offsets verified on the 2026-11 copy):

* ``DATACOMPONENT/0:1:1/FILE_STREAM``  -- the SMESH component, 193 983 262 bytes.
* byte 27 of that stream starts a small HDF5 file: the SMESH bookkeeping, whose
  ``Mesh <n>/file info`` strings name the meshes.
* byte 24175 starts a second HDF5 file: a MED file holding all five meshes as
  ``ENS_MAA/<n>/-0000000000000000001-0000000000000000001``, with ``NOE/COO`` (3 N
  coordinates, component-major) and ``MAI/TR3/NOD`` (3 M one-based node indices,
  node-major).

The mapping from MED mesh number to name comes from the ``file info`` strings:

    1  FWP8_18                        297 164 nodes    584 262 triangles
    2  icrh_faraday_screen            123 690 nodes    235 230 triangles
    3  (the limiter polyline, 57 nodes of SE2 segments -- not written)
    4  FWP8_18_shadow               1 126 261 nodes  2 171 244 triangles
    5  icrh_faraday_screen_shadow   1 198 877 nodes  2 311 820 triangles

SMITER geometry is in millimetres; riptrace works in metres, so every mesh is divided by
1000 on the way out. Nothing is written into the repository.

    python3 extract_smiter_meshes.py [--out DIR] [--study FILE]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import h5py
import numpy as np

HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"
MED_GROUP = "-0000000000000000001-0000000000000000001"

# MED mesh number -> output file name (without the directory).
MESHES: dict[str, str] = {
    "1": "FWP8_18_m.vtk",
    "2": "icrh_faraday_screen_m.vtk",
    "4": "FWP8_18_shadow_m.vtk",
    "5": "icrh_faraday_screen_shadow_m.vtk",
}

DEFAULT_STUDY = Path.home() / "smiter" / "study" / "icrh_antenna" / "flt_results.hdf"
DEFAULT_OUT = (Path("/scratch/users") / os.environ.get("USER", "brankm")
               / "iter_icrh_flt" / "meshes")


def extract_med_container(study: Path, work_dir: Path) -> Path:
    """Write the MED file embedded in the study's SMESH component to ``work_dir``."""
    container = work_dir / "smesh_meshes.med"
    if container.exists():
        print(f"[med] reusing {container}")
        return container
    work_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(study, "r") as handle:
        stream = handle["DATACOMPONENT/0:1:1/FILE_STREAM"]
        total = stream.shape[0]
        head = stream[:65536].tobytes()
        start = head.find(HDF5_SIGNATURE, head.find(HDF5_SIGNATURE) + 1)
        if start < 0:
            raise RuntimeError(f"{study}: no second HDF5 signature in the SMESH stream")
        print(f"[med] SMESH stream {total} bytes, MED file starts at byte {start}")
        with container.open("wb") as out:
            chunk = 1 << 24
            for begin in range(start, total, chunk):
                out.write(stream[begin:begin + chunk].tobytes())
    print(f"[med] wrote {container} ({container.stat().st_size} bytes)")
    return container


def read_med_mesh(container: h5py.File, number: str) -> tuple[np.ndarray, np.ndarray]:
    """Nodes [mm] (N, 3) and one-based triangles (M, 3) of one MED mesh."""
    mesh = container["ENS_MAA"][number][MED_GROUP]
    coo = mesh["NOE"]["COO"]
    n_nodes = int(coo.attrs["NBR"])
    nodes = np.asarray(coo).reshape(3, n_nodes).T
    nod = mesh["MAI"]["TR3"]["NOD"]
    n_cells = int(nod.attrs["NBR"])
    triangles = np.asarray(nod).reshape(3, n_cells).T
    return nodes, triangles


def write_legacy_vtk(path: Path, nodes: np.ndarray, triangles: np.ndarray,
                     name: str) -> None:
    """Write an ASCII legacy VTK UNSTRUCTURED_GRID of triangles.

    This is the layout riptrace's own reader (``src/vtk_mesh_reader.cpp``) and
    ``io_utils.read_vtk`` parse; POLYDATA/POLYGONS is read as zero triangles.
    """
    cells = np.column_stack([np.full(len(triangles), 3, dtype=np.int64), triangles])
    with path.open("w") as out:
        out.write("# vtk DataFile Version 3.0\n")
        out.write(f"{name}\n")
        out.write("ASCII\nDATASET UNSTRUCTURED_GRID\n")
        out.write(f"POINTS {len(nodes)} double\n")
        np.savetxt(out, nodes, fmt="%.9g")
        out.write(f"CELLS {len(triangles)} {4 * len(triangles)}\n")
        np.savetxt(out, cells, fmt="%d")
        out.write(f"CELL_TYPES {len(triangles)}\n")
        out.write("5\n" * len(triangles))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", type=Path, default=DEFAULT_STUDY,
                        help=f"SMITER study file (default: {DEFAULT_STUDY})")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"output directory (default: {DEFAULT_OUT})")
    parser.add_argument("--keep-med", action="store_true",
                        help="keep the carved MED file instead of deleting it")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    container_path = extract_med_container(args.study, args.out.parent)
    with h5py.File(container_path, "r") as container:
        for number, file_name in MESHES.items():
            nodes_mm, triangles = read_med_mesh(container, number)
            nodes_m = nodes_mm / 1000.0
            target = args.out / file_name
            print(f"[mesh {number}] {file_name}: {len(nodes_m)} nodes, "
                  f"{len(triangles)} triangles, "
                  f"R [{np.hypot(nodes_m[:, 0], nodes_m[:, 1]).min():.4f}, "
                  f"{np.hypot(nodes_m[:, 0], nodes_m[:, 1]).max():.4f}] m, "
                  f"Z [{nodes_m[:, 2].min():.4f}, {nodes_m[:, 2].max():.4f}] m",
                  flush=True)
            write_legacy_vtk(target, nodes_m, triangles - 1, Path(file_name).stem)
            print(f"[mesh {number}] wrote {target}", flush=True)
    if not args.keep_med:
        container_path.unlink()
        print(f"[med] removed {container_path}")


if __name__ == "__main__":
    main()
