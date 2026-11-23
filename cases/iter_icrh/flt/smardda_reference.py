#!/usr/bin/env python3
"""Reduce a SMARDDA result of this study to the numbers riptrace has to reproduce.

Reads one of ``~/smiter/study/icrh_antenna/flt_results/results/*.vtk`` and prints the
peak q_perp, the deposited power, the wetted area and -- the part that decides whether a
riptrace run is comparable at all -- the distributions of ``drsep`` and ``lenpath`` over
the loaded cells. ``lenpath`` is SMARDDA's connection length: it is the quantity that
tells how large riptrace's ``max_points`` / ``max_length`` caps have to be, and
``drsep`` says how close to the separatrix the loaded cells sit.

    python3 smardda_reference.py --component icrh_antenna --shift 10

SMARDDA geometry is in millimetres and its ``drsep`` in millimetres; both are converted.
``calculate_q_perp.py`` was re-run on these files, so the q arrays appear several times;
the last block is used and the blocks are checked against each other.
"""

from __future__ import annotations

import argparse

import numpy as np
from compare_to_smardda import (
    FARADAY_SCREEN_BOX,
    FARADAY_SCREEN_TRUTH,
    faraday_screen_mask,
    read_mesh_and_cell_arrays,
    triangle_areas,
)
from iter_icrh_study import COMPONENTS, SHIFT_CASES, SMARDDA_RESULTS

Q_ARRAY = "q_ss_and_elm_perp"      # MW/m^2, the field the paper's figures show
PERCENTILES = (0, 1, 5, 25, 50, 75, 95, 99, 100)


def describe(name: str, values: np.ndarray, unit: str) -> None:
    """Print the percentiles of one distribution."""
    if values.size == 0:
        print(f"[{name}] no cells")
        return
    pcts = np.percentile(values, PERCENTILES)
    body = "  ".join(f"p{p:<3d} {v:11.4f}" for p, v in zip(PERCENTILES, pcts))
    print(f"[{name}] ({values.size} cells, {unit})\n          {body}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--component", required=True, choices=sorted(COMPONENTS))
    parser.add_argument("--shift", type=int, required=True, choices=sorted(SHIFT_CASES))
    args = parser.parse_args()

    pattern = COMPONENTS[args.component]["result_pattern"]
    path = SMARDDA_RESULTS / pattern.format(shift=args.shift)
    print(f"file      : {path}  ({path.stat().st_size / 1e6:.1f} MB)")

    wanted = {Q_ARRAY, "Q", "drsep", "lenpath", "angle", "psista"}
    data = read_mesh_and_cell_arrays(path, wanted)
    nodes_m = data["nodes"] * 1e-3
    # SMARDDA works in millimetres throughout: node coordinates, drsep and lenpath.
    # Measured, not assumed: read as mm, the median lenpath over all cells is 0.388 m
    # (FWP) / 0.179 m (ICRH), against riptrace's median geometry-hit connection length of
    # 0.350 m / 0.070 m on the same meshes; read as m it would be 1000x riptrace's.
    # verify_wetted_criterion.check_lenpath_unit prints that comparison per run.
    # Converted here once, so every print and threshold below is in metres.
    lenpath_m = data["lenpath"] * 1e-3
    cells = data["cells"]
    area = triangle_areas(nodes_m, cells)
    q_mw = np.nan_to_num(data[Q_ARRAY], nan=0.0, posinf=0.0, neginf=0.0)
    loaded = q_mw > 0.0
    blocks = int(data[f"{Q_ARRAY}__blocks"][0])

    print(f"cells     : {len(area)}, total area {area.sum():.4f} m^2")
    print(f"{Q_ARRAY}: {blocks} block(s), last one used")
    print(f"peak q_perp : {q_mw.max():.4f} MW/m^2")
    print(f"power       : {(q_mw * 1e6 * area).sum() / 1e3:.3f} kW")
    print(f"loaded cells: {int(loaded.sum())} ({100 * loaded.mean():.2f} %)")
    print(f"wetted area : {area[loaded].sum():.4f} m^2 "
          f"({100 * area[loaded].sum() / area.sum():.2f} % of the target)")

    print()
    describe("drsep   loaded", data["drsep"][loaded], "mm")
    describe("lenpath loaded", lenpath_m[loaded], "m")
    describe("lenpath all   ", lenpath_m, "m")
    describe("angle   loaded", np.abs(data["angle"][loaded]), "deg")

    # Where the peak sits: the quantity riptrace's truncation would remove first.
    peak = int(np.argmax(q_mw))
    print(f"\npeak cell {peak}: q {q_mw[peak]:.4f} MW/m^2, drsep {data['drsep'][peak]:.3f} mm, "
          f"lenpath {lenpath_m[peak]:.3f} m, angle {data['angle'][peak]:.4f} deg")
    hottest = np.argsort(q_mw)[-100:]
    print(f"top 100 cells: drsep {data['drsep'][hottest].min():.3f} .. "
          f"{data['drsep'][hottest].max():.3f} mm, lenpath "
          f"{lenpath_m[hottest].min():.3f} .. {lenpath_m[hottest].max():.3f} m")
    # How much power sits on field lines longer than riptrace's reach. Limits in metres.
    power_w = q_mw * 1e6 * area
    total_power = max(power_w.sum(), 1e-30)
    for limit in (8.0, 12.0, 16.0, 17.0, 18.0):
        long_lines = loaded & (lenpath_m > limit)
        share = 100 * power_w[long_lines].sum() / total_power
        print(f"loaded cells with lenpath > {limit:7.1f} m: {int(long_lines.sum()):7d}, "
              f"{power_w[long_lines].sum() / 1e3:9.3f} kW ({share:6.2f} % of the power)")

    if args.component == "icrh_antenna":
        mask = faraday_screen_mask(nodes_m, cells)
        screen_loaded = mask & loaded
        print(f"\nFaraday screen box R > {FARADAY_SCREEN_BOX['r_min']} m, "
              f"Z in [{FARADAY_SCREEN_BOX['z_min']}, {FARADAY_SCREEN_BOX['z_max']}] m: "
              f"{int(mask.sum())} cells, {int(screen_loaded.sum())} loaded")
        print(f"  power {(q_mw * 1e6 * area)[mask].sum() / 1e3:.3f} kW, "
              f"peak {q_mw[mask].max():.4f} MW/m^2")
        print(f"  reference: {FARADAY_SCREEN_TRUTH['cells']} loaded cells, "
              f"{FARADAY_SCREEN_TRUTH['power_kw']} kW, "
              f"{FARADAY_SCREEN_TRUTH['peak_mw_m2']} MW/m^2")


if __name__ == "__main__":
    main()
