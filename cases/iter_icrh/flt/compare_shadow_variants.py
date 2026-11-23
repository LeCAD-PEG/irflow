#!/usr/bin/env python3
"""Compare two or three FWP runs that differ only in how self-shadowing is handled.

The FWP8_18 shadow mesh contains the traced panels a second time as a coarser re-mesh,
whose facets sit several millimetres off the target surface -- far above riptrace's
3e-5 m launch offset -- so a panel shadows itself. Two ways out were measured:

* ``ITER_ICRH_SELF_SKIP = 0.005`` -- ignore every shadow hit within 5 mm of the launch
  point. Cheap, but it is blind to *any* geometry within 5 mm, including a neighbouring
  panel's edge, which is physical shadowing that must stay.
* ``ITER_ICRH_FWP_SHADOW = rebuilt`` (``make_fwp_shadow.py``) -- replace the coarse twin
  by the target mesh itself and keep the rest of the torus. Geometry fix, no new
  parameter.

This script decides between them on the cells where they disagree, rather than on the
aggregate numbers, which the two can match for different reasons:

* how many cells have a connection length of exactly 0 m (self-shadowing) in each run;
* the cells the skip calls wetted and the rebuild calls shadowed -- shadowing that the
  skip threw away -- and whether SMARDDA loads them (if it does not, the rebuild is
  right and the skip is wrong on them);
* SMARDDA's hottest cells, per run;
* the length at which a trace is stopped by geometry, which is what "the panels still
  shadow each other" means quantitatively.

    python3 compare_shadow_variants.py --shift 10 \
        --run original=/scratch/.../fwp8_18_shift10cm_conn16/....vtk \
        --run selfskip=/scratch/.../fwp8_18_shift10cm_selfskip5mm/....vtk \
        --run rebuilt=/scratch/.../fwp8_18_shift10cm_rebuilt/....vtk
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from compare_to_smardda import read_mesh_and_cell_arrays, triangle_areas
from iter_icrh_study import COMPONENTS, SMARDDA_RESULTS
from verify_wetted_criterion import (
    Q_ARRAY,
    SMARDDA_LENGTH_TO_M,
    TOP_CELLS,
    match_meshes,
)

#: The wetted criterion under test everywhere in this case: connection length above this
#: many metres. It has no SMARDDA counterpart and is a free parameter (see README.md).
WETTED_LENGTH_M = 16.0

#: riptrace cell arrays needed per run.
RUN_ARRAYS = {"connection_length_cells", "term_reason_cells", "angle_cells"}

#: Bins [m] for the connection length of traces stopped by geometry.
HIT_BINS = (0.0, 1e-9, 1e-3, 5e-3, 2e-2, 1e-1, 1.0, 5.0, WETTED_LENGTH_M, np.inf)


def load_run(path: Path, order: np.ndarray) -> dict[str, np.ndarray]:
    """Read one riptrace result and put its cell arrays in SMARDDA cell order."""
    data = read_mesh_and_cell_arrays(path, RUN_ARRAYS)
    conn = np.asarray(data["connection_length_cells"], dtype=float)
    if len(conn) != len(order):
        raise SystemExit(f"{path}: {len(conn)} cells, expected {len(order)}")
    return dict(conn=conn,
                term=np.asarray(data["term_reason_cells"], dtype=int),
                angle=np.abs(np.asarray(data["angle_cells"], dtype=float)))


def confusion(wetted: np.ndarray, loaded: np.ndarray, area: np.ndarray,
              power_w: np.ndarray) -> tuple[float, float, int, int]:
    """Jaccard, power recall [%], false positives, false negatives."""
    true_pos = wetted & loaded
    jaccard = true_pos.sum() / max((wetted | loaded).sum(), 1)
    recall = 100 * power_w[true_pos].sum() / max(power_w[loaded].sum(), 1e-30)
    del area
    return float(jaccard), float(recall), int((wetted & ~loaded).sum()), \
        int((~wetted & loaded).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--component", default="fwp8_18", choices=sorted(COMPONENTS))
    parser.add_argument("--shift", type=int, default=10)
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=PATH",
                        help="a riptrace result, repeatable (at least two)")
    parser.add_argument("--smardda", type=Path, default=None)
    args = parser.parse_args()

    runs: dict[str, Path] = {}
    for item in args.run:
        label, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"--run needs LABEL=PATH, got {item!r}")
        runs[label] = Path(path)
    if len(runs) < 2:
        raise SystemExit("give at least two --run LABEL=PATH")

    pattern = COMPONENTS[args.component]["result_pattern"]
    smardda_path = args.smardda or SMARDDA_RESULTS / pattern.format(shift=args.shift)
    print(f"component : {args.component}   shift : {args.shift} cm")
    print(f"SMARDDA   : {smardda_path}")
    for label, path in runs.items():
        print(f"run       : {label:10s} {path}")
    print(flush=True)

    sm = read_mesh_and_cell_arrays(smardda_path, {Q_ARRAY, "angle"})
    sm_nodes_m = sm["nodes"] * SMARDDA_LENGTH_TO_M
    first = read_mesh_and_cell_arrays(next(iter(runs.values())), set())
    order = match_meshes(first["nodes"], first["cells"], sm_nodes_m, sm["cells"])

    area = triangle_areas(sm_nodes_m, sm["cells"])[order]
    q_mw = np.nan_to_num(sm[Q_ARRAY], nan=0.0, posinf=0.0, neginf=0.0)[order]
    loaded = q_mw > 0.0
    power_w = q_mw * 1e6 * area
    sm_angle = np.abs(sm["angle"][order])
    best = np.argsort(q_mw)[-TOP_CELLS:]

    data = {label: load_run(path, order) for label, path in runs.items()}

    print(f"\n[truth] SMARDDA loaded {int(loaded.sum())} cells, {area[loaded].sum():.4f} "
          f"m^2, {power_w.sum() / 1e3:.3f} kW, peak {q_mw.max():.4f} MW/m^2")

    print(f"\n[self] traces stopped at (almost) zero length -- self-shadowing. "
          f"'loaded' = of SMARDDA's {int(loaded.sum())} loaded cells")
    print(f"{'run':10s} {'conn == 0':>10s} {'loaded':>8s} {'< 1 mm':>8s} "
          f"{'loaded':>8s} {'wetted@16':>10s} {'Jaccard':>8s} {'P recall%':>10s} "
          f"{'FP':>7s} {'FN':>7s}")
    print("-" * 94)
    for label, run in data.items():
        zero = run["conn"] == 0.0
        tiny = run["conn"] < 1e-3
        wet = run["conn"] > WETTED_LENGTH_M
        jaccard, recall, false_pos, false_neg = confusion(wet, loaded, area, power_w)
        print(f"{label:10s} {int(zero.sum()):10d} {int((zero & loaded).sum()):8d} "
              f"{int(tiny.sum()):8d} {int((tiny & loaded).sum()):8d} "
              f"{int(wet.sum()):10d} {jaccard:8.3f} {recall:10.2f} "
              f"{false_pos:7d} {false_neg:7d}")

    print("\n[hit] connection length at which geometry stopped the trace (term 1), "
          "counts of cells")
    edges = [f"{HIT_BINS[i] * 1e3:g}-{HIT_BINS[i + 1] * 1e3:g} mm"
             for i in range(len(HIT_BINS) - 2)]
    edges.append(f">{WETTED_LENGTH_M:g} m")
    print(f"{'run':10s} " + " ".join(f"{e:>13s}" for e in edges))
    print("-" * (11 + 14 * len(edges)))
    for label, run in data.items():
        hit = run["term"] == 1
        counts = np.histogram(run["conn"][hit], bins=HIT_BINS)[0]
        print(f"{label:10s} " + " ".join(f"{int(c):13d}" for c in counts))
    print("      The first column is self-shadowing (a hit at zero length); the middle "
          "columns\n      are a neighbouring panel or structure a few mm to a few m "
          "away -- genuine\n      shadowing, which must survive any fix.")

    print(f"\n[peak] SMARDDA's {TOP_CELLS} hottest cells "
          f"(|angle| {sm_angle[best].min():.3f}-{sm_angle[best].max():.3f} deg, "
          f"median {np.median(sm_angle[best]):.3f})")
    print(f"{'run':10s} {'wetted@16':>10s} {'conn median':>12s} {'conn min':>10s} "
          f"{'|angle| med':>12s} {'max |d angle|':>14s}")
    print("-" * 72)
    for label, run in data.items():
        wet = run["conn"] > WETTED_LENGTH_M
        d_angle = np.abs(run["angle"][best] - sm_angle[best])
        print(f"{label:10s} {int(wet[best].sum()):10d} "
              f"{np.median(run['conn'][best]):12.3f} {run['conn'][best].min():10.3f} "
              f"{np.median(run['angle'][best]):12.3f} {d_angle.max():14.4f}")

    # The decisive comparison: cells the two fixes disagree about.
    labels = list(data)
    for i, left in enumerate(labels):
        for right in labels[i + 1:]:
            wet_l = data[left]["conn"] > WETTED_LENGTH_M
            wet_r = data[right]["conn"] > WETTED_LENGTH_M
            print(f"\n[diff] {left} vs {right}, cells where the wetted mask differs")
            for name, mask in ((f"{left} wet, {right} shadowed", wet_l & ~wet_r),
                               (f"{right} wet, {left} shadowed", wet_r & ~wet_l)):
                if not mask.any():
                    print(f"[diff]   {name:34s}      0 cells")
                    continue
                agree = int((mask & loaded).sum())
                print(f"[diff]   {name:34s} {int(mask.sum()):6d} cells, "
                      f"{area[mask].sum():.4f} m^2, "
                      f"{power_w[mask].sum() / 1e3:.3f} kW of SMARDDA power; "
                      f"SMARDDA loads {agree} of them "
                      f"({100 * agree / mask.sum():.1f} %)")


if __name__ == "__main__":
    main()
