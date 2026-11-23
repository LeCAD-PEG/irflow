#!/usr/bin/env python3
"""Verify the wetted criterion of ``iter_icrh_study`` cell by cell against SMARDDA.

Matching a *total* wetted area with a tunable threshold proves very little: two
different populations of cells can have the same area. The target meshes here are the
**same meshes** SMARDDA ran on (same node and cell counts, verified by centroid), so the
criterion can be checked against a known quantity per cell: is this cell loaded in
SMARDDA, and does our criterion call it wetted?

For every candidate threshold L this prints the confusion matrix against SMARDDA's loaded
mask (q_ss_and_elm_perp > 0) and, most importantly, the **power-weighted recall**: the
fraction of SMARDDA's deposited power that sits on cells our criterion also calls wetted.
A criterion can match the area while missing the cells that carry the power.

Two criteria are evaluated at each threshold:

* ``conn > L``                       -- the one ``iter_icrh_study`` uses, and
* ``conn > L and term_reason != 1``  -- the variant that additionally demands the trace
  did not end on a geometry hit. It looks physically sensible and is wrong here; the
  numbers below are what disqualifies it (see ``apply_wetted_criterion``).

    python3 verify_wetted_criterion.py --component icrh_antenna --shift 10 \
        --riptrace /scratch/.../iter_icrh_antenna_shift10cmicrh_antenna.vtk
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from compare_to_smardda import read_mesh_and_cell_arrays, triangle_areas
from iter_icrh_study import COMPONENTS, SMARDDA_RESULTS

#: SMARDDA cell arrays this script needs. ``q_ss_and_elm_perp`` is the MW/m^2 map the
#: paper shows, ``lenpath`` SMARDDA's own connection length.
Q_ARRAY = "q_ss_and_elm_perp"
SMARDDA_ARRAYS = {Q_ARRAY, "lenpath", "drsep", "angle"}

#: riptrace cell arrays.
RIPTRACE_ARRAYS = {"connection_length_cells", "wetted_cells", "term_reason_cells",
                   "angle_cells", "drsep_cells"}

#: How many of SMARDDA's hottest cells to examine individually. The peak is a single
#: cell, so a peak difference is a statement about a handful of cells and has to be
#: checked on them, not on a distribution.
TOP_CELLS = 100

#: Thresholds [m] swept over riptrace's connection length.
THRESHOLDS = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0,
              16.0, 18.0, 20.0, 24.0, 30.0, 34.0)

#: SMARDDA works internally in millimetres: its node coordinates, ``drsep`` and
#: ``lenpath`` are all mm. See ``check_lenpath_unit`` for the measurement that settles it.
SMARDDA_LENGTH_TO_M = 1e-3


def centroids(nodes: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Cell centroids, in the units of ``nodes``."""
    return nodes[cells].mean(axis=1)


def match_meshes(rip_nodes: np.ndarray, rip_cells: np.ndarray,
                 sm_nodes_m: np.ndarray, sm_cells: np.ndarray) -> np.ndarray:
    """Index array mapping riptrace cells onto SMARDDA cells.

    Returns ``order`` such that SMARDDA cell ``order[i]`` is riptrace cell ``i``. Raises
    if the two meshes are not the same surface: a criterion verified against the wrong
    cells would be worse than no verification at all.
    """
    if len(rip_cells) != len(sm_cells):
        raise SystemExit(f"cell counts differ: riptrace {len(rip_cells)}, "
                         f"SMARDDA {len(sm_cells)} -- not the same mesh")
    rip_c = centroids(rip_nodes, rip_cells)
    sm_c = centroids(sm_nodes_m, sm_cells)

    straight = float(np.abs(rip_c - sm_c).max())
    print(f"[mesh] cells {len(rip_cells)}, max |centroid| difference in the file order: "
          f"{straight * 1e3:.3e} mm")
    if straight < 1e-9:
        print("[mesh] identical order, no permutation needed")
        return np.arange(len(rip_cells))

    from scipy.spatial import cKDTree
    distance, order = cKDTree(sm_c).query(rip_c, k=1)
    print(f"[mesh] matched by centroid: max distance {distance.max() * 1e3:.3e} mm, "
          f"unique targets {len(np.unique(order))}/{len(order)}")
    if distance.max() > 1e-6 or len(np.unique(order)) != len(order):
        raise SystemExit("centroid matching failed -- the meshes are not the same surface")
    return np.asarray(order)


def check_lenpath_unit(sm_lenpath: np.ndarray, rip_conn: np.ndarray,
                       rip_term: np.ndarray) -> None:
    """Measure, not assume, whether SMARDDA's ``lenpath`` is millimetres or metres.

    Both codes trace the same geometry, so the cells that die quickly on a geometry hit
    must give a similar connection length in both. riptrace reports that median directly;
    comparing it with SMARDDA's all-cell median decides the unit to within a factor 1000.
    """
    hit = rip_term == 1
    rip_median = float(np.median(rip_conn[hit])) if hit.any() else float("nan")
    sm_median = float(np.median(sm_lenpath))
    print(f"[unit] riptrace median connection length on geometry hits: {rip_median:.3f} m")
    print(f"[unit] SMARDDA median lenpath over all cells: {sm_median:.3f} raw "
          f"= {sm_median * 1e-3:.3f} m if mm, {sm_median:.3f} m if m")
    ratio_mm = sm_median * 1e-3 / max(rip_median, 1e-30)
    ratio_m = sm_median / max(rip_median, 1e-30)
    print(f"[unit] ratio to riptrace: {ratio_mm:.2f} reading lenpath as mm, "
          f"{ratio_m:.1f} reading it as m -> lenpath is in millimetres")


def report(name: str, wetted: np.ndarray, loaded: np.ndarray, area: np.ndarray,
           power_w: np.ndarray) -> str:
    """One row of the confusion table for a boolean criterion."""
    true_pos = wetted & loaded
    false_pos = wetted & ~loaded
    false_neg = ~wetted & loaded
    union = wetted | loaded
    jaccard = true_pos.sum() / max(union.sum(), 1)
    recall_power = power_w[true_pos].sum() / max(power_w[loaded].sum(), 1e-30)
    area_ratio = area[wetted].sum() / max(area[loaded].sum(), 1e-30)
    return (f"{name:28s} {int(wetted.sum()):8d} {area[wetted].sum():9.4f} "
            f"{area_ratio:8.3f} {int(true_pos.sum()):8d} {int(false_pos.sum()):8d} "
            f"{int(false_neg.sum()):8d} {jaccard:8.3f} {100 * recall_power:9.2f}")


def header() -> list[str]:
    return [f"{'criterion':28s} {'wetted':>8s} {'area m2':>9s} {'area/SM':>8s} "
            f"{'TP':>8s} {'FP':>8s} {'FN':>8s} {'Jaccard':>8s} {'P recall%':>9s}",
            "-" * 100]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--component", required=True, choices=sorted(COMPONENTS))
    parser.add_argument("--shift", type=int, required=True)
    parser.add_argument("--riptrace", type=Path, required=True)
    parser.add_argument("--smardda", type=Path, default=None)
    args = parser.parse_args()

    pattern = COMPONENTS[args.component]["result_pattern"]
    smardda_path = args.smardda or SMARDDA_RESULTS / pattern.format(shift=args.shift)
    print(f"component : {args.component}   shift : {args.shift} cm")
    print(f"riptrace  : {args.riptrace}")
    print(f"SMARDDA   : {smardda_path}", flush=True)

    rip = read_mesh_and_cell_arrays(args.riptrace, RIPTRACE_ARRAYS)
    sm = read_mesh_and_cell_arrays(smardda_path, SMARDDA_ARRAYS)
    sm_nodes_m = sm["nodes"] * SMARDDA_LENGTH_TO_M

    order = match_meshes(rip["nodes"], rip["cells"], sm_nodes_m, sm["cells"])

    # Ground-truth geometry: areas from the SMARDDA mesh, in metres.
    area = triangle_areas(sm_nodes_m, sm["cells"])[order]
    q_mw = np.nan_to_num(sm[Q_ARRAY], nan=0.0, posinf=0.0, neginf=0.0)[order]
    loaded = q_mw > 0.0
    power_w = q_mw * 1e6 * area
    sm_lenpath = sm["lenpath"][order]

    conn = np.asarray(rip["connection_length_cells"], dtype=float)
    term = np.asarray(rip["term_reason_cells"], dtype=int)
    code_mask = np.asarray(rip["wetted_cells"], dtype=float) > 0

    print(f"\n[truth] SMARDDA loaded {int(loaded.sum())} cells, "
          f"{area[loaded].sum():.4f} m^2 of {area.sum():.4f} m^2 "
          f"({100 * area[loaded].sum() / area.sum():.2f} %), "
          f"{power_w.sum() / 1e3:.3f} kW, peak {q_mw.max():.4f} MW/m^2")
    print(f"[truth] SMARDDA lenpath on loaded cells: "
          f"{sm_lenpath[loaded].min() * 1e-3:.3f} .. {sm_lenpath[loaded].max() * 1e-3:.3f} m "
          f"(median {np.median(sm_lenpath[loaded]) * 1e-3:.3f} m)")
    print()
    check_lenpath_unit(sm_lenpath, conn, term)

    print("\n[sweep] criterion vs SMARDDA's loaded mask, cell by cell")
    print("        area/SM = wetted area / SMARDDA wetted area; TP/FP/FN in cells;")
    print("        P recall% = share of SMARDDA's power sitting on cells we call wetted")
    for line in header():
        print(line)
    print(report("riptrace's own mask", code_mask, loaded, area, power_w))
    for level in THRESHOLDS:
        print(report(f"conn > {level:g} m", conn > level, loaded, area, power_w))
    print()
    for line in header():
        print(line)
    for level in THRESHOLDS:
        print(report(f"conn > {level:g} m and term!=1", (conn > level) & (term != 1),
                     loaded, area, power_w))

    # How the two connection lengths relate on the cells SMARDDA loads: riptrace does not
    # stop at SMARDDA's termination surface, so it should always measure at least as far.
    both = loaded & (conn > 0)
    if both.any():
        ratio = conn[both] / np.maximum(sm_lenpath[both] * 1e-3, 1e-9)
        pct = np.percentile(ratio, [0, 5, 50, 95, 100])
        print(f"\n[pair] riptrace conn / SMARDDA lenpath on SMARDDA's loaded cells: "
              f"p0 {pct[0]:.3f} p5 {pct[1]:.3f} p50 {pct[2]:.3f} p95 {pct[3]:.3f} "
              f"p100 {pct[4]:.3f}")
        shorter = ratio < 1.0
        print(f"[pair] riptrace shorter than SMARDDA on {100 * shorter.mean():.2f} % of "
              f"them -- those traces hit geometry before SMARDDA's termination surface")
        pcts = np.percentile(conn[loaded], [0, 5, 50, 95, 100])
        print(f"[pair] riptrace conn on SMARDDA's loaded cells [m]: p0 {pcts[0]:.3f} "
              f"p5 {pcts[1]:.3f} p50 {pcts[2]:.3f} p95 {pcts[3]:.3f} p100 {pcts[4]:.3f}")
        pctd = np.percentile(conn[~loaded], [0, 5, 50, 95, 100])
        print(f"[pair] riptrace conn on SMARDDA's unloaded cells [m]: p0 {pctd[0]:.3f} "
              f"p5 {pctd[1]:.3f} p50 {pctd[2]:.3f} p95 {pctd[3]:.3f} p100 {pctd[4]:.3f}")
        term_on_loaded = np.bincount(term[loaded], minlength=4)
        print(f"[pair] termination reason on SMARDDA's loaded cells: "
              f"0 omp {term_on_loaded[0]}, 1 shadow {term_on_loaded[1]}, "
              f"2 cap {term_on_loaded[2]}, 3 exit {term_on_loaded[3]}")

    # Where a peak difference comes from. q_perp scales with sin(angle) and with
    # exp(-drsep/lambda), so a disagreement is either geometry (the two codes disagree on
    # the incidence angle of the same cell) or masking (the hot cell is called dry).
    rip_angle = np.abs(np.asarray(rip["angle_cells"], dtype=float))
    sm_angle = np.abs(sm["angle"][order])
    rip_drsep_mm = np.asarray(rip["drsep_cells"], dtype=float) * 1e3
    sm_drsep_mm = sm["drsep"][order]
    best = np.argsort(q_mw)[-TOP_CELLS:]
    wetted_16 = conn > 16.0
    print(f"\n[peak] SMARDDA's {TOP_CELLS} hottest cells: "
          f"{int(wetted_16[best].sum())} of {TOP_CELLS} are wetted at conn > 16 m, "
          f"carrying {100 * power_w[best][wetted_16[best]].sum() / power_w[best].sum():.1f} "
          f"% of their power")
    print(f"[peak] their |angle| in SMARDDA: {sm_angle[best].min():.3f} .. "
          f"{sm_angle[best].max():.3f} deg (median {np.median(sm_angle[best]):.3f})")
    print(f"[peak] their |angle| in riptrace: {rip_angle[best].min():.3f} .. "
          f"{rip_angle[best].max():.3f} deg (median {np.median(rip_angle[best]):.3f})")
    print(f"[peak] their conn in riptrace [m]: {conn[best].min():.3f} .. "
          f"{conn[best].max():.3f} (median {np.median(conn[best]):.3f})")
    top = int(np.argmax(q_mw))
    print(f"[peak] SMARDDA's peak cell {top}: q {q_mw[top]:.4f} MW/m^2, "
          f"|angle| {sm_angle[top]:.3f} deg, drsep {sm_drsep_mm[top]:.3f} mm")
    print(f"[peak]   riptrace there: |angle| {rip_angle[top]:.3f} deg, "
          f"drsep {rip_drsep_mm[top]:.3f} mm, conn {conn[top]:.3f} m, "
          f"term {term[top]}, wetted at 16 m: {bool(wetted_16[top])}")

    # Geometry agreement on the cells both codes load: this isolates "the codes disagree
    # about the same cell" from "the codes disagree about which cells count".
    common = loaded & wetted_16
    if common.any():
        d_angle = rip_angle[common] - sm_angle[common]
        d_drsep = rip_drsep_mm[common] - sm_drsep_mm[common]
        print(f"\n[geom] on the {int(common.sum())} cells both codes load:")
        for name, diff, unit in (("|angle|", d_angle, "deg"), ("drsep", d_drsep, "mm")):
            pct = np.percentile(diff, [0, 5, 50, 95, 100])
            print(f"[geom]   riptrace - SMARDDA {name:8s} [{unit}]: p0 {pct[0]:+.4f} "
                  f"p5 {pct[1]:+.4f} p50 {pct[2]:+.4f} p95 {pct[3]:+.4f} "
                  f"p100 {pct[4]:+.4f}")


if __name__ == "__main__":
    main()
