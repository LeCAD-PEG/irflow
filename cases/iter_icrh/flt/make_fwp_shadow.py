#!/usr/bin/env python3
"""Rebuild the FWP8_18 shadow mesh with the target's own triangles in place of its twin.

Why
---
``FWP8_18_shadow`` (full torus, 1 126 261 nodes / 2 171 244 triangles) contains the first
wall panels 8-18 of the traced sector a **second time**, as an independent, coarser
re-mesh of the same surfaces. The two meshes of the same panel differ by a few millimetres
in the surface normal direction, which is far more than riptrace's 3e-5 m launch offset, so
a target triangle whose coarse twin facet happens to sit just *above* it is shadowed by
itself: its connection length comes out 0.000 m. Measured at shift 10 cm (job 1335359):
98 of SMARDDA's 100 hottest FWP cells are killed this way, all of them panel-edge cells
carrying the peak (|angle| 14-68 deg), which is why the peak came out -18.9 % while the
wetted area was only -7.2 % off.

The ICRH antenna case does not have this problem because its shadow mesh *is* its target
mesh (plus the rest of the machine), node for node: a ray then starts 3e-5 m above the
facet it belongs to and misses it, which is exactly what the launch offset is for.

What this script does
---------------------
Replaces the coarse twin by the target mesh itself and keeps the whole rest of the shadow:

1. Point-to-triangle distance from every shadow triangle centroid to the target surface
   (k nearest target centroids, then the exact distance to those triangles), plus the
   angle between the shadow facet normal and the normal of the closest target triangle.
   A shadow facet is *on the target surface* iff that distance is below ``--tol`` (1 mm by
   default, an order below the 11.7 mm node spacing of the coarse twin) and the normals
   are parallel to better than ``--max-normal-angle``.
2. Connected-component labelling of the shadow (nodes joined by triangle edges, one
   component per panel body), to see *which bodies* the test picks out and to make sure it
   is not nibbling at the edge of something it should leave alone.
3. ``--mode surface`` (the default) drops exactly the facets that pass the test;
   ``--mode component`` drops every component whose on-surface area fraction reaches
   ``--component-fraction``, i.e. the panel bodies whole. The target nodes and triangles
   are appended to what is left either way.
4. The check that matters is printed last: the exact point-to-triangle distance from every
   target triangle centroid to the *kept* shadow. Nothing of the rest of the machine may
   sit within riptrace's 3e-5 m launch offset of a target cell, or the error this script
   exists to remove is simply reintroduced by a different facet.

The result is written to ``--out`` (default: next to the input meshes) as an ASCII legacy
VTK of triangles in metres, the same layout ``extract_smiter_meshes.py`` writes.
``LAUNCH_OFFSET`` and ``SELF_SKIP`` are **not** touched: this is a geometry fix.

    python3 make_fwp_shadow.py [--tol 1e-3] [--mode surface] [--dry-run]

Measured on the 2026-11-21 meshes (job 1335458, --dry-run): the twin is *unambiguous*.
Exactly 17 of the shadow's 518 connected components contain any facet within 1 mm of the
target surface, and in those 17 the fraction of the area that is on it is 0.83-1.00; the
other 501 components contain **no** such facet at all. Neither tolerance is delicate:
412 577 facets are within 0.1 mm of the target surface, 427 022 within 1 mm and 427 258
within 10 mm, so any tolerance between ~0.2 and ~10 mm picks the same 427 k facets
(22.9214 m^2 against the target's own 22.9586 m^2).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_smiter_meshes import write_legacy_vtk  # noqa: E402
from iter_icrh_study import (  # noqa: E402
    LAUNCH_OFFSET,
    MESH_DIR,
    read_legacy_vtk_triangles,
)

TARGET_FILE = "FWP8_18_m.vtk"
SHADOW_FILE = "FWP8_18_shadow_m.vtk"
OUT_FILE = "FWP8_18_shadow_rebuilt_m.vtk"

# Nearest target triangles tried per shadow centroid. The exact point-to-triangle distance
# is computed for these; 12 is enough that the true nearest triangle is among them for a
# mesh of this uniformity (checked: the distance distribution does not change from 8 to 16).
K_NEIGHBOURS = 12
CHUNK = 100_000


def triangle_data(nodes: np.ndarray,
                  cells: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centroids, unit normals and areas of a triangle mesh."""
    a, b, c = nodes[cells[:, 0]], nodes[cells[:, 1]], nodes[cells[:, 2]]
    cross = np.cross(b - a, c - a)
    norm = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norm
    unit = np.divide(cross, np.where(norm > 0, norm, 1.0)[:, None])
    return (a + b + c) / 3.0, unit, areas


def point_triangle_distance(points: np.ndarray, verts: np.ndarray) -> np.ndarray:
    """Distance from each point to each of its candidate triangles.

    ``points`` is (n, 3), ``verts`` is (n, k, 3, 3) -- for every point, k triangles given
    by their three vertices. Returns (n, k). Standard projection onto the plane plus a
    clamp to the triangle in barycentric coordinates; the six Voronoi regions of the edges
    and vertices are handled by clamping each barycentric coordinate and renormalising,
    which is exact for the vertex and face regions and within a fraction of the triangle
    size on the edge regions -- far below the 1 mm tolerance used here.
    """
    a, b, c = verts[:, :, 0, :], verts[:, :, 1, :], verts[:, :, 2, :]
    e0, e1 = b - a, c - a
    p = points[:, None, :] - a
    d00 = np.einsum("nkj,nkj->nk", e0, e0)
    d01 = np.einsum("nkj,nkj->nk", e0, e1)
    d11 = np.einsum("nkj,nkj->nk", e1, e1)
    d20 = np.einsum("nkj,nkj->nk", p, e0)
    d21 = np.einsum("nkj,nkj->nk", p, e1)
    denom = d00 * d11 - d01 * d01
    denom = np.where(np.abs(denom) > 0, denom, 1.0)
    u = (d11 * d20 - d01 * d21) / denom
    v = (d00 * d21 - d01 * d20) / denom
    u = np.clip(u, 0.0, 1.0)
    v = np.clip(v, 0.0, 1.0)
    over = u + v > 1.0
    total = np.where(over, u + v, 1.0)
    u = np.where(over, u / total, u)
    v = np.where(over, v / total, v)
    closest = a + u[..., None] * e0 + v[..., None] * e1
    return np.linalg.norm(points[:, None, :] - closest, axis=2)


def surface_distance(points: np.ndarray, mesh_nodes: np.ndarray, mesh_cells: np.ndarray,
                     mesh_centroids: np.ndarray, workers: int,
                     normals: np.ndarray | None = None,
                     point_normals: np.ndarray | None = None
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Exact point-to-triangle distance from every point to the nearest mesh triangle.

    The K_NEIGHBOURS nearest triangle *centroids* are the candidates and the distance to
    those triangles is then exact, which is what distinguishes "on this surface" (sub-mm)
    from "one node spacing away" (~10 mm) -- a nearest-*node* distance cannot.
    Returns the distance and, if normals are given, the angle to the closest triangle's
    normal in degrees (NaN otherwise).
    """
    tree = cKDTree(mesh_centroids)
    n = len(points)
    distance = np.empty(n)
    angle = np.full(n, np.nan)
    verts = mesh_nodes[mesh_cells]                # (M, 3, 3)
    for begin in range(0, n, CHUNK):
        end = min(begin + CHUNK, n)
        _, idx = tree.query(points[begin:end], k=K_NEIGHBOURS, workers=workers)
        dist = point_triangle_distance(points[begin:end], verts[idx])
        best = np.argmin(dist, axis=1)
        rows = np.arange(end - begin)
        distance[begin:end] = dist[rows, best]
        if normals is not None and point_normals is not None:
            cos = np.einsum("nj,nj->n", point_normals[begin:end], normals[idx[rows, best]])
            angle[begin:end] = np.degrees(np.arccos(np.clip(np.abs(cos), 0.0, 1.0)))
        if begin % (20 * CHUNK) == 0:
            print(f"    {end}/{n} points", flush=True)
    return distance, angle


def label_components(n_nodes: int, cells: np.ndarray) -> np.ndarray:
    """Connected-component label of every triangle (nodes joined by triangle edges)."""
    rows = np.concatenate([cells[:, 0], cells[:, 1], cells[:, 2]])
    cols = np.concatenate([cells[:, 1], cells[:, 2], cells[:, 0]])
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)),
                       shape=(n_nodes, n_nodes))
    _, labels = connected_components(graph, directed=False)
    return labels[cells[:, 0]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh-dir", type=Path, default=MESH_DIR)
    parser.add_argument("--out", type=Path, default=None,
                        help=f"output mesh (default: <mesh-dir>/{OUT_FILE})")
    parser.add_argument("--tol", type=float, default=1e-3,
                        help="a shadow facet is on the target surface below this distance "
                             "[m] (default 1e-3, vs 11.7 mm twin node spacing)")
    parser.add_argument("--max-normal-angle", type=float, default=20.0,
                        help="and with its normal this close to the target's [deg]")
    parser.add_argument("--mode", choices=("surface", "component"), default="surface",
                        help="drop the facets on the target surface (surface, default) or "
                             "the whole components holding them (component)")
    parser.add_argument("--component-fraction", type=float, default=0.5,
                        help="--mode component: remove a shadow component whose area is at "
                             "least this fraction on the target surface (default 0.5)")
    parser.add_argument("--workers", type=int, default=2,
                        help="KD-tree query threads (default 2: login-node quota)")
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would be removed, write nothing")
    args = parser.parse_args()

    out_path = args.out or args.mesh_dir / OUT_FILE
    t_start = time.time()

    target = read_legacy_vtk_triangles(args.mesh_dir / TARGET_FILE)
    shadow = read_legacy_vtk_triangles(args.mesh_dir / SHADOW_FILE)
    tn, tc = target["nodes"], target["cells"]
    sn, sc = shadow["nodes"], shadow["cells"]
    t_cent, t_norm, t_area = triangle_data(tn, tc)
    s_cent, s_norm, s_area = triangle_data(sn, sc)
    print(f"[in] target {len(tn)} nodes {len(tc)} tri {t_area.sum():.4f} m2")
    print(f"[in] shadow {len(sn)} nodes {len(sc)} tri {s_area.sum():.4f} m2", flush=True)

    print(f"[twin] point-to-surface distance, tol {args.tol * 1e3:.3f} mm, "
          f"normal angle < {args.max_normal_angle} deg", flush=True)
    distance, angle = surface_distance(s_cent, tn, tc, t_cent, args.workers,
                                       normals=t_norm, point_normals=s_norm)
    flag = (distance < args.tol) & (angle < args.max_normal_angle)
    print(f"[twin] facets on the target surface: {int(flag.sum())} of {len(sc)}, "
          f"{s_area[flag].sum():.4f} m2")
    for q in (0.1, 1.0, 5.0, 10.0, 50.0, 100.0, 1000.0):
        print(f"[twin]   centroid-to-target-surface distance < {q:8.1f} mm: "
              f"{int((distance * 1e3 < q).sum()):8d} facets")

    labels = label_components(len(sn), sc)
    unique = np.unique(labels)
    print(f"[comp] {len(unique)} connected components with triangles", flush=True)

    comp_area = np.zeros(labels.max() + 1)
    comp_flag_area = np.zeros_like(comp_area)
    comp_tri = np.zeros(labels.max() + 1, dtype=np.int64)
    np.add.at(comp_area, labels, s_area)
    np.add.at(comp_flag_area, labels[flag], s_area[flag])
    np.add.at(comp_tri, labels, 1)
    fraction = np.divide(comp_flag_area, comp_area,
                         out=np.zeros_like(comp_area), where=comp_area > 0)

    print("\n[comp] components with any facet on the target surface:")
    print(f"{'comp':>6} {'ntri':>8} {'area m2':>9} {'on-surf':>8} {'off ntri':>8} "
          f"{'off m2':>8} {'off d_min':>10} {'R range':>17} {'Z range':>17} "
          f"{'phi range':>17}")
    interesting = [c for c in unique if fraction[c] > 1e-6]
    for cid in sorted(interesting, key=lambda c: -fraction[c]):
        mask = labels == cid
        nodes_c = sn[np.unique(sc[mask])]
        r = np.hypot(nodes_c[:, 0], nodes_c[:, 1])
        phi = np.degrees(np.arctan2(nodes_c[:, 1], nodes_c[:, 0]))
        off = mask & ~flag
        d_min = f"{distance[off].min() * 1e3:10.3f}" if off.any() else f"{'-':>10}"
        print(f"{cid:6d} {comp_tri[cid]:8d} {comp_area[cid]:9.4f} "
              f"{fraction[cid]:8.4f} {int(off.sum()):8d} {s_area[off].sum():8.4f} "
              f"{d_min} "
              f"{r.min():7.3f}-{r.max():7.3f} {nodes_c[:, 2].min():7.3f}-"
              f"{nodes_c[:, 2].max():7.3f} {phi.min():7.2f}-{phi.max():7.2f}")
    print(f"[comp] the other {len(unique) - len(interesting)} components hold no facet "
          f"within {args.tol * 1e3:.3f} mm of the target surface")

    remove_comp = np.flatnonzero(fraction >= args.component_fraction)
    comp_drop = np.isin(labels, remove_comp)
    drop = flag if args.mode == "surface" else comp_drop
    print(f"\n[rebuild] mode {args.mode!r}: removing {int(drop.sum())} triangles, "
          f"{s_area[drop].sum():.4f} m2 of {s_area.sum():.4f} m2 of shadow")
    print(f"[rebuild] 'component' mode would remove {len(remove_comp)} components = "
          f"{int(comp_drop.sum())} triangles / {s_area[comp_drop].sum():.4f} m2, i.e. "
          f"{int((comp_drop & ~flag).sum())} facets ({s_area[comp_drop & ~flag].sum():.6f} "
          f"m2) that are NOT on the target surface -- the sides and backs of those same "
          f"panel bodies, which 'surface' mode keeps")
    print(f"[rebuild] facets on the target surface left in the shadow: "
          f"{int((flag & ~drop).sum())} ({s_area[flag & ~drop].sum():.6f} m2)")

    keep_cells = sc[~drop]
    used = np.unique(keep_cells)
    remap = np.full(len(sn), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    new_nodes = np.vstack([sn[used], tn])
    new_cells = np.vstack([remap[keep_cells], tc + len(used)])
    new_area = triangle_data(new_nodes, new_cells)[2]
    print(f"[out] {len(new_nodes)} nodes {len(new_cells)} tri {new_area.sum():.4f} m2 "
          f"(was {len(sn)} / {len(sc)} / {s_area.sum():.4f})")

    # The point of the exercise: nothing of the rest of the machine may sit within the
    # launch offset of a target triangle any more, or the same error comes back wearing a
    # different facet. Exact point-to-triangle distance from every target centroid to the
    # kept part of the shadow -- the launch point is LAUNCH_OFFSET = 3e-5 m = 0.03 mm above
    # the centroid along the normal, so any kept facet closer than that to a centroid is a
    # self-shadowing candidate.
    keep_nodes = sn[used]
    keep_shadow = remap[keep_cells]
    k_cent = triangle_data(keep_nodes, keep_shadow)[0]
    print(f"\n[check] target centroid -> kept shadow surface "
          f"({len(keep_shadow)} triangles), exact point-to-triangle", flush=True)
    d_rest, _ = surface_distance(t_cent, keep_nodes, keep_shadow, k_cent, args.workers)
    print(f"[check] distance: min {d_rest.min() * 1e3:.4f} mm, "
          f"p01 {np.percentile(d_rest, 1) * 1e3:.3f} mm, "
          f"median {np.median(d_rest) * 1e3:.3f} mm")
    for q in (LAUNCH_OFFSET * 1e3, 0.1, 1.0, 5.0):
        print(f"[check]   target cells within {q:6.3f} mm of the kept shadow: "
              f"{int((d_rest * 1e3 < q).sum())}")

    if args.dry_run:
        print("[out] --dry-run: nothing written")
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_legacy_vtk(out_path, new_nodes, new_cells, out_path.stem)
        print(f"[out] wrote {out_path} ({out_path.stat().st_size} bytes)")
    print(f"[done] {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
