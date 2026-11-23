#!/usr/bin/env python3
"""Compare a riptrace q_perp map with the SMARDDA result it reproduces.

The two codes cannot be compared on riptrace's own ``Q_cells``: riptrace applies a plain
exponential profile, while the SMARDDA cases used ``profile_formula = 'samples'`` (a
tabulated q_par) and ``calculate_q_perp.py`` then rebuilt q_perp from the ELM filament
and inter-ELM models. ``smardda_q_profiles.py`` applies those same two models to a
riptrace geometry map; this script reduces both maps to the three numbers the paper
quotes -- peak q_perp, deposited power and wetted area -- and prints the differences.

    python3 compare_to_smardda.py --component icrh_antenna --shift 10 \
        --riptrace .../iter_icrh_antenna_shift10cm_q.vtk

``--array`` selects which cell array is reduced (default ``q_ss_and_elm_perp``, the
MW/m^2 field the paper's figures show). ``calculate_q_perp.py`` was re-run several times
on the same files, so a SMARDDA result carries the same array name repeatedly; the
**last** block is used and all blocks are checked for equality.

"Wetted" is the area of the cells carrying a non-zero heat flux. It is NOT the same
quantity in the two codes: SMARDDA's ``calculation_type = 'global'`` ends a trace on the
flux-surface side, while this setup (``termination = "max_length"``) traces on and calls a
cell wetted iff its connection length exceeds ``WETTED_CRITERION``, 16 m. That threshold
has no SMARDDA counterpart and is a free parameter: never quote a wetted area or a power
from it without the sweep ``verify_wetted_criterion.py`` prints. The termination histogram
printed by ``iter_icrh_study.summarise`` quantifies the rest.
"""

from __future__ import annotations

import argparse
from itertools import islice
from pathlib import Path
from typing import Iterator, TextIO

import numpy as np
from iter_icrh_study import COMPONENTS, SMARDDA_RESULTS

# The SMARDDA result of the 10 cm shift, as reduced from the files in SMARDDA_RESULTS.
# Kept here so a run can be checked without re-reading 175 MB of ASCII VTK.
GROUND_TRUTH: dict[tuple[str, int], dict[str, float]] = {
    ("fwp8_18", 10): dict(peak_mw_m2=2.0775, power_kw=767.80,
                          wetted_m2=2.0840, total_m2=22.96),
    ("icrh_antenna", 10): dict(peak_mw_m2=2.3055, power_kw=132.51,
                               wetted_m2=0.6312, total_m2=3.176),
}

# The ICRH Faraday screen proper: the study quotes it separately, as the cells of the
# antenna target inside this box (millimetres in SMARDDA, metres here).
FARADAY_SCREEN_BOX = dict(r_min=8.330, z_min=-0.056, z_max=1.193)
FARADAY_SCREEN_TRUTH = dict(cells=22_009, power_kw=73.106, peak_mw_m2=1.565)


# ---------------------------------------------------------------------------
#  A legacy-VTK reader that does not build the whole file in memory
# ---------------------------------------------------------------------------
def _next_header(handle: TextIO) -> list[str]:
    """Next non-blank line, split into tokens."""
    for line in handle:
        tokens = line.split()
        if tokens:
            return tokens
    return []


def _take_floats(handle: TextIO, count: int, per_line: int) -> np.ndarray:
    """``count`` x ``per_line`` floats from the following ``count`` lines."""
    block = "".join(islice(handle, count))
    return np.fromstring(block, sep=" ").reshape(count, per_line)


def read_mesh_and_cell_arrays(path: Path, names: set[str]) -> dict[str, np.ndarray]:
    """Nodes, triangles and the named CELL_DATA scalars of a legacy ASCII VTK.

    Written for the two file families this study has to read: riptrace's output (one
    block per array) and SMARDDA's (123 690 points, 235 230 cells and the same array
    names repeated up to eight times). Repeated arrays are returned as
    ``name`` -> last block, plus ``name__blocks`` -> number of blocks seen.
    """
    out: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    with path.open() as handle:
        header = _next_header(handle)
        while header and header[0] != "POINTS":
            header = _next_header(handle)
        if not header:
            raise ValueError(f"{path}: no POINTS section")
        n_points = int(header[1])
        out["nodes"] = _take_floats(handle, n_points, 3)

        header = _next_header(handle)
        if header[0] != "CELLS":
            raise ValueError(f"{path}: expected CELLS, got {header[0]!r}")
        n_cells = int(header[1])
        out["cells"] = _take_floats(handle, n_cells, 4)[:, 1:].astype(np.int64)

        while True:
            header = _next_header(handle)
            if not header:
                break
            if header[0] == "SCALARS":
                name = header[1]
                _next_header(handle)                      # LOOKUP_TABLE
                if name in names:
                    values = _take_floats(handle, n_cells, 1).ravel()
                    previous = out.get(name)
                    if previous is not None and not np.allclose(previous, values):
                        print(f"[read] warning: {name!r} block "
                              f"{counts[name] + 1} differs from the previous one")
                    out[name] = values
                    counts[name] = counts.get(name, 0) + 1
                else:
                    _consume(handle, n_cells)
            elif header[0] == "VECTORS":
                _consume(handle, n_cells)
            elif header[0] in ("CELL_TYPES", "CELL_DATA", "POINT_DATA", "LOOKUP_TABLE"):
                if header[0] == "CELL_TYPES":
                    _consume(handle, n_cells)
    for name, seen in counts.items():
        out[f"{name}__blocks"] = np.array([seen])
    missing = names - set(counts)
    if missing:
        raise KeyError(f"{path}: cell arrays {sorted(missing)} not found")
    return out


def _consume(handle: TextIO, count: int) -> None:
    for _ in islice(handle, count):
        pass


def triangle_areas(nodes: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Area of every triangle, in the units of ``nodes`` squared."""
    v0, v1, v2 = nodes[cells[:, 0]], nodes[cells[:, 1]], nodes[cells[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)


# ---------------------------------------------------------------------------
#  Reduction
# ---------------------------------------------------------------------------
def reduce_map(nodes: np.ndarray, cells: np.ndarray, q_mw_m2: np.ndarray,
               scale_to_m: float, mask: np.ndarray | None = None) -> dict[str, float]:
    """Peak q_perp [MW/m^2], deposited power [kW], wetted and total area [m^2]."""
    area = triangle_areas(nodes * scale_to_m, cells)
    q = np.nan_to_num(q_mw_m2, nan=0.0, posinf=0.0, neginf=0.0)
    if mask is not None:
        area, q = area[mask], q[mask]
    loaded = q > 0.0
    return dict(peak_mw_m2=float(q.max(initial=0.0)),
                power_kw=float((q * 1e6 * area).sum() / 1e3),
                wetted_m2=float(area[loaded].sum()),
                total_m2=float(area.sum()),
                loaded_cells=float(loaded.sum()),
                cells=float(len(area)))


def faraday_screen_mask(nodes_m: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Cells of the ICRH target inside the box the study calls the Faraday screen."""
    radius = np.hypot(nodes_m[:, 0], nodes_m[:, 1])
    r_c = radius[cells].mean(axis=1)
    z_c = nodes_m[cells, 2].mean(axis=1)
    return ((r_c > FARADAY_SCREEN_BOX["r_min"])
            & (z_c > FARADAY_SCREEN_BOX["z_min"])
            & (z_c < FARADAY_SCREEN_BOX["z_max"]))


def table(rows: list[tuple[str, float, float]]) -> Iterator[str]:
    """Format a quantity / SMARDDA / riptrace / difference table."""
    yield f"{'quantity':26s} {'SMARDDA':>14s} {'riptrace':>14s} {'diff':>12s}"
    yield "-" * 70
    for name, smardda, riptrace in rows:
        if smardda:
            diff = f"{100 * (riptrace - smardda) / smardda:+11.2f} %"
        else:
            diff = f"{'n/a':>13s}"
        yield f"{name:26s} {smardda:14.4f} {riptrace:14.4f} {diff}"


# ---------------------------------------------------------------------------
#  Driver
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--component", required=True, choices=sorted(COMPONENTS))
    parser.add_argument("--shift", type=int, required=True)
    parser.add_argument("--riptrace", type=Path, required=True,
                        help="riptrace result with the q arrays (smardda_q_profiles.py)")
    parser.add_argument("--smardda", type=Path, default=None,
                        help="SMARDDA result VTK (default: the study's own file)")
    parser.add_argument("--array", default="q_ss_and_elm_perp",
                        help="cell array to reduce, in MW/m^2")
    parser.add_argument("--skip-smardda", action="store_true",
                        help="use the GROUND_TRUTH table instead of re-reading 175 MB")
    args = parser.parse_args()

    key = (args.component, args.shift)
    pattern = COMPONENTS[args.component]["result_pattern"]
    smardda_path = args.smardda or SMARDDA_RESULTS / pattern.format(shift=args.shift)

    print(f"component  : {args.component}")
    print(f"shift      : {args.shift} cm")
    print(f"array      : {args.array} [MW/m^2]")
    print(f"riptrace   : {args.riptrace}")
    print(f"SMARDDA    : {'(GROUND_TRUTH table)' if args.skip_smardda else smardda_path}")

    rip = read_mesh_and_cell_arrays(args.riptrace, {args.array})
    # riptrace works in metres.
    rip_stats = reduce_map(rip["nodes"], rip["cells"], rip[args.array], 1.0)

    if args.skip_smardda:
        if key not in GROUND_TRUTH:
            raise SystemExit(f"no GROUND_TRUTH entry for {key}; drop --skip-smardda")
        smardda_stats = dict(GROUND_TRUTH[key])
        smardda_stats.setdefault("loaded_cells", 0.0)
        smardda_stats.setdefault("cells", 0.0)
    else:
        sm = read_mesh_and_cell_arrays(smardda_path, {args.array})
        blocks = int(sm[f"{args.array}__blocks"][0])
        print(f"SMARDDA    : {blocks} block(s) of {args.array!r}; the last one is used")
        # SMARDDA geometry is in millimetres.
        smardda_stats = reduce_map(sm["nodes"], sm["cells"], sm[args.array], 1e-3)

    print()
    for line in table([
            ("peak q_perp [MW/m^2]", smardda_stats["peak_mw_m2"], rip_stats["peak_mw_m2"]),
            ("deposited power [kW]", smardda_stats["power_kw"], rip_stats["power_kw"]),
            ("wetted area [m^2]", smardda_stats["wetted_m2"], rip_stats["wetted_m2"]),
            ("total area [m^2]", smardda_stats["total_m2"], rip_stats["total_m2"]),
            ("loaded cells", smardda_stats["loaded_cells"], rip_stats["loaded_cells"]),
    ]):
        print(line)
    wetted_frac = 100 * rip_stats["wetted_m2"] / max(rip_stats["total_m2"], 1e-30)
    sm_frac = 100 * smardda_stats["wetted_m2"] / max(smardda_stats["total_m2"], 1e-30)
    print(f"\nwetted fraction: SMARDDA {sm_frac:.2f} %, riptrace {wetted_frac:.2f} %")

    if args.component == "icrh_antenna":
        mask = faraday_screen_mask(rip["nodes"], rip["cells"])
        screen = reduce_map(rip["nodes"], rip["cells"], rip[args.array], 1.0, mask)
        print(f"\nFaraday screen box R > {FARADAY_SCREEN_BOX['r_min']} m, "
              f"Z in [{FARADAY_SCREEN_BOX['z_min']}, {FARADAY_SCREEN_BOX['z_max']}] m")
        for line in table([
                ("loaded cells", float(FARADAY_SCREEN_TRUTH["cells"]),
                 screen["loaded_cells"]),
                ("deposited power [kW]", FARADAY_SCREEN_TRUTH["power_kw"],
                 screen["power_kw"]),
                ("peak q_perp [MW/m^2]", FARADAY_SCREEN_TRUTH["peak_mw_m2"],
                 screen["peak_mw_m2"]),
        ]):
            print(line)
        print(f"cells in the box: {int(screen['cells'])}")


if __name__ == "__main__":
    main()
