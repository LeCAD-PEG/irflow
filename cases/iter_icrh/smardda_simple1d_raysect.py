"""ITER ICRH antenna: SMARDDA heat flux -> simple1d thermal model -> raysect IR camera.

The field line tracing was run separately with SMARDDA, for a baseline equilibrium and for
equilibria whose separatrix is shifted outwards by up to 10 cm. ``make_target.py`` merges its
two result files (first wall panels 8-18 and the ICRH antenna) of one shift into a single
heat flux surface, which irflow's ``gyrohit`` backend reads unchanged.

    python make_target.py --shift 10
    python smardda_simple1d_raysect.py --shift 10

The load
--------
``q_ss_and_elm_perp``: the inter-ELM steady heat flux plus the ELM load averaged over the ELM
cycle (0.6 MJ per ELM at 33 Hz). It is a **steady** load, not an instantaneous ELM pulse, so
the thermal model is run to steady state and there is exactly one temperature field and one
camera image per shift.

The thermal model
-----------------
One tungsten slab per heat flux triangle, 25 mm thick by default (``--thickness``), with the
110 C coolant temperature held at its back. Steady state is then analytic,
``T = T_coolant + q L / k``: 1.546 MW/m^2 through 25 mm of tungsten (k = 174 W/(m K)) is
222 K, so the baseline peak surface temperature should be about 605 K. Triangles that take no
heat flux stay at 110 C by themselves.

The optical step
----------------
Configured by :mod:`optical` (``optical.optical_config``), which owns the camera, the material
and the render settings. Everything in the frame is grey tungsten with band emissivity 0.12 in
3-5 um and a **specular** reflection, and the image is inverted with ``assumed_emissivity``
1.0, i.e. it is a brightness temperature, not a true temperature. Those are the bulk-tungsten
values and the radiometric convention of ``cases/west/WEST_IR_REFERENCE.md`` (section 9,
"Transferring to ITER"), applied here to the ITER monoblocks; see :mod:`optical` for why a
perfect mirror stands in for the measured narrow specular lobe, and for the known downward
bias of the reflected term in this bare 35 deg sector.
``--optical preview`` is a cheap 32x40 smoke test of the wiring (one sample per pixel, no
reflections); ``--optical full`` is the production render. The driver adds
``temperature_source = "cell"``: the surface emits at simple1d's own per-triangle temperature
rather than at node values averaged over the surrounding triangles, which keeps the peak.

The enclosure
-------------
``--enclosure shell`` (the default) surrounds the sector with the coarse closed shell of
:mod:`make_enclosure`, as grey tungsten at the coolant temperature. Without it the two
SMARDDA bodies float in a cold void and the 88 %-reflective surface has nothing to reflect,
which biases the whole image ~45 K low. ``--enclosure none`` keeps that cold-void case
reproducible as the explicit lower bracket. See :func:`reflections_for` for why the two
cases need different ``max_reflections``.

Overriding the optical settings
-------------------------------
``--pixels NX NY``, ``--emissivity``, ``--pixel-samples`` and ``--max-reflections`` override
what :mod:`optical` builds, so a sweep needs no edit to that module. ``--emissivity`` changes
the **reflectivity** of the whole scene (reflectivity = 1 - emissivity for a grey material):
it is applied to the target surface *and* to the enclosure shell, which is the same tungsten.
``assumed_emissivity`` is deliberately **not** tied to it and stays 1.0, so every image remains
a brightness temperature on the same scale. Lowering the emissivity makes the cavity
reverberate longer, so ``max_reflections`` is derived from it by :func:`reflections_for`
unless given explicitly -- see there.
"""

from __future__ import annotations

import argparse
import math
from typing import Any

import optical
from make_enclosure import enclosure_file
from make_target import ALL_SHIFTS, target_file

from irflow import FieldLineTracing, IRFlow, OpticalModel, ThermalModel

ROOT_DIR = "/scratch/users/brankm/irflow_studies"

COOLANT_TEMPERATURE = 383.15  # [K], 110 C: the coolant below the plasma-facing surface
DEFAULT_THICKNESS_MM = 25.0  # [mm], midpoint of the 20-30 mm the user quoted

#: Temperature of the enclosure wall [K]. **ASSUMPTION**: the shell is not part of the
#: thermal model, so it is held at the same 110 C coolant temperature as the back face of the
#: slabs, i.e. an unloaded water-cooled surface. The real vessel in-between the panels is
#: warmer; this is the conservative (cold) choice.
WALL_TEMPERATURE = COOLANT_TEMPERATURE

#: Fraction of the closed-cavity radiance a render must reach before it is trusted. With the
#: enclosure CLOSED, ``optical.MAX_REFLECTIONS`` (5) is far too small: in a closed isothermal
#: cavity of emissivity eps the background reads
#:     L(N) = [1 - (1 - eps)^(N+1)] * B(T_wall),
#: because a ray that is still alive after N bounces returns zero. With eps = 0.12 and
#: T_wall = 383.15 K that inverts to a brightness temperature of
#:     307.9 / 357.7 / 371.3 / 380.1 / 382.3 / 383.1 K at N = 0 / 5 / 10 / 20 / 30 / 60,
#: and the renders reproduced it (357.7 / 371.0 / 378.6 / 380.3 K measured at N = 5/10/20/30).
#: 0.99 leaves the background 0.4 K below the converged cavity value at any emissivity, which
#: is well inside the +-13 K run-to-run scatter of the hot spot. **N must be re-derived for
#: every emissivity**: the earlier hand-picked N = 30 reaches 0.981 at eps 0.12 but only 0.611
#: at eps 0.03, which would read the background 20 K too cold.
CAVITY_COVERAGE = 0.99

# Tungsten, constant properties
MATERIAL_TUNGSTEN = {
    "density": {"type": "constant", "value": 19250},  # [kg/m^3]
    "heat_capacity": {"type": "constant", "value": 132},  # [J/(kg K)]
    "heat_conductivity": {"type": "constant", "value": 174},  # [W/(m K)]
}


def thermal_config(thickness_mm: float) -> dict[str, Any]:
    """simple1d config: a steady tungsten slab held at the coolant temperature at its back."""
    return {
        "thickness": 1e-3 * thickness_mm,  # [m]
        "material_properties": MATERIAL_TUNGSTEN,
        "back_boundary": {"type": "temperature", "value": COOLANT_TEMPERATURE},
        "initial_temperature": COOLANT_TEMPERATURE,
        "unused_node_temperature": COOLANT_TEMPERATURE,
        "time_stepping": {"type": "steady"},
    }


def materials_with(emissivity: float) -> dict[str, dict[str, Any]]:
    """The case material (``optical.MATERIALS``) with its grey emissivity replaced.

    Reflectivity is 1 - emissivity for a grey material, so this is the knob that sets how
    reflective the scene is. The reflection model (rough specular, 8 deg lobe) is untouched.
    """
    return {
        name: {**spec, "emissivity": emissivity} for name, spec in optical.MATERIALS.items()
    }


def scene_components(enclosure: str) -> list[dict[str, Any]]:
    """raysect ``scene`` geometry: nothing, or the closed shell as grey tungsten.

    The shell refers to the case material by name (``optical.SURFACE_MATERIAL``), so it picks
    up whatever emissivity :func:`materials_with` put in the ``materials`` dict: an
    **assumption** that the surrounding wall is the same tungsten as the panels, and the reason
    a swept emissivity changes the wall and the panels together.
    """
    if enclosure == "none":
        return []
    return [
        {
            "mesh": str(enclosure_file()),
            "material": optical.SURFACE_MATERIAL,
            "temperature": WALL_TEMPERATURE,
        }
    ]


def reflections_for(enclosure: str, emissivity: float,
                    coverage: float = CAVITY_COVERAGE) -> int:
    """``max_reflections``: ``optical.MAX_REFLECTIONS`` in the open sector, derived when closed.

    Closed, the smallest N with ``1 - (1 - eps)^(N+1) >= coverage`` is used, i.e. the image
    reaches ``coverage`` of the closed-cavity radiance. That is 36 / 55 / 89 / 151 bounces at
    eps 0.12 / 0.08 / 0.05 / 0.03: the cost of a reflective surface grows as the surface gets
    more reflective. Derived here rather than in :mod:`optical` because it is a property of
    *this* driver's scene, not of the camera or material setup.

    **The render does not actually reach B(T_wall).** Held isothermal at 383.15 K, this scene
    plateaus ~4.6 K (eps 0.12) to ~16 K (eps 0.03) below it however large N is, which fits a
    radiance loss of ~1.2 % per bounce on top of absorption (1.11 / 1.27 / 1.29 % measured at
    eps 0.12 / 0.05 / 0.03). A bare sphere leaks less (~1.6 K) than this faceted shell, so it
    looks like rays lost at grazing incidence on flat facets -- a property of the raysect
    backend, not of this case. The leak makes convergence *faster*, so these N are still
    >= 99.4 % converged; they converge to a background that is too cold.
    """
    if enclosure == "none":
        return optical.MAX_REFLECTIONS
    return math.ceil(math.log1p(-coverage) / math.log1p(-emissivity)) - 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shift", type=int, choices=ALL_SHIFTS, default=0,
                        help="separatrix shift [cm] of the equilibrium")
    parser.add_argument("--thickness", type=float, default=DEFAULT_THICKNESS_MM,
                        help="tungsten slab thickness [mm]")
    parser.add_argument("--optical", choices=("off", "preview", "full"), default="preview",
                        help="skip the render, run a cheap 32x40 smoke test, or render in full")
    parser.add_argument("--processes", type=int, default=2,
                        help="raysect worker processes; set it to the cores of the Slurm job")
    parser.add_argument("--enclosure", choices=("none", "shell"), default="shell",
                        help="surround the sector with the coarse closed shell, or leave the "
                             "cold void (the lower bracket)")
    parser.add_argument("--pixels", nargs=2, type=int, metavar=("NX", "NY"),
                        default=list(optical.PIXELS),
                        help="detector size in pixels, columns then rows "
                             f"(default {optical.PIXELS[0]} {optical.PIXELS[1]})")
    parser.add_argument("--emissivity", type=float, default=optical.TUNGSTEN_EMISSIVITY,
                        help="grey band emissivity of every surface in the frame; the "
                             "reflectivity is 1 - this (default "
                             f"{optical.TUNGSTEN_EMISSIVITY}). The inversion emissivity stays "
                             "1.0, i.e. the image is always a brightness temperature")
    parser.add_argument("--pixel-samples", type=int, default=optical.PIXEL_SAMPLES,
                        help=f"rays per pixel (default {optical.PIXEL_SAMPLES})")
    parser.add_argument("--max-reflections", type=int, default=None,
                        help="reflections followed per ray; by default derived from the "
                             "emissivity and the enclosure, see reflections_for()")
    parser.add_argument("--tag", default="",
                        help="extra suffix for the case directory, to keep runs apart")
    args = parser.parse_args()

    reflections = (args.max_reflections if args.max_reflections is not None
                   else reflections_for(args.enclosure, args.emissivity))

    flt = FieldLineTracing(
        name=f"iter_icrh_shift{args.shift}cm_smardda",
        enabled=True,
        backend_code="gyrohit",
        config={"target_mesh_path": str(target_file(args.shift)), "target_mesh_type": "vtk"},
    )
    thermal = ThermalModel(
        name=f"iter_icrh_shift{args.shift}cm_simple1d",
        enabled=True,
        backend_code="simple1d",
        config=thermal_config(args.thickness),
    )
    steps = [flt, thermal]
    if args.optical != "off":
        preview = args.optical == "preview"
        config = {
            **optical.optical_config(
                processes=args.processes,
                camera={**optical.CAMERA, "pixels": list(args.pixels)},
                materials=materials_with(args.emissivity),
                preview=preview,
            ),
            # simple1d solves one slab per triangle, so take its per-triangle temperatures:
            # the node values average over the surrounding triangles and smooth the narrow
            # peak on the antenna away (several tens of K here).
            "temperature_source": "cell",
            "scene": scene_components(args.enclosure),
        }
        # The preview is a smoke test and keeps its own cheap settings (1 sample, no
        # reflections, a quarter of the pixels each way).
        if not preview:
            config["pixel_samples"] = args.pixel_samples
            config["max_reflections"] = reflections
        steps.append(
            OpticalModel(
                name=f"iter_icrh_shift{args.shift}cm_ir_camera",
                enabled=True,
                backend_code="raysect",
                config=config,
            )
        )
        print(f"optical: {args.pixels[0]} x {args.pixels[1]} px, emissivity "
              f"{args.emissivity:g} (reflectivity {1.0 - args.emissivity:g}), "
              f"max_reflections {reflections}, pixel_samples {args.pixel_samples}, "
              f"assumed_emissivity {optical.ASSUMED_EMISSIVITY:g}", flush=True)

    thickness = "" if args.thickness == DEFAULT_THICKNESS_MM else f"_{args.thickness:g}mm"
    suffix = "_preview" if args.optical == "preview" else ""
    enclosed = "_enclosed" if args.enclosure == "shell" else ""
    # Keep a sweep's runs apart, and off the existing default-setting ones.
    optics = ""
    if args.optical != "off" and (
        args.emissivity != optical.TUNGSTEN_EMISSIVITY or list(args.pixels) != optical.PIXELS
        or args.max_reflections is not None
    ):
        optics = f"_eps{args.emissivity:g}_{args.pixels[0]}x{args.pixels[1]}_N{reflections}"
    tag = f"_{args.tag}" if args.tag else ""
    IRFlow(
        case_name=f"ITER_ICRH_shift{args.shift}cm{thickness}{enclosed}{optics}{suffix}{tag}",
        root_dir=ROOT_DIR,
        steps=steps,
        overwrite=True,
    ).run()


if __name__ == "__main__":
    main()
