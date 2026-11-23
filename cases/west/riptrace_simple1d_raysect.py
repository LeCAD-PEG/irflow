"""WEST: riptrace heat flux -> simple1d thermal model -> raysect IR camera.

The field line tracing was run separately (riptrace studies, 1 MW into the SOL);
``make_target.py`` merges its per-component maps into the single heat flux surface this case
starts from. The thermal model is one tungsten slab per heat flux triangle, 10 mm thick, with
the coolant temperature of 110 C held at its back; triangles that take no heat flux therefore
stay at 110 C.

    python riptrace_simple1d_raysect.py --equilibrium west_limiter

``west_limiter`` is the limiter configuration, where the ICRH Q6A bumpers are the dominant
load and the divertor is a far-SOL component; ``sn5358`` is the diverted shot, where the
lower divertor carries the strike point and the antenna is not in the mesh set.
``west_limiter_fullwall`` is the limiter configuration re-traced against the whole WEST first
wall (``run_riptrace_fullwall.py``), which is the physically meaningful one: the other ICRF
antennas and the protections then intercept the power that otherwise all lands on Q6A, and
the LCFS is set by the full geometry rather than by the four traced components.

One image per thermal time step: 21 images in ``<case>/OpticalModel/images.pvd``.
"""

import argparse
from pathlib import Path

from make_target import EQUILIBRIA, target_file

from irflow import IRFlow, OpticalModel, ThermalModel

ROOT_DIR = "/scratch/users/brankm/irflow_studies"

COOLANT_TEMPERATURE = 383.15  # [K], 110 C: coolant far below the plasma-facing surface
# Processes for raysect; must match the cores of the Slurm job this runs in.
PROCESSES = 4

DATA = Path(__file__).resolve().parent / "data"

# Components in the camera's field of view that the SOL model puts no power on: they lie
# 86-173 mm outside the LCFS, where exp(-dr/lambda_q) < 1e-9. They are not traced; they
# occlude and emit at the coolant temperature. Together they cover most of the image
# (lfs_protection 42 %, icrf_a1w 37 %, and A1W at 2.24 m is the nearest thing in view).
# A2W, A3W and the outer bumpers are outside the field of view, but with specular reflections
# switched on they still contribute: they close the enclosure, so rays bouncing off the
# visible surfaces land on real geometry instead of escaping into a cold void.
SCENE_COMPONENTS = {
    "hcs_9000_01_01_icrf_a1w_simp": "w_coated",
    "hcs_9000_01_02_icrf_a2w_simp": "w_coated",
    "hcs_9000_01_03_icrf_a3w_simp": "w_coated",
    "lfs_protection_simp_complet": "steel",
    "hfs_protection_simp_complet": "steel",
    "inner_bumpers_simp": "w_coated",
    "ivp_3206_outer_bumpers1": "w_coated",
    "ivp_3207_lower_protection_panel": "steel",
    "ivp_3204_protect_ripple_jonction_complet": "steel",
    "vvc_vacuum_vessel_simp": "steel",
}

# The camera of west_camera_setup_1.png, a ParaView camera dialog: Position -> position,
# Focal Point -> look_at, View Up -> up. ParaView's "View Angle" is the vertical field of
# view; the image is square, so it is the horizontal one as well, which is what irflow's
# pinhole 'fov' means for a square image. Focal Distance 0 and Focal Disk 1 are ParaView's
# depth-of-field settings, which do not apply to an ideal pinhole.
# It looks inwards and slightly down from R = 5.29 m, Z = 0.63 m, with the ICRH Q6A bumpers
# 0.9 deg off its axis at about 6.4 m.
# The dialog's Position is at R = 5.29 m, outside the vacuum vessel (R <= 3.41 m): ParaView
# treats it as a viewpoint and ignores the wall, a ray tracer does not. The camera is slid
# 2.95 m along its own viewing axis to R = 3.003 m, Z = 0.192 m, phi = 31.2 deg, just inside
# the vessel, keeping the same aim point (R = 2.41 m, inside the plasma) so that it looks
# across to the far side. The field of view is widened to 60 deg, closer to the wide-angle
# experimental view.
CAMERA = {
    "type": "pinhole",
    "position": [2.56763, 1.55777, 0.19147],  # [m]
    "look_at": [2.39198, -0.313289, -0.0884933],  # [m]
    "up": [-0.0397924, -0.144237, 0.988743],
    "fov": 60.0,  # [deg]
    "pixels": [200, 200],  # (nx, ny)
}

# Tungsten, constant properties near room temperature
material_tungsten = {
    "density": {"type": "constant", "value": 19250},  # [kg/m^3]
    "heat_capacity": {"type": "constant", "value": 132},  # [J/(kg K)]
    "heat_conductivity": {"type": "constant", "value": 174},  # [W/(m K)]
}

config_tm = {
    "thickness": 0.010,  # [m]
    "material_properties": material_tungsten,
    "back_boundary": {"type": "temperature", "value": COOLANT_TEMPERATURE},
    "initial_temperature": COOLANT_TEMPERATURE,
    "unused_node_temperature": COOLANT_TEMPERATURE,
    # One camera image per thermal time step: 21 images from 0 to 5 s. The slab's diffusion
    # time L^2 rho c / k is about 1.4 s, so the last images are close to steady state.
    "time_stepping": {"type": "transient", "time_step": 0.25, "end_time": 5.0},
    "n_points": 51,
}

# Optical model set up from the WEST literature the user collected (see CLAUDE.md):
#
# - Band: the wide-angle tangential view of pulse 55210 works near 4.3 um, not over a flat
#   3-5 um band (the divertor/antenna endoscopes are the ones at 3.9 um +- 100 nm). No filter
#   transmission curve was found, so the band is treated as flat over 4.3-4.4 um.
# - Materials: grey, not raysect's Fresnel tungsten. The Fresnel model assumes optically
#   smooth surfaces, which WEST divertor parts (Ra > 1 um) are not, and its room-temperature
#   n, k give eps ~ 0.026, far below measurement. Measured/CEA values near 4 um:
#   W-coated graphite 0.15 (0.12 at the strike point after exposure), W-coated CuCrZr 0.1,
#   W-coated CFC antenna bumpers 0.15-0.16, steel wall and vessel 0.3. All measurements start
#   at 200 C, so values at 110-260 C are an extrapolation.
# - Reflection: specular. Measurements describe a Gaussian lobe narrower than 10 deg about the
#   specular direction, so 'rough_specular' with lobe_fwhm 8 deg is used (a perfect mirror
#   over-sharpens the reflected features).
#   CEA attribute the upper-divertor features in this very view to specular reflection.
# - assumed_emissivity 1.0: WEST converts to temperature with emissivity 1 and no reflection
#   correction (luminance / black-body temperature), so this makes the synthetic image
#   directly comparable to the published brightness-temperature maps.
# - Optics transmission is not applied: WEST calibrates against laboratory black bodies
#   including the endoscope optics and windows, so it is already divided out.
MATERIALS = {
    "w_coated": {"type": "grey", "emissivity": 0.15, "reflection": "rough_specular",
                 "lobe_fwhm": 8.0},
    "steel": {"type": "grey", "emissivity": 0.3, "reflection": "rough_specular",
              "lobe_fwhm": 8.0},
}

config_optical = {
    "camera": CAMERA,
    "materials": MATERIALS,
    "surface_material": "w_coated",
    "assumed_emissivity": 1.0,
    "wavelength_range": [4300.0, 4400.0],  # [nm], wide-angle view near 4.3 um
    "pixel_samples": 20,  # the lobe is sampled with one ray per hit
    "max_reflections": 5,  # specular reflections are cheap and not noisy
    "spectral_bins": 10,
    "processes": PROCESSES,
    # simple1d solves per triangle; the node values average neighbours and smooth a narrow
    # strike-point peak (603 K per triangle against 535 K per node on this mesh).
    "temperature_source": "cell",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equilibrium", choices=sorted(EQUILIBRIA), default="west_limiter")
    parser.add_argument("--ploss", type=float, default=1.0, help="SOL power [MW]")
    args = parser.parse_args()
    suffix = "" if args.ploss == 1.0 else f"_P{args.ploss:g}MW"

    tm_case = ThermalModel(
        name=f"west_{args.equilibrium}_simple1d",
        enabled=True,
        backend_code="simple1d",
        config=config_tm,
        input_data=str(target_file(args.equilibrium, args.ploss)),
    )
    optical = dict(config_optical)
    if args.equilibrium in ("west_limiter_fov", "sn5358_retracted"):
        optical["scene"] = [
            {"mesh": str(DATA / f"{stem}.vtk"), "material": material,
             "temperature": COOLANT_TEMPERATURE}
            for stem, material in SCENE_COMPONENTS.items()
        ]
    optical_case = OpticalModel(
        name=f"west_{args.equilibrium}{suffix}_ir_camera",
        enabled=True,
        backend_code="raysect",
        config=optical,
    )
    IRFlow(
        case_name=f"WEST_{args.equilibrium}{suffix}_ir_images",
        root_dir=ROOT_DIR,
        steps=[tm_case, optical_case],
        overwrite=True,
    ).run()


if __name__ == "__main__":
    main()
