"""Optical (raysect) configuration of the ITER ICRH-antenna IR case.

This module owns only the optical step. It exports, for the chain driver to import:

- ``CAMERA``: the camera config dict of the :class:`~irflow.steps.optical_model.OpticalModel`
  step (an invented ideal pinhole, see below).
- ``WIDE_CAMERA``: same pinhole position, wide angle, for all first wall rows in the sector.
- ``MATERIALS``: the ``materials`` config, a grey tungsten that overrides irflow's built-in
  Fresnel ``"tungsten"`` under the same name, so that the default ``surface_material`` and any
  ``scene`` component using ``"tungsten"`` pick it up automatically. It is an alias of
  ``MATERIALS_ROUGH_SPECULAR``; ``MATERIALS_MIRROR`` (perfect mirror) and ``MATERIALS_DIFFUSE``
  are kept as comparison variants and are *not* the default.
- ``OPTICAL_CONFIG`` / :func:`optical_config`: the complete step config, for convenience.

The material and the radiometric convention follow ``cases/west/WEST_IR_REFERENCE.md``
(section 9, "Transferring to ITER"): grey bulk tungsten eps = 0.12, reflection into a narrow
lobe about the mirror direction (``rough_specular``, FWHM 8 deg), flat 3-5 um band, and the
image inverted as a brightness temperature. Read "The material", "Brightness temperature" and
"The missing enclosure" below before using any number that comes out of this camera.

The geometry it is aimed at
---------------------------
Everything below is **measured on the prepared target surface** (the merged ICRH antenna +
first wall panel surface of the shift = 10 cm case, 819 492 triangles / 420 854 nodes,
``body_id`` 1 = antenna, 0 = panels), not taken from drawings:

======================  ===================  =====================  ==================
region                  R [m]                phi [deg]              Z [m]
======================  ===================  =====================  ==================
ICRH antenna            8.275 .. 8.433       -5.44 .. +5.44         -0.370 .. +1.631
first wall rows 8-18    4.233 .. 8.448       +2.02 .. +29.89        -3.105 .. +4.856
======================  ===================  =====================  ==================

The mesh is a **~35 deg toroidal sector, not a torus**: there is no geometry outside
phi = -5.44 .. +29.90 deg, and *all* panels are at positive phi. A camera outside that wedge
sees nothing (an earlier version of this file sat at phi = -60 deg and a test render hit only
34 % of its pixels). Both the camera and its whole field of view are therefore kept inside the
meshed sector.

Heat load of the 10 cm case, from the same surface:

- ICRH peak 2.3055 MW/m2 at R 8.344, phi +5.40, Z -0.089; load over phi -5.4..+5.4,
  Z -0.24..+1.43.
- panel peak 2.0775 MW/m2 at R 8.424, phi +14.39, Z +0.370: a midplane patch at
  R 8.36..8.43, phi 14.2..14.4, Z -0.13..+0.52, i.e. only ~9 deg toroidally from the antenna
  hot spot and in the same R/Z band.
- three further loaded panel patches sit at the **top** of the sector (R 4.3..4.9,
  Z +4.33..+4.73, phi 11.5..27.1). They cannot share a frame with the antenna in a narrow
  view; that is what ``WIDE_CAMERA`` is for.
- the power-weighted centroid of the panel load (Z ~ 2.25 m) lies in empty space between
  those patches and is deliberately *not* used as an aim point.

Why the camera looks from **below** the midplane
------------------------------------------------
The loaded ICRH cells are not on the inboard-facing front of the Faraday screen: their normals
are almost purely vertical (mean |n_z| = 0.993). They are the horizontal ledges of the screen
bars. 66 % of the loaded ICRH power -- including the 2.3055 MW/m2 peak at Z = -0.089 -- sits on
**down**-facing ledges, the rest on up-facing ones at Z = +1.00..1.38. No single camera can see
both: the camera is placed below the antenna midplane so that the hotter, down-facing majority
is seen front-on. Measured from the chosen position, 65 % of the loaded ICRH power and 100 % of
the loaded midplane panel power is visible front-on, with nothing in between to block it
(checked ray by ray against the real surface, see ``report`` below).

The camera
----------
ITER has no commissioned IR camera and no calibration, so this is an **invented ideal pinhole
camera**, modelled on the published Equatorial Wide Angle Viewing System (E-WAVS) *narrow
heating-antenna view*: 3-5 um band, about 12 mm/pixel on the antenna (Kocan, Aumeunier et al.,
Fusion Eng. Des. 215, 2025). What is borrowed is the band and the idea of a narrow view of one
antenna, not the published 21.5 x 26.9 deg field of view: the real pinhole sits in a port plug
several metres further away, while this one is 4.2 m from the antenna, so the same solid angle
would frame far less. Here the field of view follows from the geometry that has to be in frame
(44 deg, see ``FOV``) and the detector is 640 x 512, i.e. 1.26 mrad = 5.3 mm/pixel on the
antenna.

**The camera is inside the vacuum vessel**, 1.30 m clear of the nearest triangle of the real
surface. The real E-WAVS pinhole sits in the port plug behind an aperture in the blanket shield
module; our mesh has no such aperture, so a camera at the true pinhole radius would look at the
back of a panel. Putting it on the plasma side is the ray-tracing equivalent of looking through
the aperture. (This is the trap that ruined the first WEST render: a ParaView viewpoint outside
the wall -- ParaView ignores the wall, a ray tracer does not.)

The aim point is the midpoint of the two *visible* load centroids, the antenna's and the
midplane panel patch's: R 8.304, phi +6.61, Z +0.308. With fov = 44 deg the frame holds the
complete antenna body, all of the visible antenna load and all of the visible midplane panel
load, with a 9 % angular margin.

What a render of this view actually gives
-----------------------------------------
Measured on the real surface with the heat flux of the 10 cm case converted to a temperature by
a 1D slab (T = 383.15 K + q * 1.4356e-4 m2K/W, which reproduces the thermal model's 714.1 K /
681.4 K peaks), at the settings below: 1280 x 1024 px, ``pixel_samples`` 10,
``max_reflections`` 5, grey tungsten eps = 0.12 with the 8 deg reflection lobe, inverted with
``assumed_emissivity`` 1.0.

- 59.0 % of the pixels see geometry (an independent ray cast of the pixel centres against the
  same mesh gives 57.8 %, the difference being pixels only partly covered). The rest are the
  open end of the sector beyond the antenna and -- inside the antenna outline -- the gaps
  between the Faraday screen bars, where a ray leaves through the screen into the unmeshed port
  cavity and returns nothing. Those pixels get apparent T = NaN, and partly covered pixels read
  *below* the background (down to 253 K), which is a mesh-completeness artefact, not physics:
  the model has no port cavity, no vessel behind the antenna and no background radiation.
- the image is a **brightness temperature** map, so every value in it is far below the true
  surface temperature (see "The material" for the conversion). Numbers: median 307.9 K,
  5-95 % 307.9-345.0 K, maximum 492.1 K; 5305 pixels above 400 K, 1771 above 450 K (the
  perfect mirror gave 307.9 K, 307.9-345.3 K, 494.7 K, 5248 and 1791 -- the lobe changes
  nothing that is not inside the Monte Carlo noise, see "The material"). The
  isothermal 383.15 K background reads 307.9 K, which is *exactly* the analytic brightness
  temperature of a 0.12-emissivity surface radiating into a cold void -- the check that
  validates the radiometry of the whole chain independently of raysect.
- both hot spots are in frame and both are the brightest things in the image: the panel hot
  spot (surface 681.4 K) reads 485 K at column 179, row 308 against 485.1 K analytic, the ICRH
  hot spot (surface 714.1 K) reads 470-496 K at column 690, row 724 against 502.3 K analytic.
- the ICRH reading moves by about +-13 K between otherwise identical runs: its >50 %-of-peak
  band is 150 cm2 of thin horizontal ledges seen at |cos| ~ 0.46 and its hottest cells are
  ~1.3 mm across, so the value depends on where the jittered subpixel samples land. No camera
  placement fixes that (a scan of seven positions gave 9-13 pixels of projected area at
  12 mm/pixel); only pixels do, hence the oversampled detector.

``WIDE_CAMERA`` rendered the same way, but with the earlier perfect mirror and not re-measured
since (512 x 512, fov 90): 30.1 s on 2 cores, 33.4 % of the
pixels on geometry, apparent 252.6-480.1 K, the whole antenna in frame at columns 247-344 /
rows 299-456 and 72 % of the panel cells in frame, including the three loaded top patches. At
12.5 mm/pixel it reads the panel hot spot as 480 K and the ICRH one as only 411 K: it is an
overview, not a measurement of the antenna.

How this was checked
--------------------
Every number above was measured against the real prepared surface, not against a synthetic
shell (an earlier version of this file was aimed with a hand-drawn poloidal contour closed by a
fictitious inboard wall, which cannot be trusted and was thrown away). The tools live outside
the repository, in ``/scratch/users/brankm/iter_icrh_aim/``: ``aim_real.py`` (vtkOBBTree ray
casts, clearance and chord tests on the real mesh), ``scan_strict.py`` and ``choose.py``
(position scan and framing), ``resolve.py`` (projected pixel area of each hot band),
``map_fov.py`` (per-pixel body map), ``smoke_real.py`` and ``final_render.py`` (renders),
``escape.py`` (bounce-by-bounce escape fractions and the radiance deficit of the open sector),
``measure_material.py`` (the sample-count, reflection-count and mirror-vs-diffuse sweeps) and
``measure_rough.py`` (the rough-specular cost and image comparison quoted below).
The ray-cast pixel map and the raysect render agree on the hit fraction to
within 2 points, and the hot pixels land within ~2 px of what :func:`pixel_of` predicts, which
is what validates the projection convention used here against raysect's own camera. The
surface temperature used in all of those renders is a stand-in 1D slab, not the thermal model.

The material
------------
Everything in the frame is rendered as **grey tungsten, emissivity 0.12, rough specular with a
lobe FWHM of 8 deg** (reflectivity 0.88). Every choice follows ``cases/west/WEST_IR_REFERENCE.md``,
which collects the measured optical data of tungsten plasma-facing components near 4 um; its
section 9 says which items transfer to ITER.

*Emissivity 0.12.* ITER's plasma-facing units are **bulk tungsten monoblocks**, so the
W-coated graphite / CFC / CuCrZr values of WEST (0.1-0.16) do not apply -- they are
coating-specific. The bulk-W data are: Ruset 0.09 -> 0.12 rising with temperature, and
Aumeunier (2021, bulk W at Ra = 2000 nm, ~4.3 um) about 0.10 at 200 degC, 0.13 at 500 degC,
0.16 at 800 degC. Our surface spans 110-441 degC, so **0.12 is the defensible single grey
value and 0.09-0.16 is the honest uncertainty band**. Two warnings come with it: every one of
those datasets *starts at 200 degC*, so the 110 degC background is an extrapolation, and
surface state dominates everything else -- ITER-grade blocks have been measured from 0.05 to
0.85 within 12 mm across an erosion/deposition boundary, and it changes within a few pulses.

*Rough specular, lobe FWHM 8 deg.* Aumeunier (2021) measured the BRDF of bulk tungsten near
4.3 um at 15, 30, 45 and 60 deg incidence: a sharp peak at the mirror direction with a FWHM of
order **5-10 deg**, widening with roughness, and CEA attribute features in the WEST wide-angle
view to specular reflection (WEST_IR_REFERENCE.md section 4). **8 deg is the midpoint of that
measured range**; no roughness figure for ITER's monoblocks is available to pick a value inside
it, so 5-10 deg is the honest band. Section 4 of the same document calls a narrow-lobe
rough-specular (microfacet) material "the better model" than a perfect mirror, so this
supersedes the mirror approximation this case used while irflow had no such material.
``MATERIALS_MIRROR`` (the zero-width limit, what was used before) and ``MATERIALS_DIFFUSE``
(the hemisphere-wide limit, the other extreme of the published WEST comparison) are kept for
comparison.

**The three reflection models are nearly indistinguishable in this scene, and that is a
statement about the scene, not about the material.** The sector is open: almost no reflected ray
finds another surface (next section), so the reflection model has next to nothing to act on.
Measured differences on this camera, over the pixels both images see: the 8 deg lobe against the
mirror is **mean +0.19 K, rms 3.9 K** at 10 samples and +0.21 K, rms 3.1 K at 32; diffuse
against the lobe is mean -2.5 K, rms 5.2 K. The rms between *the same* material at 10 and at
32 samples is 3.1 K, so the lobe-versus-mirror difference is entirely inside the sampling noise
and only the diffuse case is distinguishable at all. The material is now the physically right
one; it cannot show its value until the enclosure is closed, and the small difference measured
here is **not** a validation of it.

*Not Fresnel.* Irflow's built-in ``"tungsten"`` (Fresnel from raysect's smooth,
room-temperature n, k) is deliberately overridden under its own name. A Fresnel model is valid
only for optically smooth surfaces; it gives eps ~ 0.026 in 3-5 um, 4-10 times below every
measurement, and its emissivity is strongly angle dependent, which made an isothermal WEST
surface span 320-450 K in the image. A grey Lambertian emitter is also what CEA use (a cos^n
fit gave n = 1.5 but n = 1 was used in the simulation).

*Band 3000-5000 nm, flat.* WEST's 3.9 um and 4.3 um filters are its own choices and do not
transfer; ITER's E-WAVS works in the 3-5 um band. No ITER filter curve or transmission is
known, so the band is flat and no optics transmission is applied.

Brightness temperature: ``assumed_emissivity`` = 1.0
----------------------------------------------------
The image is inverted as if the surface were a black body, i.e. it is a **brightness
(luminance) temperature** map. This is the WEST convention and it is what makes a synthetic
image directly comparable with a published apparent-temperature map, but **no ITER analysis
convention is established** -- the reference document names establishing it as the single
biggest source of apparent disagreement. So this is a deliberate choice for comparability, not
a measurement, and it must be checked before any comparison with ITER data.

Anyone can convert in either direction with the Wien relation

    1 / T_true = 1 / T_measured - ln(1 / eps) / C,    C = hc / (lambda k)

which at an effective 4 um (the middle of the 3-5 um band) gives **C = 3597 K**. With
eps = 0.12 the two scales of this case are:

====================  ==================  ====================
true surface T        brightness T        where
====================  ==================  ====================
383.15 K (110 degC)   307.9 K (34.8 degC) background, coolant
681.4 K (408 degC)    485.1 K (212 degC)  panel hot spot
714.1 K (441 degC)    502.3 K (229 degC)  ICRH hot spot
====================  ==================  ====================

Those brightness values are computed exactly, by inverting the band integral of a grey body of
eps = 0.12 radiating into a cold void. The Wien formula above reproduces them to within 1 K on
the two hot spots and 4.7 K on the background, because the effective wavelength of a flat
3-5 um band drifts with temperature (4.33 um at 383 K, 4.01 um at 714 K) while C is fixed at
4 um. Comparing our *brightness* numbers against someone's *true* temperature (or the reverse)
is an error of 75-212 K in this case, in the direction of "the model looks far too cold".

The missing enclosure: the largest error in this model
------------------------------------------------------
**Headline caveat.** With eps = 0.12 the surface is 88 % reflective, so most of what the camera
should see is radiance reflected off other machine components. Our scene is a **bare 35 deg
sector**: the ICRH antenna and 11 panel rows, and nothing else. No vacuum vessel, no divertor,
no opposite wall, no port cavity, no blanket shield. Rays that leave the sector return zero.

Measured on the real mesh for this camera (13 184 pixel-centre rays, exact mirror chain; an
8 deg lobe deflects the reflected ray far too little to change these fractions):

- 42.2 % of the **primary** rays escape without hitting anything;
- of the reflected rays off the 57.8 % that do hit, **98.1 % escape at the first bounce**
  (then 72.7 %, 66.7 %, 61.5 % of the few survivors at bounces 2, 3, 4).

So the reflected term is essentially absent, and the render confirms it: going from
``max_reflections`` 0 to 5 moves the image by a mean of 0.50 K, and 1 to 5 by 0.09 K. In a real
ITER vessel it would not be small. For a surface at the 383.15 K coolant temperature inside a
*closed* enclosure at the same temperature, the reflected 88 % would raise the reading from
307.9 K to 383.1 K -- a **+75 K** bias that this model is missing wholesale, and +7 to +9 K
even on the hot spots. The bias is always downwards, i.e. **the images are systematically too
cold, most of all on the cold parts of the image**, and the reflection model -- mirror, 8 deg
lobe or diffuse -- cannot be studied in this scene at all, because none of them has anywhere to
land its reflected rays.

Recommendation (**for the user to decide, not implemented here**): either add the real
surrounding geometry -- the reference document's working WEST configuration explicitly includes
out-of-view machine components so that reflected rays land on real surfaces -- or, as a cheap
stand-in, one large isothermal grey background surface at the vessel coolant / baking
temperature. Both change the physics of the result, so neither was done unasked. Note also that
ITER's baking and operating wall temperatures differ from WEST's 110 degC, which moves this
reflected floor substantially; 383.15 K is simply the thermal model's back-face temperature.

**Assumption, flagged to the user:** the case description calls the panels tungsten and the
antenna beryllium, but the thermal-model surface is a single merged ``TemperatureField`` and
irflow cannot yet give one part of it a different material (an open item in CLAUDE.md:
per-region materials need region tags -- the tags exist here, ``body_id``). Both bodies
therefore use the same grey eps = 0.12, which is a bulk-tungsten value. The reference document
has no beryllium data at all, and the published ITER baseline is a full-tungsten first wall, so
if the antenna really is beryllium its emissivity is unknown here (polished Be ~ 0.05,
oxidised or roughened Be ~ 0.3-0.5 in the literature): a factor of several, and in the
reflective direction it would make the enclosure problem above worse, not better.
"""

from __future__ import annotations

import math
from typing import Any

# --- Measured geometry of the prepared target surface (metres, degrees) -------------------
# Cartesian, Z machine-vertical, origin on the machine axis, phi = atan2(y, x).

#: Toroidal extent of the meshed sector: outside this wedge there is no geometry at all.
SECTOR_PHI = (-5.44, 29.90)  # [deg]

ANTENNA_BOUNDS = {"r": (8.275, 8.433), "phi": (-5.44, 5.44), "z": (-0.370, 1.631)}
PANEL_BOUNDS = {"r": (4.233, 8.448), "phi": (2.02, 29.89), "z": (-3.105, 4.856)}

#: Hot spots of the shift = 10 cm case (R [m], phi [deg], Z [m]), peak heat flux [W/m2].
ANTENNA_PEAK = (8.344, 5.40, -0.089)
ANTENNA_PEAK_FLUX = 2.3055e6
PANEL_PEAK = (8.424, 14.39, 0.370)
PANEL_PEAK_FLUX = 2.0775e6

#: Area centroid of the whole meshed sector; the wide view is aimed here.
SECTOR_CENTROID = (7.293, 12.45, 1.056)

# --- Camera ------------------------------------------------------------------------------

#: Pinhole position (R [m], phi [deg], Z [m]). Inside the sector, inside the vessel, 1.30 m
#: from the nearest triangle, and below the antenna midplane so that the hotter down-facing
#: ICRH ledges are seen front-on. Chosen by a scan over R 6.0-7.5, phi 10-29, Z -2.0..+1.2 in
#: which every candidate was scored by real-mesh ray casts (clearance, visible load fraction,
#: incidence angle, angular separation of the two hot spots).
CAMERA_POSITION = (6.20, 26.0, -1.50)

#: Aim point: midpoint of the visible ICRH and midplane-panel load centroids.
CAMERA_LOOK_AT = (8.304, 6.61, 0.308)

#: (nx, ny) = (columns, rows). Landscape: the two hot spots are separated toroidally.
#: 1280 x 1024 oversamples the scene on purpose, at 2.3 mm/pixel on the antenna against the
#: ~12 mm/pixel of the planned E-WAVS: the ICRH hot band is only 150 cm2 of thin, grazing
#: ledges whose hottest cells are ~1.3 mm across, so a 12 mm pixel averages it away. Bin this
#: image 4 x 4 to get the realistic E-WAVS-resolution view -- and the under-reading that goes
#: with it (the 90 deg overview at 12.5 mm/pixel reads the ICRH spot 90 K colder than this
#: view). The thermal model is steady, so the whole case is a single image and the pixels are
#: affordable: 141 s on 2 cores, 39 s on 16.
PIXELS = [1280, 1024]
#: Field of view over the larger pixel dimension, as raysect defines it. 40.2 deg is the exact
#: minimum that frames every antenna vertex and every visible loaded panel cell; 44.0 keeps a
#: 9 % margin. Measured on the real surface, 57.7 % of the pixels then land on geometry
#: (53.8 % at fov 48, 61.5 % at fov 41 -- the wider the frame, the more empty sector it holds).
FOV = 44.0

#: Wide-angle alternative: same pinhole, aimed at the area centroid of the sector, square
#: detector. At 90 deg it holds 73 % of the triangles and **97 % of the loaded power**,
#: including all three top panel patches and the whole antenna; widening further adds
#: triangles but no more load (110 deg: 77 % of triangles, the same 97 % of the power) while
#: pushing the hit rate down (32 % of the pixels land on geometry at 90 deg, 27 % at 110 deg --
#: a square 90 deg frame inside a 35 deg wedge is necessarily mostly empty). Seeing
#: *everything* in the sector from one point would need a 230 deg fov, which no pinhole has.
WIDE_LOOK_AT = SECTOR_CENTROID
WIDE_FOV = 90.0
WIDE_PIXELS = [512, 512]

WAVELENGTH_RANGE = [3000.0, 5000.0]  # [nm], mid-wave IR band of E-WAVS

# Machine vertical. The line of sight is tilted, but never parallel to this, so it is a valid
# "up" vector; it also keeps the image rows horizontal in the machine frame.
MACHINE_UP = [0.0, 0.0, 1.0]


def cylindrical_to_cartesian(radius: float, phi_deg: float, height: float) -> list[float]:
    """Cartesian point [m] of a cylindrical position (R [m], toroidal angle [deg], Z [m])."""
    phi = math.radians(phi_deg)
    return [radius * math.cos(phi), radius * math.sin(phi), height]


def pinhole_camera(
    position: tuple[float, float, float],
    look_at: tuple[float, float, float],
    fov: float = FOV,
    pixels: list[int] | None = None,
    up: list[float] | None = None,
) -> dict[str, Any]:
    """Pinhole camera config from cylindrical ``position`` and ``look_at`` (R [m], phi [deg], Z).

    ``fov`` is the field of view over the larger pixel dimension, as raysect defines it.
    """
    return {
        "type": "pinhole",
        "position": cylindrical_to_cartesian(*position),
        "look_at": cylindrical_to_cartesian(*look_at),
        "up": list(up if up is not None else MACHINE_UP),
        "fov": float(fov),
        "pixels": list(pixels if pixels is not None else PIXELS),
    }


#: E-WAVS-like narrow view: the ICRH antenna and the loaded panels next to it.
CAMERA = pinhole_camera(CAMERA_POSITION, CAMERA_LOOK_AT)

#: Same pinhole, wide angle: first wall rows 8-18 of the whole sector.
WIDE_CAMERA = pinhole_camera(
    CAMERA_POSITION, WIDE_LOOK_AT, fov=WIDE_FOV, pixels=WIDE_PIXELS
)

# --- Materials ---------------------------------------------------------------------------

#: Grey band emissivity of bulk tungsten in 3-5 um. Measured range 0.09-0.16 (see the module
#: docstring); 0.12 is the single value defensible over our 110-441 degC surface.
TUNGSTEN_EMISSIVITY = 0.12  # reflectivity 1 - 0.12 = 0.88

#: Full width at half maximum [deg] of the reflection lobe. Aumeunier (2021) measured the BRDF
#: of bulk tungsten at 15, 30, 45 and 60 deg incidence and found a sharp peak at the mirror
#: direction of FWHM 5-10 deg, widening with roughness (WEST_IR_REFERENCE.md section 4). 8.0 is
#: the midpoint of that measured range; no ITER surface-roughness figure is available to narrow
#: it further, so 5-10 deg is the honest band.
LOBE_FWHM = 8.0

#: **Default**: grey tungsten reflecting into a narrow Gaussian lobe about the mirror direction
#: -- the microfacet model that WEST_IR_REFERENCE.md section 4 calls "the better model" than the
#: perfect mirror. The name shadows irflow's built-in Fresnel "tungsten", so
#: ``surface_material`` and scene components resolve to this.
MATERIALS_ROUGH_SPECULAR: dict[str, dict[str, Any]] = {
    "tungsten": {
        "type": "grey",
        "emissivity": TUNGSTEN_EMISSIVITY,
        "reflection": "rough_specular",
        "lobe_fwhm": LOBE_FWHM,
    }
}

#: Comparison variant, **not the default**: the same emissivity reflecting as a perfect mirror,
#: i.e. the lobe of zero width. This is what the case used before the rough-specular material
#: existed, and it is the limit the lobe tends to as the surface is polished.
MATERIALS_MIRROR: dict[str, dict[str, Any]] = {
    "tungsten": {
        "type": "grey",
        "emissivity": TUNGSTEN_EMISSIVITY,
        "reflection": "specular",
    }
}

#: Comparison variant, **not the default**: the same emissivity reflecting diffusely, i.e. the
#: lobe widened to the whole hemisphere. This is the other extreme of the published WEST
#: comparison (CEA render the same view both ways) and what a heavily eroded or deposited
#: surface would approach. It is the expensive one: a Lambertian hit spreads its single sampled
#: direction over 2 pi sr, against ~(8 deg)^2 for the lobe, so it carries far more
#: 1/sqrt(samples) noise in the reflected part of the signal.
MATERIALS_DIFFUSE: dict[str, dict[str, Any]] = {
    "tungsten": {
        "type": "grey",
        "emissivity": TUNGSTEN_EMISSIVITY,
        "reflection": "diffuse",
    }
}

#: What :func:`optical_config` uses unless a ``materials`` argument is given: the rough-specular
#: material. ``MATERIALS_MIRROR`` and ``MATERIALS_DIFFUSE`` are the comparison variants.
MATERIALS: dict[str, dict[str, Any]] = MATERIALS_ROUGH_SPECULAR

SURFACE_MATERIAL = "tungsten"

#: Emissivity the image is inverted with. 1.0 = brightness (black-body) temperature, so the
#: result is directly comparable with a published apparent-temperature map that was produced the
#: same way. **The ITER analysis convention is not established** -- this is a choice for
#: comparability, not a measurement; see the module docstring for the Wien conversion back to
#: true temperature.
ASSUMED_EMISSIVITY = 1.0

# --- Render settings ---------------------------------------------------------------------

# The thermal model is steady, so this is a SINGLE image: the budget can be spent on samples.
# Per-triangle temperatures ("cell"): the load sits on narrow ledges that node averaging would
# smear, and the thermal model reports cell_temperature.
TEMPERATURE_SOURCE = "cell"

# Rays per pixel. Samples are needed mostly to antialias geometry finer than a pixel (the
# Faraday screen bars and slots, the panel gaps); the reflected term adds a little noise of its
# own, because the rough-specular lobe draws one random direction per hit (a perfect mirror
# draws none), but the lobe is ~8 deg wide, so that noise is small. Measured against a
# 32-sample reference of the same material on the 1280 x 1024 image: 10 samples differ by a
# mean of +0.00 K and an rms of 3.11 K, against +0.02 K / 2.68 K for the mirror -- the lobe
# costs 0.4 K of rms, and the rms is carried by pixels straddling an edge (max difference
# 101 K there, near zero in flat areas). **10 samples therefore stay adequate**; they cost
# 10.5 CPU-min against 24.7 for 32. The hot-spot reading still moves +-13 K run to run because
# the hot ledge is thinner than a pixel; raise this if that matters more than cost.
PIXEL_SAMPLES = 10
# Reflections followed per ray. Almost irrelevant in *this* scene: 98.1 % of the reflected rays
# leave the bare sector at the first bounce, so 0 -> 5 reflections moves the image by a mean of
# 0.70 K (0.50 K with the mirror), for 6 % more time (37.2 s against 39.4 s on 16 cores). 5 is
# kept because it costs almost nothing and because it becomes the relevant setting the moment
# the surrounding machine geometry is added -- see "The missing enclosure" in the module
# docstring.
MAX_REFLECTIONS = 5
SPECTRAL_BINS = 20
# Must match the cores of the job. Measured on the real 819 492-triangle surface, one
# 1280 x 1024 image, grey tungsten eps 0.12 rough specular (lobe 8 deg), reflections 5, with
# the perfect-mirror figures of the same renders in brackets:
#   pixel_samples 10:   140.7 s on 2 cores (4.7 CPU-min) [143 s, 4.8],
#                        39.4 s on 16 cores (10.5 CPU-min) [30.1 s, 8.0]
#   pixel_samples 32:    92.8 s on 16 cores (24.7 CPU-min) [64.4 s, 17.2]
# So on 2 cores the lobe is free (4.7 against 4.8 CPU-min); the 16-core runs came out 30 % more
# expensive, but they shared the node with another job, so treat that as an upper bound.
# Scaling to 16 cores is 3.6x, not 16x: the fixed cost of building the kd-tree of 819 492
# triangles in every worker process dominates a 40 s render. Memory: 0.86 GB per worker
# process (14.8 GB peak RSS for the 16-core job), dominated by that per-process copy of the
# mesh. Recommendation: **2 processes is the right default** -- the production image takes
# 2.3 min on the shared 4-core login node, and 16 cores in a Slurm _debug job with --mem=24G
# only buy 100 s. Use 16 only if the image grows (4 x the pixels, or pixel_samples 32+).
PROCESSES = 2


def optical_config(
    processes: int = PROCESSES,
    camera: dict[str, Any] | None = None,
    materials: dict[str, dict[str, Any]] | None = None,
    preview: bool = False,
) -> dict[str, Any]:
    """Complete ``OpticalModel`` config. ``preview=True`` gives a cheap smoke-test render."""
    camera = dict(camera if camera is not None else CAMERA)
    if preview:
        n_columns, n_rows = camera["pixels"]
        camera["pixels"] = [n_columns // 4, n_rows // 4]
    return {
        "camera": camera,
        "surface_material": SURFACE_MATERIAL,
        "materials": dict(materials if materials is not None else MATERIALS),
        "wavelength_range": list(WAVELENGTH_RANGE),
        "assumed_emissivity": ASSUMED_EMISSIVITY,
        "temperature_source": TEMPERATURE_SOURCE,
        "pixel_samples": 1 if preview else PIXEL_SAMPLES,
        "max_reflections": 0 if preview else MAX_REFLECTIONS,
        "spectral_bins": SPECTRAL_BINS,
        "processes": processes,
    }


#: Ready-made config for the chain driver; ``processes`` should be set to the job's cores.
OPTICAL_CONFIG: dict[str, Any] = optical_config()


def field_of_view(camera: dict[str, Any]) -> tuple[float, float, float]:
    """(horizontal fov [deg], vertical fov [deg], pixel angle [rad]) of a pinhole config.

    Raysect scales the image plane by the larger pixel dimension, so the focal length in pixel
    units is ``max(nx, ny) / (2 tan(fov / 2))`` and the pixels are square.
    """
    n_columns, n_rows = camera["pixels"]
    focal = max(n_columns, n_rows) / (2 * math.tan(math.radians(camera["fov"]) / 2))
    horizontal = 2 * math.degrees(math.atan(n_columns / (2 * focal)))
    vertical = 2 * math.degrees(math.atan(n_rows / (2 * focal)))
    return horizontal, vertical, 1.0 / focal


def pixel_of(camera: dict[str, Any], point: tuple[float, float, float]) -> tuple[float, float]:
    """(column, row) where a cylindrical point (R [m], phi [deg], Z [m]) lands in the image.

    Row 0 is the top of the image, the OpenCV (u, v) = (column, row) convention irflow uses for
    ``CameraImages``. The result is not clipped: values outside the detector mean "out of frame".
    """
    position = _vector(camera["position"])
    forward = _normalise(_subtract(_vector(camera["look_at"]), position))
    right = _normalise(_cross(forward, _vector(camera["up"])))
    upward = _cross(right, forward)
    d = _subtract(cylindrical_to_cartesian(*point), position)
    ahead = _dot(d, forward)
    if ahead <= 0.0:
        return float("nan"), float("nan")
    n_columns, n_rows = camera["pixels"]
    focal = max(n_columns, n_rows) / (2 * math.tan(math.radians(camera["fov"]) / 2))
    return (
        n_columns / 2 - 0.5 + focal * _dot(d, right) / ahead,
        n_rows / 2 - 0.5 - focal * _dot(d, upward) / ahead,
    )


def _vector(values: list[float]) -> tuple[float, float, float]:
    return (float(values[0]), float(values[1]), float(values[2]))


def _subtract(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[
    float, float, float
]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[
    float, float, float
]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _normalise(a: tuple[float, float, float]) -> tuple[float, float, float]:
    length = math.sqrt(_dot(a, a))
    return (a[0] / length, a[1] / length, a[2] / length)


def describe(camera: dict[str, Any] | None = None) -> str:
    """Summary of the camera geometry and of where the measured hot spots land in the image."""
    camera = camera if camera is not None else CAMERA
    position, look_at = camera["position"], camera["look_at"]
    distance = math.dist(position, look_at)
    n_columns, n_rows = camera["pixels"]
    horizontal, vertical, pixel_angle = field_of_view(camera)
    radius = math.hypot(position[0], position[1])
    phi = math.degrees(math.atan2(position[1], position[0]))
    lines = [
        f"position (x, y, z) = {[round(v, 4) for v in position]} m "
        f"(R = {radius:.3f} m, phi = {phi:.2f} deg, Z = {position[2]:.3f} m)",
        f"look_at  (x, y, z) = {[round(v, 4) for v in look_at]} m",
        f"distance to the aim point: {distance:.3f} m",
        f"field of view: {horizontal:.2f} deg wide x {vertical:.2f} deg tall, "
        f"{n_columns} x {n_rows} px",
        f"pixel: {1e3 * pixel_angle:.3f} mrad = {1e3 * pixel_angle * distance:.1f} mm "
        "at the aim point",
        f"footprint at the aim plane: "
        f"{2 * distance * math.tan(math.radians(horizontal / 2)):.2f} x "
        f"{2 * distance * math.tan(math.radians(vertical / 2)):.2f} m",
        "measured hot spots of the 10 cm case:",
    ]
    for name, point, flux in (
        ("ICRH peak", ANTENNA_PEAK, ANTENNA_PEAK_FLUX),
        ("panel peak", PANEL_PEAK, PANEL_PEAK_FLUX),
    ):
        column, row = pixel_of(camera, point)
        inside = 0 <= column <= n_columns - 1 and 0 <= row <= n_rows - 1
        lines.append(
            f"  {name:10s} R {point[0]:.3f} phi {point[1]:+6.2f} Z {point[2]:+6.3f} "
            f"({flux / 1e6:.3f} MW/m2) -> column {column:6.1f}, row {row:6.1f}"
            f" {'in frame' if inside else 'OUT OF FRAME'}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print("--- narrow (ICRH antenna) view ---")
    print(describe())
    print("\n--- wide (first wall rows 8-18) view ---")
    print(describe(WIDE_CAMERA))
