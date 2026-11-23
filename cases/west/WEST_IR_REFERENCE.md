# WEST infrared diagnostic: reference data for synthetic IR modelling

Collected 2026-11-21 for the `irflow` synthetic IR workflow (riptrace field line tracing →
thermal model → raysect ray tracing). Written to be read on its own, including by someone
setting up an equivalent case for **ITER** — see "Transferring to ITER" at the end for which
items carry over and which do not.

Sources are named inline. Where a number is a modelling input rather than a measurement, it
says so. **Two things were looked for and not found**: the emissivity behind the published
pulse-55210 figure, and any filter transmission curve.

---

## 1. How WEST converts radiance to temperature — read this first

**WEST reports luminance / black-body temperature: the conversion assumes emissivity = 1 and
applies no reflection correction.** Post-analysis may apply ε < 1, but the published maps and
the real-time machine-protection system use ε = 1.

- The camera paper states real-time protection uses luminance temperature with ε = 1, and that
  post-analysis can apply any value below 1.
- Mitteau 2021: the real-time conversion assumes black-body surfaces.
- A 2020 thesis: "for simplicity, regarding real time machine protection in WEST, the
  temperature data are always processed with emissivity = 1 (called radiance or black-body
  temperature)".
- A 2026 wall-protection paper states reflections are neglected for the safety estimate
  ("neglecting the diffuse light reflexion").

### Why this matters more than anything else

A synthetic image must be inverted the **same way** to be comparable. In `irflow` that is
`assumed_emissivity = 1.0`.

It also reinterprets published temperature scales. In the Wien limit, true and measured
temperature are related by

```
1/T_true = 1/T_measured - ln(1/eps) / C,        C = hc / (lambda k)
```

At λ = 4.3 µm, **C = 3346 K**. With ε = 0.15:

| image reads | true surface temperature |
|---|---|
| 84 °C | ≈ 175 °C |
| 116 °C | ≈ 226 °C |
| 125 °C | ≈ 238 °C |

So an experimental map spanning 84–116 °C corresponds to surfaces at roughly **175–226 °C**.
Comparing a simulated *true* temperature against a published *brightness* temperature without
this step produces errors of well over 100 °C, in the direction of "the model looks far too
hot".

Caveat: this ignores reflected flux, which adds radiance and therefore raises the measured
temperature. See §5.

---

## 2. Spectral band — depends on which view

| view | detector / band | notes |
|---|---|---|
| Divertor and antenna **endoscopes** | InSb, 1.5–5.0 µm, operated at **3.9 µm ± 100 nm** through an internal band-pass filter | "The WEST thermography system has been designed to operate at 3.9 µm (±100 nm)" |
| **Wide-angle tangential view** (the pulse-55210 image) | **≈ 4.3 µm** | three independent sources agree |

Evidence for 4.3 µm: EUROfusion slides list "Wide Angle view (4.3 µm)"; Gaspar's 2019
laboratory study measured with a 4.35 µm wide-angle filter; Talatizi used 4.3–4.4 µm in
simulation.

**One conflict**: a Ben Yaala figure of this same view is captioned "[3300-3400 nm filter
band]". Probably a typo for 4300–4400; worth confirming with the authors.

**Transmission**: endoscope transmission at field centre ≈ 0.4 (divertor views) and ≈ 0.3
(antenna views). Nothing found for the wide-angle view, and **no filter transmission curve was
found anywhere**. Treating the band as flat over 4.3–4.4 µm is the available approximation.

**Do not apply optics transmission yourself.** WEST calibrates against laboratory black bodies
before each campaign, covering the cameras *and* the optical transmission of the endoscopes,
windows and mirrors. It is already divided out of the reported temperatures.

**Hardware vintage**: a new tangential wide-angle system was commissioned in summer 2024, so
pulse 55210 used the older one.

---

## 3. Emissivity of the surfaces (near 4 µm)

| material | value | status |
|---|---|---|
| W-coated graphite (lower divertor) | **0.15** unexposed; **0.12** at the outer strike point rising to **0.58** in cold inner areas after exposure; lab (12 µm W on graphite, 3.75 µm) 0.147 → 0.20 from 400 °C upward | measured, lab + in situ |
| W-coated CuCrZr (upper divertor, baffle) | **0.1** | CEA simulation input, no measurement found |
| 316L / vessel steel, steel pipes | **0.3** | CEA simulation input; WEST protection settings also use 0.3 for the steel upper-divertor pipe. Literature for 316L is *total hemispherical* 0.24 (434 K) → 0.34 (1026 K), 0.28–0.38 oxidised — not a 4 µm value |
| Antenna bumpers / limiters (W-coated CFC) | **0.15** simulation input; **≈ 0.16** measured at 4 µm on similar W-coated CFC | mixed |
| Faraday screen | nothing found | — |

### Temperature dependence

From Ruset's data at 4.0 µm, rising with temperature:

- W-coated graphite: **0.13 → 0.20**
- bulk W: **0.09 → 0.12**

From Aumeunier 2021 (bulk W, ε vs λ, read off the figure at ~4.3 µm, Ra = 2000 nm — the
roughness class relevant to WEST divertor parts):

| temperature | ε at ~4.3 µm |
|---|---|
| 200 °C | ≈ 0.10 |
| 500 °C | ≈ 0.13 |
| 800 °C | ≈ 0.16 |

**All datasets start at 200 °C.** Anything below that is extrapolation. For a 110 °C
background this is a real uncertainty, not a detail.

### Roughness dependence (Aumeunier 2021, bulk W at room temperature, ~4.3 µm)

| Ra | ε |
|---|---|
| 60 nm | ≈ 0.05 |
| 180 nm | ≈ 0.18 |
| 530 nm | ≈ 0.09 |
| 1115 nm | ≈ 0.07 |

The ordering is not monotonic in the published figure; read it directly before relying on it.
The practical point is that ε varies by a factor ~4 with surface finish alone.

### Surface state dominates

- After exposure: 0.12 at the strike point → 0.2 a few cm away, versus 0.09–0.15 unexposed.
- ITER-grade blocks vary from **0.05 to 0.85 within 12 mm** at erosion/deposition boundaries,
  and strike-point emissivity changes within a few pulses.
- WEST resets its emissivity values once a year during shutdowns.
- No published WEST measurement of the effect of **boronisation** (a 2026 conference poster is
  starting on boron films on W). WEST is boronised regularly, so this is a known gap.

---

## 4. Angular dependence and the reflection model

### Emission

No ε(θ) table for W at 4 µm is public. What exists:

- Ruset (W coatings on carbon, 400–1200 °C): **no significant influence of viewing angle
  between 0° and 55°**; at 85° the emissivity drops by about 22%.
- Ben Yaala (Rev. Sci. Instrum. 2021): emission follows a cos^n law, n = 1 being Lambertian.
  **n = 1.5 fitted** on lower-divertor W-coated graphite, but **n = 1 used in the simulation**.

**Practical consequence**: a grey Lambertian emitter is both adequate and consistent with CEA
practice. A Fresnel / n,k metal model is *not* appropriate here — see §6.

### Reflection

**Highly specular**: a Gaussian lobe about the specular direction, **FWHM below 10°**.

Aumeunier 2021 measured BRDF for bulk W at incidence angles 15°, 30°, 45°, 60°:

- sharp peaks at the specular angle, FWHM of order **5–10°**
- the lobe **widens with roughness** (Ra = 530 nm broader than Ra = 180 nm)

CEA attribute the upper-divertor features in the wide-angle view **to specular reflection**.
If your ray tracer only offers a perfect mirror, that is a fair approximation given the narrow
lobe, but a narrow-lobe rough-specular (microfacet) material is the better model.

---

## 5. Reflected flux can dominate the measured temperature

Aumeunier 2021 gives measured-vs-true temperature curves for ε = 0.05 … 0.7, with the
reflected flux fraction on a second axis, for two surroundings:

- **T_wall = 0 K, ε_wall = 1** (cold black surroundings): measured temperature is always
  *below* true, strongly so at low ε. This is the pure ε = 1 under-reading of §1.
- **T_wall = 473 K, ε_wall = 0.3** (warm reflective surroundings): the measured temperature
  has a **floor** set by reflected wall radiation. At low true temperature the reflected flux
  is ~100% of the signal, so the measurement says almost nothing about the target.

**Implication for a cold machine**: for PFCs near the coolant temperature, with ε ≈ 0.1–0.15
and a warm vessel, *most of what the camera sees is reflected*. This is why the experimental
images are covered in reflection annotations, and why a synthetic image with reflections
disabled cannot reproduce them.

It also makes a useful validation test: a uniform target of known ε inside an enclosure of
known T_wall and ε_wall should reproduce these curves.

---

## 6. Why not a Fresnel / optical-constants model

- Fresnel models from n, k are **valid only for optically smooth surfaces**. WEST divertor
  parts have **Ra > 1 µm**. They are not smooth at 4 µm.
- No usable mid-IR n, k for W was found — only n = 2.4, k = 2.9 at 0.65 µm, which is useless
  here. The usual route to temperature dependence is a Drude model fed with
  temperature-dependent resistivity (Cheng et al., JOSA B, 1987).
- Concretely: raysect's built-in tungsten (smooth, room-temperature n, k) gives a band
  emissivity of **≈ 0.026** in 3–5 µm — 4 to 10 times below every measurement above. Used with
  reflections it makes the vessel a 97%-reflective integrating sphere and the image saturates.

**Use grey materials with measured emissivities and a specular reflection model.**

---

## 7. Reference images (Aumeunier et al. 2021)

Aumeunier et al., *Nucl. Mater. Energy* **26** (2021) 100879 (open access). Figure showing
pulse **#55210** compares, side by side:

1. the **experimental** IR image, apparent-temperature scale **80–125 °C**
2. an ANSYS-SPEOS synthetic image with a **highly specular** reflectance model fitted to
   laboratory measurement, scale **55–165 °C**
3. an ANSYS-SPEOS synthetic image with a **diffuse** reflectance model, scale **55–165 °C**

Annotated features are labelled `r1…r7` (reflections) and `e2…e4` (emission/hot spots), plus
"hot pipes", "Glow Electrode", "ICRH antenna", "Bumper", "HFS IVP" and "Complex Heat Pattern".

Useful calibration of expectations: **CEA's own synthetic images span a wider range
(55–165 °C) than the experiment (80–125 °C).** A synthetic image that is not a pixel-perfect
match to the experimental dynamic range is normal.

Another figure of the same pulse elsewhere uses an 84–116 °C scale — the colour bar is a
display choice, not the data range.

---

## 8. Working configuration and result

Setup that reproduces the right behaviour in `irflow` (raysect backend):

```python
MATERIALS = {
    "w_coated": {"type": "grey", "emissivity": 0.15, "reflection": "specular"},
    "steel":    {"type": "grey", "emissivity": 0.3,  "reflection": "specular"},
}
config_optical = {
    "materials": MATERIALS,
    "surface_material": "w_coated",
    "assumed_emissivity": 1.0,            # WEST convention: black-body temperature
    "wavelength_range": [4300.0, 4400.0], # wide-angle view, flat band
    "max_reflections": 5,
    "pixel_samples": 10,                  # specular reflections are cheap and not noisy
    "spectral_bins": 10,
}
```

Also: include machine components **outside** the field of view in the scene. With specular
reflections they close the enclosure, so rays bouncing off visible surfaces land on real
geometry instead of escaping into a cold void.

**Result** (WEST SN5358 equilibrium, 1 MW into the SOL, antennas retracted to their physical
position, camera inside the vessel, 60° FOV, 200×200): brightness temperature median
**99.2 °C**, 5–95% **90.0–103.8 °C**, max **141.0 °C**, with **97.0% of pixels inside the
experimental 84–116 °C band** and 97.9% inside 80–125 °C. Untuned — no parameter was fitted to
the experiment.

For comparison, the earlier setup (Fresnel tungsten ε = 0.026, flat 3–5 µm, inversion with
ε = 0.0263, reflections off) gave 48–266 °C with only 53% of pixels in band.

### Sensitivity to the emissivity value — weaker than expected

With reflections **on** and a near-isothermal enclosure, the result barely depends on ε
(WEST SN5358 case, only the W-coated emissivity varied, steel held at 0.3):

| ε(W-coated) | median | 5–95% | max | in 84–116 °C |
|---|---|---|---|---|
| 0.10 | 96.7 °C | 83.6 – 103.1 | 128.4 °C | 94.6% |
| 0.12 | 97.8 °C | 86.5 – 103.4 | 135.0 °C | 96.4% |
| 0.15 | 99.2 °C | 90.0 – 103.8 | 141.0 °C | 97.0% |

A 50% change in ε moves the median brightness temperature by 2.5 °C. The cavity effect is the
reason: lowering ε reduces direct emission but raises the reflected contribution by nearly the
same amount, and in a near-isothermal enclosure the two cancel.

**Two caveats.** This insensitivity holds only where the enclosure is close to isothermal; the
*hot spots* keep a real dependence (peak 128 → 141 °C across the range above). And with
reflections **off**, ε sets the apparent temperature directly and the sensitivity is strong.
So the emissivity uncertainty matters far less for a reflective, near-isothermal machine than
a first look suggests — budget effort accordingly.

---

## 9. Transferring to ITER

**Carries over:**

- The ε = 1 / black-body convention question — *establish what the ITER analysis assumes
  before comparing anything*. This is the single biggest source of apparent disagreement.
- The Wien inversion of §1, with C = hc/(λk) recomputed for the ITER band.
- Grey + specular rather than Fresnel, for the same roughness reason.
- Reflected flux dominating low-ε surfaces near coolant temperature (§5).
- Closing the enclosure with out-of-view geometry when reflections are on.
- The reality that surface state (erosion, deposition, boronisation) moves ε by more than any
  other factor, and changes shot to shot.

**Does NOT carry over — must be replaced:**

- **The spectral band.** 3.9 µm / 4.3 µm are WEST filter choices.
- **Absolute emissivity values.** ITER PFCs are bulk W monoblocks and Be-free beryllium-era
  values do not apply; W-coated graphite/CFC/CuCrZr numbers here are coating-specific.
  The ITER-grade observation in §3 (0.05–0.85 within 12 mm) is a warning, not a value.
- **Transmission handling.** WEST's blackbody calibration already removes the optics; verify
  whether the ITER chain does the same before double-counting or omitting it.
- **Wall temperature.** WEST sits near 110 °C coolant; ITER baking and operating temperatures
  differ, which changes the reflected-flux floor of §5 substantially.
- Any geometry, camera position or scenario specifics.

**Gaps to be aware of in both machines**: no ε(θ) table at the working wavelength, no
emissivity data below 200 °C, and no boronisation measurements.
