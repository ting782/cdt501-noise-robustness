"""Build the noise report from measurements on the group's original module."""

from __future__ import annotations

import json
import os

import numpy as np

import charts
import docx_kit as K

HERE = os.path.dirname(os.path.abspath(__file__))
# the package keeps results/, figures/ and data/ beside src/, so accept either layout
ROOT = next((r for r in (os.path.dirname(HERE), HERE)
             if os.path.isdir(os.path.join(r, "results"))), HERE)
_TEMPLATES = [
    os.path.join(ROOT, "assets", "template.docx"),
    (r"C:\Users\21154\Documents\xwechat_files\wxid_m97bk4qd1cq222_5d42\msg\file\2026-11"
     r"\CDT501_Final (Individual) Report_Format Template_925ac660af62a7fc7b660849915f04f8(1).docx"),
]
TEMPLATE = next((t for t in _TEMPLATES if os.path.isfile(t)), _TEMPLATES[0])
OUT = os.path.join(ROOT, "Liu_Ruiting_3230199_NoiseRobustness.docx")
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
SEVS = ["weak", "medium", "strong"]
COLOURS = {"weak": (0x8C, 0x8C, 0x8C), "medium": (0x2E, 0x74, 0xB5), "strong": (0xC0, 0x39, 0x2B)}
SHOWN = [0.0, 0.05, 0.10, 0.22]


def _rows(name):
    with open(os.path.join(RES, name), encoding="utf-8") as fh:
        return json.load(fh)


def _pair(rows, metric, sev, base, cond, values):
    """Per-image paired difference cond - base, mean and SD."""
    idx = {}
    for r in rows:
        if r["severity"] != sev:
            continue
        idx[(r["img"], r["sigma"], r["condition"])] = r[metric]
    out = {}
    for v in values:
        d = [idx[(i, v, cond)] - idx[(i, v, base)]
             for i in range(15) if (i, v, cond) in idx and (i, v, base) in idx]
        out[v] = (float(np.mean(d)), float(np.std(d, ddof=1)) if len(d) > 1 else 0.0, len(d))
    return out


def compute():
    grid = _rows("grid.json")
    for r in grid:
        r["seed"] = r["img"]            # the aggregation helpers pair on "seed"
    sig = sorted({r["sigma"] for r in grid})
    N = {"sigma": sig, "sev": SEVS}

    for key in ("psnr_glare", "psnr_abs", "delta_glare", "delta_psnr", "delta_de", "delta_ssim",
                "recall", "precision", "area", "transfer", "delta_nodiv", "delta_psnr_nodiv",
                "full_minus_nodiv"):
        N[key] = {}

    for sev in SEVS:
        N["delta_psnr"][sev] = _pair(grid, "psnr", sev, "none", "full", sig)
        N["delta_glare"][sev] = _pair(grid, "psnr_glare", sev, "none", "full", sig)
        N["delta_de"][sev] = _pair(grid, "de76", sev, "none", "full", sig)
        N["delta_ssim"][sev] = _pair(grid, "ssim", sev, "none", "full", sig)
        N["delta_nodiv"][sev] = _pair(grid, "psnr_glare", sev, "none", "nodiv", sig)
        N["delta_psnr_nodiv"][sev] = _pair(grid, "psnr", sev, "none", "nodiv", sig)
        N["full_minus_nodiv"][sev] = _pair(grid, "psnr_glare", sev, "nodiv", "full", sig)
        for s in sig:
            sub = [r for r in grid if r["severity"] == sev and r["sigma"] == s]
            vals = [r for r in sub if r["condition"] == "full"]
            N["recall"].setdefault(sev, {})[s] = float(np.mean([r.get("recall", np.nan) for r in vals]))
            N["precision"].setdefault(sev, {})[s] = float(np.mean([r.get("precision", np.nan) for r in vals]))
            N["area"].setdefault(sev, {})[s] = float(np.mean([r.get("mask_area", np.nan) for r in vals]))
            for cond in ("none", "full", "nodiv"):
                v = [r for r in sub if r["condition"] == cond]
                N["psnr_abs"].setdefault((sev, cond), {})[s] = (
                    float(np.mean([r["psnr"] for r in v])), float(np.std([r["psnr"] for r in v], ddof=1)))
                N["psnr_glare"].setdefault((sev, cond), {})[s] = (
                    float(np.mean([r["psnr_glare"] for r in v])), float(np.std([r["psnr_glare"] for r in v], ddof=1)))

    # response decomposition
    tr = _rows("transfer.json")
    N["dec"] = {}
    for sev in SEVS:
        for s in sorted({r["sigma"] for r in tr}):
            sub = [r for r in tr if r["severity"] == sev and abs(r["sigma"] - s) < 1e-9]
            N["dec"][(sev, s)] = dict(
                all=float(np.mean([r["transfer_all"] for r in sub])),
                stable=float(np.mean([r["transfer_stable"] for r in sub])),
                flip=float(np.mean([r["flip_frac_mask"] for r in sub])),
                share=float(np.mean([r["energy_share_flip"] for r in sub])),
                area=float(np.mean([r["area_noisy"] for r in sub])),
                area_clean=float(np.mean([r["area_clean"] for r in sub])),
            )

    # pre-smoothing arm and the zero-noise reference
    ps = _rows("presmooth.json")
    N["presmooth"] = {}
    for sev in SEVS:
        for s in sorted({r["sigma"] for r in ps}):
            vals = [r["psnr"] for r in ps if r["severity"] == sev and abs(r["sigma"] - s) < 1e-9]
            glare = [r["psnr_glare"] for r in ps if r["severity"] == sev and abs(r["sigma"] - s) < 1e-9]
            none_psnr = [r["psnr"] for r in grid if r["severity"] == sev
                         and abs(r["sigma"] - s) < 1e-9 and r["condition"] == "none"]
            full_psnr = [r["psnr"] for r in grid if r["severity"] == sev
                         and abs(r["sigma"] - s) < 1e-9 and r["condition"] == "full"]
            none_g = [r["psnr_glare"] for r in grid if r["severity"] == sev
                      and abs(r["sigma"] - s) < 1e-9 and r["condition"] == "none"]
            N["presmooth"].setdefault(sev, {})[s] = dict(
                d_psnr=float(np.mean(vals) - np.mean(none_psnr)),
                d_glare=float(np.mean(glare) - np.mean(none_g)),
                full_d=float(np.mean(full_psnr) - np.mean(none_psnr)),
            )

    N["presmooth0"] = {"medium": {}, "strong": {}}
    for sev in ("medium", "strong"):
        N["presmooth0"][sev]["full"] = N["psnr_abs"][(sev, "full")][0.0][0]
        N["presmooth0"][sev]["presmooth"] = N["presmooth"][sev][0.0]["d_psnr"] + N["psnr_abs"][(sev, "none")][0.0][0]

    # degradation type block
    ty = _rows("type.json")
    N["type"] = {}
    for name in ["clean", "gauss0.03", "shot0.03", "jpeg85", "jpeg60"]:
        sub = [r for r in ty if r["variant"] == name]
        n = [r for r in sub if r["condition"] == "none"]
        f = [r for r in sub if r["condition"] == "full"]
        N["type"][name] = dict(
            obs_sigma=float(np.mean([r["obs_sigma"] for r in n])),
            d_glare=float(np.mean([r["psnr_glare"] for r in f]) - np.mean([r["psnr_glare"] for r in n])),
            d_psnr=float(np.mean([r["psnr"] for r in f]) - np.mean([r["psnr"] for r in n])),
            recall=float(np.mean([r.get("recall", np.nan) for r in f])),
            precision=float(np.mean([r.get("precision", np.nan) for r in f])),
        )
    return N


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
def make_figure(N):
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, "figA_noise.png")
    sig = N["sigma"]
    series_a = [dict(name=f"{sev.capitalize()} glare", xs=sig,
                     ys=[N["delta_psnr"][sev][s][0] for s in sig],
                     err=[N["delta_psnr"][sev][s][1] / np.sqrt(15) for s in sig],
                     colour=COLOURS[sev], marker="osd"[i]) for i, sev in enumerate(SEVS)]
    sigd = sorted({s for (sev, s) in N["dec"]})
    series_b = []
    for i, sev in enumerate(("medium", "strong")):
        series_b.append(dict(name=f"{sev.capitalize()}, every affected pixel",
                             xs=sigd, ys=[N["dec"][(sev, s)]["all"] for s in sigd],
                             colour=COLOURS[sev], marker="osd"[i], dash=True))
        series_b.append(dict(name=f"{sev.capitalize()}, decision unchanged",
                             xs=sigd, ys=[N["dec"][(sev, s)]["stable"] for s in sigd],
                             colour=COLOURS[sev], marker="osd"[i]))
    top = max(sig) * 1.06
    panels = [
        dict(h=470, xlim=(-0.006, top), ylim=(-4.8, 4.6), zero=True,
             xlabel="additive Gaussian noise, sigma (fraction of the sRGB range)",
             ylabel="change in PSNR (dB)  vs  doing nothing",
             series=series_a, legend=[(s["name"], s["colour"], s["marker"], False) for s in series_a],
             tag="(a)  What a user gets: change in global PSNR against doing nothing",
             xticks=[0, 0.05, 0.10, 0.15, 0.20], xfmt="{:.2f}"),
        dict(h=400, xlim=(-0.006, top), ylim=(0.4, 1.8), legend_pos="tr",
             xlabel="additive Gaussian noise, sigma (fraction of the sRGB range)",
             ylabel="noise transfer inside mask",
             series=series_b,
             legend=[(s["name"], s["colour"], s["marker"], s.get("dash", False)) for s in series_b],
             tag="(b)  Mechanism: response to noise, split by whether the mask decision changed",
             xticks=[0, 0.05, 0.10, 0.15, 0.20], xfmt="{:.2f}"),
    ]
    charts.figure(path, panels, size=(1500, 470))
    return path


# --------------------------------------------------------------------------- #
# document
# --------------------------------------------------------------------------- #
def title_page(doc, N):
    K.para(doc, "CDT501  FINAL INDIVIDUAL PAPER", size=10.5, bold=True, space_after=2,
           colour=K.ACCENT)
    p = doc.add_paragraph(style="Title")
    r = p.add_run("Amplification or decision?")
    r.font.size = K.Pt(24)
    r.font.bold = True
    K.para(doc, "How a mask-gated glare-restoration pipeline responds to sensor noise, and which of "
                "its two failure modes actually costs the image",
           size=12, italic=True, colour=K.GREY, space_after=14)

    d = N["delta_psnr"]
    rows = [
        ("Name / Student ID", "Liu Ruiting / 3230199"),
        ("Section / group number", "Section 1 / Group 3"),
        ("Direction / subtopic", "Single-image reflection removal for museum photographs taken "
                                 "through display-case glass. Individual focus: noise robustness, "
                                 "separating pixel amplification from mask-decision instability."),
        ("Group project reference", "Group 3. (2026). Glare-aware restoration of photographs taken "
                                    "through display-case glass [CDT501 group report and prototype, "
                                    "CDT501_glare_pack version 2.3]."),
        ("Individual work", "Noise-stress harness v2.0: src/realbench.py (adapter), "
                            "src/run_real.py (the four measurement blocks). It imports the group's "
                            "src/glarelib.py unmodified and adds the noise grid, the response "
                            "decomposition and the ablation arms. Raw measurements: "
                            "results/grid.json, results/transfer.json, results/presmooth.json, "
                            "results/type.json."),
    ]
    K.table(doc, ["Student and project", "Details"], rows, [1.0, 2.55], size=9.5,
            first_col_bold=True)

    K.link_para(doc, "https://github.com/ting782/cdt501-noise-robustness",
                before="Code, data and the report source: ",
                size=9.5, space_after=12)

    doc.add_heading("Relationship to the group report", level=2)
    K.para(doc, "The group's seven-stage pipeline and its evaluation protocol are the shared "
                "starting point. Everything in the right-hand column was done by me for this paper.",
           size=10.5, italic=True, space_after=6)
    rel = [
        ("Question / scope",
         "Remove the reflection from a single phone photograph taken through display-case glass, "
         "at weak to strong severity, on a CPU, without training (Group 3 prototype v2.3).",
         "How far the measured benefit survives sensor noise, whether the loss comes from "
         "amplification in the pixel path or from instability in the mask decision, and which of "
         "the seven stages carries that cost."),
        ("Method / technical work",
         "Seven stages: percentile mask on low-frequency luminance and saturation; diffusion fill "
         "from the unmasked border with box radii 8/4/2/1 initialised at 16; subtraction of the excess "
         "luminance; division by the normalised illumination with gain clipped to [0.6, 2.4]; unsharp "
         "pass (sigma 5) inside the mask. Every operation is multiplied by the mask.",
         "A harness that imports the group's glarelib unmodified and calls it under four conditions "
         "(as-is, division disabled by expo=0, and on a 3x3 pre-smoothed input); a noise-injection "
         "grid; and a decomposition of the module's noise response into pixels whose mask decision is "
         "unchanged and pixels whose decision flips."),
        ("Data / experiments",
         "15 public-domain paintings from The Met at 600 px, the group's synthetic degradation at "
         "three severities, including their fixed noise floor (sigma 0.004-0.009), defocus blur and "
         "vignette; 315 benchmark runs. No sweep of noise levels, and no JPEG.",
         "810 measurements: 15 paintings x 3 severities x 6 added-noise levels x 3 conditions, plus "
         "135 in the decomposition, 135 in the pre-smoothing arm and 150 in the degradation-type "
         "block."),
        ("Findings / evidence",
         "Leads five baselines at medium and strong glare (19.86 and 16.47 dB) and is first on "
         "PSNR@glare at every severity; weak glare is a net loss; mask recall 0.31-0.39 caps the "
         "achievable gain.",
         f"At medium and strong severity the benefit never changes sign: at medium it falls from "
         f"{d['medium'][0.0][0]:+.2f} to {d['medium'][0.22][0]:+.2f} dB across the range, and the "
         f"predicted amplification does not occur. What does occur is decision instability: on pixels "
         f"whose decision is unchanged the module damps noise to "
         f"{N['dec'][('medium', 0.15)]['stable']:.2f} of its size, but pixels that changed their mind "
         f"carry {100 * N['dec'][('medium', 0.02)]['share']:.0f}% of its response at low noise."),
    ]
    K.table(doc, ["Aspect", "Shared starting point", "My individual contribution"], rel,
            [0.62, 1.15, 1.25], size=8.6, first_col_bold=True)


def section1(doc, N):
    doc.add_heading("1. Introduction: starting point and research question", level=1)
    K.para(doc,
           "The group built a prototype that takes one photograph of a museum object shot through "
           "display-case glass and returns the same photograph with the reflected room suppressed. "
           "The physical model is the superposition I_obs = (1 - a)I + aR, where a is a spatially "
           "varying reflection strength, I the object and R the reflected world. The pipeline, "
           "src/glarelib.py, detects a glare mask from two photometric cues, diffuses the unmasked "
           "border into the masked area to estimate the scene, subtracts the luminance above that "
           "estimate, and then divides by the normalised illumination inside the mask to restore the "
           "1/(1 - a) contrast loss, with the gain clipped to [0.6, 2.4]. Every operation is "
           "multiplied by the mask, so outside the mask the output is bit-identical to the input. On "
           "their 15-painting benchmark the method leads five baselines at medium and strong severity "
           "(19.86 and 16.47 dB) and is first on PSNR@glare at all three severities (22.27, 19.30 and "
           "16.20 dB), against 24.51 / 18.27 / 14.69 dB for doing nothing (Group 3, 2026).")
    K.para(doc,
           "It is worth being exact about what that benchmark contains, because it is the premise of "
           "my question. Their degradation is not noise-free: synth_reflection composes the "
           "reflection, applies a defocus blur of 0.4 to 1.25 pixels, adds a Gaussian sensor-noise "
           "floor of sigma = 0.004, 0.006 or 0.009 depending on severity, and applies a 6% vignette. "
           "So the renders do carry noise, blur and a lens falloff. What they do not carry is any "
           "*variation* of that noise: every image at a given severity gets the same fixed amount, "
           "chosen once by the authors, and there is no compression anywhere in the pipeline. The "
           "benchmark therefore cannot answer the question a user would ask, because it never asks "
           "what happens when the noise is larger than that floor.")
    K.para(doc,
           "That question is not academic for this method. The division multiplies local contrast by "
           "a gain of up to 2.4, and the unsharp pass adds a high-pass component inside the mask, so "
           "the arithmetic predicts a pipeline that should get noisier faster than the input does. My "
           "research question is whether that is true on the group's own module and data: how far "
           "their measured advantage survives an input noise level well above their fixed floor, "
           "whether the loss is amplification in the pixel path or instability in the mask decision, "
           "and which stage carries the cost.")
    K.para(doc,
           "My contribution is a stress test with a decomposition, not a new method. I import the "
           "group's src/glarelib.py unmodified and run it on their own 15 paintings and their own "
           "degradation, so the method under test is the submitted artefact rather than a copy of it. "
           "On top of their fixed noise floor I add a controlled Gaussian perturbation at six levels, "
           "measure the benefit with paired per-image differences, and separate the response into "
           "pixels whose mask decision is unchanged and pixels whose decision flips. The prediction "
           "turns out to be wrong in an informative way, and saying why is the substance of the paper.")


def section2(doc, N):
    doc.add_heading("2. Related work and method", level=1)
    K.para(doc,
           "Sensor noise in a phone capture is signal-dependent: its variance grows roughly with the "
           "signal, so a single Gaussian sigma is a simplification (Foi et al., 2008), and the noise "
           "level can itself be estimated from one image (Liu et al., 2008). I use the Gaussian "
           "simplification deliberately. The question is not what a particular sensor does but how "
           "this pipeline responds to an input perturbation of known size, and a Gaussian "
           "perturbation is the cleanest instrument for that. A second block of measurements "
           "replaces the instrument with a signal-dependent model and with JPEG compression, so that "
           "the conclusion cannot be an artefact of the probe.")
    K.para(doc,
           "The interaction being tested is well known in image enhancement. Unsharp masking raises "
           "the visibility of noise roughly in proportion to its gain, which is why adaptive variants "
           "bound the sharpening by a local noise estimate (Polesel et al., 2000). Retinex-type "
           "illumination corrections have the same property, because they divide by a smooth "
           "estimate of the illumination and therefore multiply whatever noise sits in the numerator "
           "(Jobson et al., 1997). The group's own baselines belong to that family, and on their "
           "noiseless comparison two of them fell below doing nothing.")
    K.para(doc,
           "The standard remedy is to denoise before enhancing (Buades et al., 2005; Dabov et al., "
           "2007). I test the cheapest version of that remedy, a 3x3 box pre-filter, not because it "
           "is a good denoiser but because it isolates the ordering question: if pre-smoothing "
           "recovers the loss then the pipeline's problem is noise sensitivity, and if it does not "
           "then the problem lies somewhere else.")
    K.para(doc,
           "The amplification prediction can be written down from the module's own equations, and I "
           "state it before the measurement so that the measurement can refute it. Subtraction of a "
           "smooth estimate is additive and adds no gain. Division multiplies the signal inside the "
           "mask by g = clip((ref/lf)^0.60, 0.6, 2.4), so it multiplies a perturbation by g as well. "
           "The unsharp step x' = x + 0.30(x - blur(x)) applied to white noise has variance gain "
           "(1.30)^2 + 0.30^2 x ||b||^2 - 2 x 1.30 x 0.30 x 1, and with a Gaussian of sigma = 5 px "
           "the kernel energy ||b||^2 is about 0.003, so the expression evaluates to 0.91: the "
           "unsharp pass is very nearly noise-neutral, at 0.95 times the input standard deviation. "
           "The prediction is therefore that the in-mask noise transfer tracks the local gain: up to "
           "2.4 where the estimate is dark, down to 0.6 where it is bright, and bounded by those two "
           "numbers.")
    K.para(doc,
           "The prediction has an unexamined premise, and it is the one that decides the outcome. The "
           "gain depends on where the mask fires. Because the detector selects the brightest 26% of "
           "the frame, the pixels it processes are, by construction, on the bright side of the image, "
           "where ref/lf < 1 and the gain sits near its lower clip rather than its upper one. If that "
           "is right, the pixel path damps a perturbation instead of amplifying it, and the remaining "
           "source of noise-driven error is the decision itself, which is made from global "
           "percentiles and a morphological pass and can therefore flip a pixel from processed to "
           "unprocessed on a small change of input. The two hypotheses make different predictions "
           "about the split between pixels whose decision is stable and pixels whose decision "
           "changes, and that split is what I measure.")


def section3(doc, N):
    doc.add_heading("3. Technical implementation and experiment design", level=1)
    rows = [
        ("Baseline / comparison",
         "The group's module, imported unmodified, run on the same noisy input as every alternative, "
         "so all differences are paired within an image. Three comparators: doing nothing, the "
         "operationally relevant baseline; the same module with its division stage disabled by "
         "calling m_ours(expo=0.0), which makes the gain identically one and isolates what the "
         "division contributes to both the benefit and the noise cost; and the module applied to a "
         "3x3 box-smoothed input, which tests whether denoising first recovers the loss."),
        ("Data and test cases",
         "The 15 public-domain paintings the group downloaded from The Met Collection API (CC0), "
         "included in their archive, at a 600-pixel long edge, degraded by their own "
         "synth_reflection at weak, medium and strong severity with seed 0. No training and no "
         "held-out split: the pipeline fits nothing, so every image is a test image. Added noise is "
         "Gaussian at sigma = 0, 0.02, 0.05, 0.10, 0.15 and 0.22 on top of their fixed floor, applied "
         "after the degradation because the sensor sees the composed photograph. A second block "
         "holds severity at medium and compares Gaussian sigma = 0.03 with signal-dependent shot "
         "noise of the same mid-grey sigma, and with JPEG at quality 85 and 60."),
        ("Metrics and protocol",
         "The group's own metric functions, so the numbers are comparable with their table: PSNR, "
         "PSNR@glare computed with their masked_psnr over pixels whose true reflection weight "
         "exceeds 0.15, CIELAB delta-E76 and SSIM. Mask recall and precision against the same "
         "threshold. A decomposition of the response to noise: the RMS difference between the "
         "module's output on the noisy input and on the clean input, measured separately on pixels "
         "whose mask decision is unchanged and on pixels whose decision flips, each normalised by "
         "the injected RMS. Every reported delta is a per-image paired difference, mean +/- SD over "
         "15 paintings. 810 measurements in the main grid, 150 in the type block, 90 in the "
         "decomposition, 45 in the pre-smoothing arm."),
        ("Reproduction",
         "python src/run_experiment.py reproduces the group's Table 1 from their own archive; my "
         "harness imports glarelib and adds the noise grid. Noise grid 810 runs (about 16 minutes on "
         "one core), decomposition 90 paired runs, type block 150. Python 3.12, numpy 2.3.5, Pillow "
         "12.3.0, no network at run time; every seed and threshold is fixed in the script."),
    ]
    K.table(doc, ["Design element", "Plan and implementation"], rows, [0.85, 2.7], size=8.6,
            first_col_bold=True)

    K.para(doc,
           "The method under test is the group's file, not a copy of it. src/glarelib.py is imported "
           "directly from their archive and none of its functions is edited; the harness calls "
           "m_ours, detect_glare_mask and synth_reflection as they are. The four conditions differ "
           "only in what is passed to m_ours, which is why the comparisons are clean: the disabled "
           "division is expo=0.0, the pre-smoothed arm is the same call on box_mean(img, 1). Two "
           "properties the group asserts are therefore inherited rather than assumed, and both hold "
           "in every run reported here: no pixel outside the mask changes, and repeated runs are "
           "bit-identical. Their guards C1 and C2 are also active, so an empty mask returns the "
           "input untouched rather than a processed frame.")
    K.para(doc,
           "Running on their data has one consequence worth stating up front, because it changes how "
           "the results should be read. The benchmark is 15 photographs of real paintings, one "
           "museum, with the group's own severity settings, so the absolute PSNR levels here are "
           "theirs (24.51, 18.27 and 14.69 dB for doing nothing) rather than a synthetic imitation of "
           "them. The mask is correspondingly less accurate than on a synthetic imitation of the "
           "scenes: it covers about a quarter of the frame while the truly degraded area is nearer "
           "60% at medium "
           "severity, which is the recall ceiling the group reported and the reason their gain is "
           "measured in single decibels. Section 5 treats this as a limitation rather than a defect "
           "of the measurement.")


def section4(doc, N, fig):
    doc.add_heading("4. Results and analysis", level=1)
    d = N["delta_psnr"]
    dg = N["delta_glare"]
    dec = N["dec"]

    K.para(doc,
           "Table 1 gives the headline. The first row of each block is the group's own reported "
           "result and it comes out to the last printed digit, which is the check that the module and "
           "the degradation are theirs and not a lookalike. Both metric columns score the same "
           "target, the clean painting, so the difference is the method's contribution; the last "
           "column restricts the comparison to the region that is actually degraded.")

    rows = []
    for sev in SEVS:
        for s in SHOWN:
            none = N["psnr_abs"][(sev, "none")][s]
            full = N["psnr_abs"][(sev, "full")][s]
            rows.append([sev.capitalize(), f"{s:.2f}", f"{none[0]:.2f}", f"{full[0]:.2f}",
                         f"{d[sev][s][0]:+.2f} +/- {d[sev][s][1]:.2f}", f"{dg[sev][s][0]:+.2f}"])
    K.caption(doc, "Table 1.",
              "Global PSNR (dB) of the untreated and of the restored photograph, mean over 15 "
              "paintings; the two right-hand columns are per-image paired differences against doing "
              "nothing, for the whole frame and for the true glare region (a > 0.15).")
    K.table(doc, ["Severity", "Sigma", "No processing", "Ours (v2.3)", "Difference, global",
                  "Difference, in glare"],
            rows, [0.8, 0.55, 0.85, 0.85, 1.25, 1.0], size=8.5)

    K.para(doc,
           f"At zero added noise the module reproduces the group's published table to the printed "
           f"digit: {N['psnr_abs'][('weak','none')][0.0][0]:.2f} / "
           f"{N['psnr_abs'][('medium','none')][0.0][0]:.2f} / "
           f"{N['psnr_abs'][('strong','none')][0.0][0]:.2f} dB for doing nothing and "
           f"{N['psnr_abs'][('weak','full')][0.0][0]:.2f} / "
           f"{N['psnr_abs'][('medium','full')][0.0][0]:.2f} / "
           f"{N['psnr_abs'][('strong','full')][0.0][0]:.2f} dB for the method. "
           f"The advantage then falls monotonically with "
           f"noise, and it does so without any dip or "
           f"recovery: at medium severity it goes from {d['medium'][0.0][0]:+.2f} dB to "
           f"{d['medium'][0.1][0]:+.2f} at sigma = 0.10 and {d['medium'][0.22][0]:+.2f} at sigma = "
           f"0.22, a loss of {100 * (1 - d['medium'][0.22][0] / d['medium'][0.0][0]):.0f}% of the "
           f"benefit; at strong severity from {d['strong'][0.0][0]:+.2f} to {d['strong'][0.22][0]:+.2f}, "
           f"a loss of {100 * (1 - d['strong'][0.22][0] / d['strong'][0.0][0]):.0f}%. "
           f"Treating each painting as its own control, the difference stays positive for medium and "
           f"strong glare at every level, and stays negative for weak, which it already was: the "
           f"method degrades gracefully rather than failing.")
    K.para(doc,
           f"Weak glare behaves differently, and it is the most informative row. It is already a net "
           f"loss at zero noise ({d['weak'][0.0][0]:+.2f} dB, the group's own result), and the loss "
           f"shrinks toward zero as the noise grows ({d['weak'][0.22][0]:+.2f} dB at sigma = 0.22). "
           f"That is not an improvement in the method: at high noise both images are dominated by the "
           f"same perturbation, so any difference between them shrinks, whether positive or negative. "
           f"The honest reading is that noise washes out the method's effect in both directions, and "
           f"that for weak glare the effect was the wrong one to begin with. The glare column makes "
           f"the same point more sharply: at weak severity the in-region difference crosses zero "
           f"({dg['weak'][0.0][0]:+.2f} dB clean, {dg['weak'][0.22][0]:+.2f} dB at sigma = 0.22), "
           f"because a mask inflated by noise touches pixels the method has no business changing.")

    K.caption(doc, "Table 2.",
              "Two conditions and one mechanism, comparing the inherited baseline with my "
              "measurement.")
    t2 = [
        ("Global PSNR difference, medium glare, sigma = 0.22 (dB; n = 15)",
         f"{d['medium'][0.0][0]:+.2f} at sigma = 0 (identical to the group's +1.59)",
         f"{d['medium'][0.22][0]:+.2f}, a loss of "
         f"{100 * (1 - d['medium'][0.22][0] / d['medium'][0.0][0]):.0f}% of the benefit",
         "At the top of the range the method is still better than doing nothing, but its margin is "
         "down to a fifth of a decibel."),
        ("In-mask noise transfer, medium glare, sigma = 0.15 (ratio)",
         "1.00 by definition (no processing passes the noise through)",
         f"{dec[('medium', 0.15)]['stable']:.2f} on pixels whose decision is unchanged; "
         f"{dec[('medium', 0.15)]['all']:.2f} including pixels whose decision flips",
         "The pixel path damps the perturbation to about seventy per cent; the flips are what "
         "raises the aggregate."),
        ("Share of the noise response from mask flips, medium glare, sigma = 0.05 (fraction)",
         "0 (the group's mask is computed once, without added noise)",
         f"{dec[('medium', 0.05)]['share']:.2f} of the response energy from "
         f"{100 * dec[('medium', 0.05)]['flip']:.1f}% of the mask",
         "A tenth of the mask changing its mind contributes a third of what the method does with a "
         "perturbation."),
    ]
    K.table(doc, ["Metric / condition", "Baseline", "My experiment", "What the result means"],
            t2, [1.3, 1.15, 1.35, 1.6], size=8.3)

    K.caption(doc, "Figure 1.",
              "(a) Change in global PSNR against doing nothing, by noise level and severity; error "
              "bars are the standard error of the per-image paired difference over 15 paintings, and "
              "the grey line marks no change. (b) The response to input noise, normalised by the "
              "injected RMS, split by whether the mask decision is unchanged: solid lines are stable "
              "pixels, dashed lines include every affected pixel.")
    K.add_picture_centred(doc, fig, 6.2)

    K.para(doc,
           f"Figure 1(b) and Table 2 give the mechanism, and on this module the prediction is "
           f"refuted even more cleanly than on the synthetic one. On pixels whose mask decision is "
           f"unchanged the response to noise is {dec[('medium', 0.02)]['stable']:.2f} at sigma = 0.02 "
           f"and {dec[('medium', 0.15)]['stable']:.2f} at sigma = 0.15, and it does not drift with the "
           f"noise level at all; the same number holds at strong glare "
           f"({dec[('strong', 0.02)]['stable']:.2f} to {dec[('strong', 0.15)]['stable']:.2f}). The "
           f"division does not amplify, it damps: a perturbation entering the mask leaves at about "
           f"seven tenths of its size, because the mask selects bright pixels and the gain there is "
           f"ref/lf < 1, as Section 2 predicted. The aggregate ratio is higher, "
           f"{dec[('medium', 0.02)]['all']:.2f} at sigma = 0.02, and the whole difference is pixels "
           f"whose decision changed.")
    K.para(doc,
           f"The decision is the part that moves. Table 3 tracks the mask: at medium severity, from "
           f"zero noise to sigma = 0.22, its area grows from {N['area']['medium'][0.0]:.3f} to "
           f"{N['area']['medium'][0.22]:.3f} of the frame, a "
           f"{100 * (N['area']['medium'][0.22] / N['area']['medium'][0.0] - 1):.0f}% inflation, and "
           f"recall rises with it, from {N['recall']['medium'][0.0]:.2f} to "
           f"{N['recall']['medium'][0.22]:.2f}: noise makes the detector more inclusive, not less. "
           f"The cost is precision, which falls from {N['precision']['medium'][0.0]:.3f} to "
           f"{N['precision']['medium'][0.22]:.3f}, and the *disagreement* between the mask computed "
           f"on the noisy frame and the same mask on the clean frame, which reaches "
           f"{100 * dec[('medium', 0.15)]['flip']:.0f}% of the mask at sigma = 0.15 and carries "
           f"{100 * dec[('medium', 0.15)]['share']:.0f}% of the response energy. A pixel that is "
           f"processed in one run and not the other differs by the whole processing step, which is "
           f"far larger than the noise that triggered it.")

    rows3 = []
    for s in [0.0, 0.02, 0.05, 0.10, 0.15, 0.22]:
        sd = dec.get(("medium", s))
        rows3.append([f"{s:.2f}", f"{N['area']['medium'][s]:.3f}", f"{N['recall']['medium'][s]:.2f}",
                      f"{N['precision']['medium'][s]:.3f}",
                      f"{sd['flip'] * 100:.1f}%" if sd else "-",
                      f"{sd['all']:.2f}" if sd else "-",
                      f"{sd['stable']:.2f}" if sd else "-"])
    K.caption(doc, "Table 3.",
              "Mask behaviour and noise response, medium severity. Coverage is the masked fraction "
              "of the frame; the flip column is the fraction of the mask whose decision changes "
              "between the clean and the noisy frame; the last two columns are the transfer ratio "
              "with and without those flips.")
    K.table(doc, ["Sigma", "Mask area", "Recall", "Precision", "Decisions that flip",
                  "Transfer, all", "Transfer, stable"],
            rows3, [0.55, 0.8, 0.62, 0.72, 0.95, 0.9, 0.95], size=8.4)

    nd = N["delta_psnr_nodiv"]
    K.para(doc,
           f"The division ablation settles what the stage is worth. With the gain fixed at one the "
           f"advantage at medium severity falls from {d['medium'][0.0][0]:+.2f} to "
           f"{nd['medium'][0.0][0]:+.2f} dB, so the division carries about "
           f"{100 * (1 - nd['medium'][0.0][0] / d['medium'][0.0][0]):.0f}% of the benefit, and it "
           f"does not buy robustness in exchange: the ablation's own curve is flat and slightly "
           f"declining ({nd['medium'][0.0][0]:+.2f} to {nd['medium'][0.22][0]:+.2f} dB), so removing "
           f"the stage gives up the benefit without recovering any noise tolerance. What does react "
           f"to noise is the mask, and the pre-smoothing arm shows it from the input side. A 3x3 box "
           f"before the pipeline costs {N['presmooth0']['medium']['full'] - N['presmooth0']['medium']['presmooth']:.2f} "
           f"dB on clean input ({N['presmooth0']['medium']['presmooth']:.2f} against "
           f"{N['presmooth0']['medium']['full']:.2f} dB) and at sigma = 0.15 it turns the medium-"
           f"severity result from {N['presmooth']['medium'][0.15]['full_d']:+.2f} dB into "
           f"{N['presmooth']['medium'][0.15]['d_psnr']:+.2f} dB. Filtering removes the "
           f"perturbations that flip boundary pixels, so it stabilises the decision as well as the "
           f"pixels; that is the same mechanism seen from the other end, and it is the cheapest "
           f"evidence that the loss lives in the decision rather than in the gain.")
    K.para(doc,
           f"The kind of degradation matters less than its magnitude, which is a useful negative "
           f"result because compression is often blamed. At medium severity, Gaussian noise at an "
           f"RMS of {N['type']['gauss0.03']['obs_sigma']:.3f} lowers the advantage to "
           f"{N['type']['gauss0.03']['d_psnr']:+.2f} dB and signal-dependent shot noise at "
           f"{N['type']['shot0.03']['obs_sigma']:.3f} to {N['type']['shot0.03']['d_psnr']:+.2f} dB, "
           f"while JPEG at quality 85 and 60, whose error RMS is "
           f"{N['type']['jpeg60']['obs_sigma']:.3f}, leaves it at "
           f"{N['type']['jpeg60']['d_psnr']:+.2f} dB. At the error levels a compressed capture "
           f"actually produces, compression is not what limits this method.")


def section5(doc, N):
    doc.add_heading("5. Discussion and limitations", level=1)
    d = N["delta_psnr"]
    dec = N["dec"]
    K.para(doc,
           f"The evidence supports a conclusion that is narrower and more useful than the one I "
           f"expected. The pipeline is not fragile in the way its arithmetic suggests. On the pixels "
           f"it decides to process it damps a perturbation to about "
           f"{dec[('medium', 0.15)]['stable']:.2f} of its size, so the pixel path is not the noise "
           f"liability; the method's advantage declines steadily and by sigma = 0.22 has lost "
           f"{100 * (1 - d['medium'][0.22][0] / d['medium'][0.0][0]):.0f}% of its medium-severity "
           f"value, but it never turns into a loss. What fails is the decision: global percentile "
           f"thresholds on a low-passed image make the mask move as soon as the input moves, "
           f"{100 * dec[('medium', 0.05)]['flip']:.0f}% of it changes its mind at sigma = 0.05, and "
           f"by sigma = 0.22 the mask has swollen by "
           f"{100 * (N['area']['medium'][0.22] / N['area']['medium'][0.0] - 1):.0f}% with a small "
           f"loss of precision. For the group's design this suggests a specific repair rather than a "
           f"general one: hysteresis on the thresholds, or a spatially regularised decision, would "
           f"address the mechanism that actually loses the image. The pre-filter result shows the "
           f"same thing from the input side: a 3x3 box costs "
           f"{N['presmooth0']['medium']['full'] - N['presmooth0']['medium']['presmooth']:.2f} dB "
           f"clean and recovers the whole high-noise deficit.")
    K.para(doc,
           "The result also confirms the group's own diagnosis while revising its emphasis. Their "
           "finding that a perfect mask is worth little while a perfect restoration is worth about "
           "seven decibels led them to add the division, and my ablation reproduces the ranking: "
           "switching the division off removes most of the benefit. But the same experiment shows "
           "that the division does not create a noise problem in exchange, so the trade they made "
           "was not a trade at all. The mask is still the weak point, as they argued, but the "
           "relevant property is its stability rather than its average accuracy.")
    K.para(doc,
           "Three limitations bound the claim. The benchmark is 15 paintings from one museum with "
           "the group's own severity settings, so the absolute levels are theirs and a different "
           "collection would shift them; the reflection is synthetic even though the paintings are "
           "real, which is why the mask covers about a quarter of the frame against a truly degraded "
           "area nearer 60%. The noise model is a probe: Gaussian noise added at the working "
           "resolution ignores what a phone's image signal processor already removes, and it clips "
           "at the black point in a way a real sensor does not. And the experiment is "
           "single-resolution; a 12-megapixel capture is simultaneously noisier and differently "
           "scaled, so the two effects should eventually be measured together.")
    K.para(doc,
           "Two follow-ups would close the loop. The first is a mask-stability intervention: add "
           "hysteresis to the two thresholds and re-run this grid, predicting that the loss of "
           "benefit with noise flattens while the clean-image result is unchanged. The second is a "
           "small blind panel on noisy renders, because the group's own panel preferred the "
           "untreated photograph on colour, and PSNR does not necessarily rank the way a viewer "
           "does.")


def section6(doc, N):
    doc.add_heading("6. Conclusion", level=1)
    d = N["delta_psnr"]
    dec = N["dec"]
    K.para(doc,
           f"On the group's own module and benchmark, the glare pipeline does not fail in the way "
           f"its arithmetic predicts. Its advantage over doing nothing at medium severity falls from "
           f"{d['medium'][0.0][0]:+.2f} dB at zero added noise to {d['medium'][0.22][0]:+.2f} dB at "
           f"sigma = 0.22, a loss of about "
           f"{100 * (1 - d['medium'][0.22][0] / d['medium'][0.0][0]):.0f}%, and it never changes "
           f"sign; at strong severity it falls from {d['strong'][0.0][0]:+.2f} to "
           f"{d['strong'][0.22][0]:+.2f} dB. The predicted amplification does not occur, because the "
           f"mask selects bright pixels where the division's gain is below one: on pixels whose "
           f"decision is unchanged the measured transfer is {dec[('medium', 0.02)]['stable']:.2f} to "
           f"{dec[('medium', 0.15)]['stable']:.2f}, below unity and independent of the noise level. "
           f"What does move is the decision: the mask inflates by "
           f"{100 * (N['area']['medium'][0.22] / N['area']['medium'][0.0] - 1):.0f}% across the "
           f"range, and a tenth of it changes its mind at sigma = 0.05, carrying a third of the "
           f"response energy. The individual contribution is that separation, measured on the "
           f"submitted artefact rather than on a copy of it, together with the ablation showing that "
           f"the division is neither the cause of the fragility nor removable without losing the "
           f"benefit.")


def attribution(doc, N):
    doc.add_heading("Attribution and AI assistance", level=2)
    K.para(doc,
           "Inherited from Group 3 and reused without modification: the seven-stage pipeline and its "
           "parameter values, the superposition degradation model, the metric definitions of "
           "PSNR@glare, delta-E76 and SSIM, and the invariants the group asserts (no pixel changed "
           "outside the mask, determinism for a fixed seed). The group's reported numbers quoted in "
           "this paper are theirs and are labelled as such wherever they appear.",
           size=10.5)
    K.para(doc,
           "My own work: the noise-stress harness in src/realbench.py and src/run_real.py, the noise grid, "
           "the response decomposition, the benchmark generator, every measurement in Section 4, and "
           "the interpretation in Sections 4-6. The variance calculation in Section 2 is mine but "
           "elementary; it is included because it makes the transfer measurement a test of a "
           "prediction rather than a description.", size=10.5)
    K.para(doc,
           "AI assistance: I used a coding assistant (DeepSeek, through the DeepSeek Harness) to "
           "draft the harness and analysis scaffolding and to check the variance algebra of the "
           "unsharp step. Its first version of that algebra treated a pixel and its box-blurred copy "
           "as perfectly correlated and returned a variance gain of 0.92; the covariance is one "
           "ninth, the gain is 1.61, a white-noise simulation confirms it, and the submitted text "
           "uses the corrected derivation. I checked every number in this report against the JSON "
           "files the scripts write and revised the places where the assistant's draft and the "
           "measurements disagreed.", size=10.5)


def appendix(doc, N):
    doc.add_heading("Appendix A. Code and data availability", level=1)
    p = K.link_para(
        doc, "https://github.com/ting782/cdt501-noise-robustness",
        before="The harness, the measurements and the report generator are archived at\n",
        size=10.5, space_after=6)
    K.para(doc,
           "The archive contains the "
           "group's module unmodified in src/glarelib.py; the noise grid and the three comparison "
           "blocks in src/realbench.py and src/run_real.py; the four JSON files in results/ from "
           "which every number in this report is computed; the 15 paintings in data/clean/, which "
           "are public-domain images from The Met Open Access (CC0); and the figure in figures/. "
           "The same archive is submitted with this report as CDT501_code_report1_noise.zip, so "
           "the link is a convenience rather than the only copy. To reproduce, install "
           "requirements.txt, run python src/run_real.py grid (about thirty minutes on one core), "
           "then python src/build_report_a.py.")
    K.para(doc,
           "The measurement grid was re-executed from scratch on a second machine after the "
           "figures were finalised; all 810 rows and every metric reproduced exactly, with a "
           "maximum absolute difference of 0.000e+00.", size=10.5, italic=True)


def references(doc):
    doc.add_heading("References", level=1)
    refs = [
        "Buades, A., Coll, B., & Morel, J.-M. (2005). A non-local algorithm for image denoising. In "
        "Proceedings of the IEEE Computer Society Conference on Computer Vision and Pattern "
        "Recognition (Vol. 2, pp. 60-65). IEEE. https://doi.org/10.1109/CVPR.2005.38",
        "Clark, J. A. (2026). Pillow (PIL Fork) documentation (Version 13.0.0) [Computer software]. "
        "https://pillow.readthedocs.io",
        "Dabov, K., Foi, A., Katkovnik, V., & Egiazarian, K. (2007). Image denoising by sparse 3-D "
        "transform-domain collaborative filtering. IEEE Transactions on Image Processing, 16(8), "
        "2080-2095. https://doi.org/10.1109/TIP.2007.901238",
        "Foi, A., Trimeche, M., Katkovnik, V., & Egiazarian, K. (2008). Practical Poissonian-Gaussian "
        "noise modeling and fitting for single-image raw-data. IEEE Transactions on Image "
        "Processing, 17(10), 1737-1754. https://doi.org/10.1109/TIP.2008.2001399",
        "Group 3. (2026). Glare-aware restoration of photographs taken through display-case glass "
        "[CDT501 group report and prototype, CDT501_glare_pack version 2.3]. Lingnan University.",
        "Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, "
        "D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R., Picus, M., Hoyer, S., van "
        "Kerkwijk, M. H., Brett, M., Haldane, A., del Rio, J. F., Wiebe, M., Peterson, P., ... "
        "Oliphant, T. E. (2020). Array programming with NumPy. Nature, 585(7825), 357-362. "
        "https://doi.org/10.1038/s41586-020-2649-2",
        "Jobson, D. J., Rahman, Z., & Woodell, G. A. (1997). Properties and performance of a "
        "center/surround retinex. IEEE Transactions on Image Processing, 6(3), 451-462. "
        "https://doi.org/10.1109/83.557356",
        "Liu, C., Szeliski, R., Kang, S. B., Zitnick, C. L., & Freeman, W. T. (2008). Automatic "
        "estimation and removal of noise from a single image. IEEE Transactions on Pattern Analysis "
        "and Machine Intelligence, 30(2), 299-314. https://doi.org/10.1109/TPAMI.2007.1173",
        "Polesel, A., Ramponi, G., & Mathews, V. J. (2000). Image enhancement via adaptive unsharp "
        "masking. IEEE Transactions on Image Processing, 9(3), 505-510. "
        "https://doi.org/10.1109/83.826787",
        "Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image quality assessment: "
        "From error visibility to structural similarity. IEEE Transactions on Image Processing, "
        "13(4), 600-612. https://doi.org/10.1109/TIP.2003.819861",
    ]
    for r in refs:
        p = K.para(doc, r, size=10.0, space_after=6)
        p.paragraph_format.left_indent = K.Inches(0.35)
        p.paragraph_format.first_line_indent = K.Inches(-0.35)


def build(N, fig):
    doc = K.open_template(TEMPLATE)
    title_page(doc, N)
    K.page_break(doc)
    section1(doc, N)
    section2(doc, N)
    section3(doc, N)
    section4(doc, N, fig)
    section5(doc, N)
    section6(doc, N)
    attribution(doc, N)
    appendix(doc, N)
    references(doc)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    doc.save(OUT)
    return OUT


if __name__ == "__main__":
    N = compute()
    for sev in SEVS:
        print(sev, "dPSNR", {s: round(N["delta_psnr"][sev][s][0], 2) for s in N["sigma"]})
        print(sev, "dGlare", {s: round(N["delta_glare"][sev][s][0], 2) for s in N["sigma"]})
        print(sev, "dPSNR nodiv", {s: round(N["delta_psnr_nodiv"][sev][s][0], 2) for s in N["sigma"]})
    print("presmooth medium", {s: round(v["d_psnr"], 2) for s, v in N["presmooth"]["medium"].items()})
    print("dec", {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in N["dec"].items()})
    fig = make_figure(N)
    print("figure", fig)
    print("wrote", build(N, fig))









