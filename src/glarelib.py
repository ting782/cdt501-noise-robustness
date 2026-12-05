"""glarelib.py -- core library for the CDE501 artefact-photo glare study.

Everything here uses only numpy + Pillow so that the whole pipeline runs in the
bare DSH runtime (no opencv / scipy / torch required).

Physical model used for the synthetic benchmark
-----------------------------------------------
Glass in front of a painting transmits the scene and adds a reflected layer:

    I_obs(x) = (1 - a(x)) * I_scene(x) + a(x) * R(x)  +  noise

* a(x)  : spatially varying reflection strength (0 = pure glass, 1 = mirror)
* R(x)  : reflected world (window light, ceiling tubes, visitor silhouette)
* the (1 - a) factor models the transmission loss that flattens contrast

This is the standard simplified linear superposition model used in the
single-image reflection-removal literature.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

EPS = 1e-8
SEVERITIES = ("weak", "medium", "strong")

# ---------------------------------------------------------------- image io


def load_rgb(path: str, long_edge: int | None = None) -> np.ndarray:
    """Load an image as float32 RGB in [0, 1]."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        if long_edge is not None and max(im.size) > long_edge:
            w, h = im.size
            s = long_edge / max(w, h)
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
        return np.asarray(im, dtype=np.float32) / 255.0


def save_rgb(arr: np.ndarray, path: str) -> None:
    """Save a float32 [0,1] RGB array as PNG (lossless: keeps the comparison fair)."""
    out = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(out, mode="RGB").save(path)


def to_gray(arr: np.ndarray) -> np.ndarray:
    """Rec.601 luma in [0,1]."""
    return (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)


# ------------------------------------------------------------- convolution


def _fft_gauss_kernel(shape: tuple[int, int], sigma: float) -> np.ndarray:
    h, w = shape
    fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
    fx = np.fft.fftfreq(w).astype(np.float32)[None, :]
    return np.exp(-2.0 * (np.pi ** 2) * (sigma ** 2) * (fx ** 2 + fy ** 2)).astype(np.float32)


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur via FFT with reflect padding (avoids wrap-around artefacts)."""
    if sigma <= 0.05:
        return img.astype(np.float32).copy()
    pad = int(np.ceil(sigma * 3))
    h, w = img.shape[:2]
    kernel = _fft_gauss_kernel((h + 2 * pad, w + 2 * pad), sigma)

    def _one(chan: np.ndarray) -> np.ndarray:
        p = np.pad(chan, ((pad, pad), (pad, pad)), mode="reflect")
        out = np.fft.ifft2(np.fft.fft2(p) * kernel).real
        return out[pad:pad + h, pad:pad + w].astype(np.float32)

    if img.ndim == 2:
        return _one(img)
    return np.stack([_one(img[..., c]) for c in range(img.shape[2])], axis=-1)


def box_mean(img: np.ndarray, radius: int) -> np.ndarray:
    """Fast box filter through an integral image (used for local statistics)."""
    r = int(radius)
    if r < 1:
        return img.astype(np.float32).copy()

    def _one(chan: np.ndarray) -> np.ndarray:
        p = np.pad(chan.astype(np.float64), r, mode="reflect")
        ii = p.cumsum(0).cumsum(1)
        ii = np.pad(ii, ((1, 0), (1, 0)), mode="constant")
        k = 2 * r + 1
        out = (ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]) / (k * k)
        return out.astype(np.float32)

    if img.ndim == 2:
        return _one(img)
    return np.stack([_one(img[..., c]) for c in range(img.shape[2])], axis=-1)


# ------------------------------------------------------------------ colour


def rgb_to_lab(arr: np.ndarray) -> np.ndarray:
    """sRGB (D65) -> CIELAB, vectorised."""
    rgb = np.clip(arr, 0.0, 1.0).astype(np.float64)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]], dtype=np.float64)
    xyz = lin @ m.T
    white = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    t = xyz / white
    d = 6.0 / 29.0
    f = np.where(t > d ** 3, np.cbrt(t), t / (3 * d ** 2) + 4.0 / 29.0)
    return np.stack([116.0 * f[..., 1] - 16.0,
                     500.0 * (f[..., 0] - f[..., 1]),
                     200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def delta_e76(a: np.ndarray, b: np.ndarray) -> float:
    """Mean CIEDE76 colour difference (lower is better)."""
    la, lb = rgb_to_lab(a), rgb_to_lab(b)
    return float(np.mean(np.sqrt(np.sum((la - lb) ** 2, axis=-1))))


# ----------------------------------------------------------------- metrics


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(1.0 / mse))


def ssim(a: np.ndarray, b: np.ndarray, sigma: float = 1.5, crop: int = 5) -> float:
    """Mean SSIM over channels with a Gaussian window (11x11 equivalent at sigma=1.5)."""
    vals = []
    for c in range(a.shape[2]):
        x = a[..., c].astype(np.float32)
        y = b[..., c].astype(np.float32)
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ux, uy = gaussian_blur(x, sigma), gaussian_blur(y, sigma)
        uxx, uyy, uxy = (gaussian_blur(x * x, sigma), gaussian_blur(y * y, sigma),
                         gaussian_blur(x * y, sigma))
        vx, vy, vxy = uxx - ux * ux, uyy - uy * uy, uxy - ux * uy
        s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux ** 2 + uy ** 2 + c1) * (vx + vy + c2))
        vals.append(float(np.mean(s[crop:-crop, crop:-crop])))
    return float(np.mean(vals))


# ------------------------------------------------- synthetic degradation


def _gauss_spot(h: int, w: int, cx: float, cy: float, sx: float, sy: float,
                theta: float = 0.0) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xr = (xx - cx) * np.cos(theta) + (yy - cy) * np.sin(theta)
    yr = -(xx - cx) * np.sin(theta) + (yy - cy) * np.cos(theta)
    return np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2)).astype(np.float32)


def _tube(h: int, w: int, cx: float, cy: float, length: float, width: float,
          theta: float) -> np.ndarray:
    """Rotated soft-edged rectangular light tube (fluorescent strip)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xr = (xx - cx) * np.cos(theta) + (yy - cy) * np.sin(theta)
    yr = -(xx - cx) * np.sin(theta) + (yy - cy) * np.cos(theta)
    along = np.clip(1.0 - np.abs(xr) / (length / 2 + EPS), 0, 1) ** 0.35
    across = np.exp(-0.5 * (yr / (width / 2)) ** 2 * 2.0)
    return (along * across).astype(np.float32)


def synth_reflection(clean: np.ndarray, severity: str = "medium", seed: int = 0,
                     return_layers: bool = False):
    """Add a synthetic glass-reflection layer to a clean painting photo.

    Returns the degraded image, or (degraded, alpha, reflected) when
    return_layers=True so that the oracle upper bound can be computed.
    """
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be one of {SEVERITIES}")
    rng = np.random.default_rng(seed)
    h, w = clean.shape[:2]

    cfg = {
        "weak":   dict(base=0.05, tube_amp=0.32, spot_amp=0.36, sil_amp=0.10,
                       n_tubes=1, n_spots=1, blur=0.4, noise=0.004),
        "medium": dict(base=0.08, tube_amp=0.52, spot_amp=0.58, sil_amp=0.18,
                       n_tubes=2, n_spots=2, blur=0.8, noise=0.006),
        "strong": dict(base=0.12, tube_amp=0.75, spot_amp=0.82, sil_amp=0.28,
                       n_tubes=3, n_spots=3, blur=1.25, noise=0.009),
    }[severity]

    alpha = np.full((h, w), cfg["base"], dtype=np.float32)

    # reflected world starts dark, gets lit by the light sources below
    reflected = np.zeros((h, w, 3), dtype=np.float32)

    # 1) large soft window light (cool daylight)
    for _ in range(cfg["n_spots"]):
        spot = _gauss_spot(h, w,
                           cx=rng.uniform(0.05, 0.95) * w,
                           cy=rng.uniform(0.05, 0.95) * h,
                           sx=rng.uniform(0.12, 0.30) * w,
                           sy=rng.uniform(0.12, 0.30) * h,
                           theta=rng.uniform(0, np.pi))
        amp = cfg["spot_amp"] * rng.uniform(0.7, 1.0)
        alpha = np.maximum(alpha, amp * spot)
        tint = np.array([0.86, 0.93, 1.00], dtype=np.float32) * rng.uniform(0.95, 1.0)
        reflected += spot[..., None] * tint

    # 2) ceiling fluorescent tubes (thin, bright, slightly green-white)
    for _ in range(cfg["n_tubes"]):
        tube = _tube(h, w,
                     cx=rng.uniform(0.0, 1.0) * w,
                     cy=rng.uniform(0.05, 0.95) * h,
                     length=rng.uniform(0.35, 0.95) * max(h, w),
                     width=rng.uniform(0.02, 0.06) * max(h, w),
                     theta=rng.uniform(-0.6, 0.6))
        amp = cfg["tube_amp"] * rng.uniform(0.75, 1.0)
        alpha = np.maximum(alpha, amp * tube)
        tint = np.array([0.97, 1.00, 0.94], dtype=np.float32)
        reflected += tube[..., None] * tint

    # 3) visitor silhouette / large dim body reflection (very low frequency)
    sil = _gauss_spot(h, w,
                      cx=rng.uniform(0.1, 0.9) * w,
                      cy=rng.uniform(0.3, 1.1) * h,
                      sx=rng.uniform(0.25, 0.45) * w,
                      sy=rng.uniform(0.35, 0.6) * h,
                      theta=rng.uniform(-0.3, 0.3))
    alpha = np.maximum(alpha, cfg["sil_amp"] * sil)
    reflected += sil[..., None] * np.array([0.35, 0.33, 0.32], dtype=np.float32)

    # a dim ambient reflected world so the reflection is not pure black
    reflected += 0.05

    alpha = np.clip(alpha, 0.0, 0.90)
    reflected = np.clip(reflected, 0.0, 1.0)

    degraded = (1.0 - alpha[..., None]) * clean + alpha[..., None] * reflected

    # glass is not optically flat: mild defocus + sensor noise + slight vignette
    degraded = gaussian_blur(degraded, cfg["blur"])
    degraded = degraded + rng.normal(0.0, cfg["noise"], degraded.shape).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    degraded *= (1.0 - 0.06 * r2)[..., None]
    degraded = np.clip(degraded, 0.0, 1.0).astype(np.float32)

    if return_layers:
        return degraded, alpha.astype(np.float32), reflected.astype(np.float32)
    return degraded


# ---------------------------------------------------------------- methods


def m_identity(img: np.ndarray) -> np.ndarray:
    """Do nothing. The honest baseline."""
    return img.copy()


def m_illum_div(img: np.ndarray, sigma: float = 0.10) -> np.ndarray:
    """Homomorphic style illumination correction: divide by a very large-scale blur."""
    s = sigma * max(img.shape[:2])
    base = gaussian_blur(img, s)
    out = img / np.maximum(base, 0.02)
    out *= float(np.mean(base))
    return np.clip(out, 0.0, 1.0)


def _ssr_channel(chan: np.ndarray, sigma: float) -> np.ndarray:
    blur = gaussian_blur(chan, sigma)
    out = np.log(chan + 0.01) - np.log(blur + 0.01)
    return out


def m_retinex_ssr(img: np.ndarray, sigma: float = 15.0) -> np.ndarray:
    """Single-Scale Retinex on each channel, rescaled per channel."""
    out = np.stack([_ssr_channel(img[..., c], sigma) for c in range(3)], axis=-1)
    lo = np.percentile(out, 1)
    hi = np.percentile(out, 99)
    return np.clip((out - lo) / max(hi - lo, EPS), 0.0, 1.0).astype(np.float32)


def m_retinex_msr(img: np.ndarray, sigmas=(8.0, 30.0, 90.0)) -> np.ndarray:
    """Multi-Scale Retinex (Jobson et al.): average of three SSR scales."""
    acc = np.zeros_like(img, dtype=np.float32)
    for s in sigmas:
        acc += np.stack([_ssr_channel(img[..., c], s) for c in range(3)], axis=-1)
    out = acc / len(sigmas)
    lo, hi = np.percentile(out, 1), np.percentile(out, 99)
    return np.clip((out - lo) / max(hi - lo, EPS), 0.0, 1.0).astype(np.float32)


def m_clahe_like(img: np.ndarray, tiles: int = 8, clip: float = 3.0) -> np.ndarray:
    """Tile-wise histogram equalisation with bilinear blending (CLAHE-like)."""
    h, w = img.shape[:2]
    luma = to_gray(img)
    th, tw = int(np.ceil(h / tiles)), int(np.ceil(w / tiles))
    maps = np.zeros((tiles, tiles, 256), dtype=np.float32)
    for i in range(tiles):
        for j in range(tiles):
            patch = luma[i * th:(i + 1) * th, j * tw:(j + 1) * tw]
            if patch.size == 0:
                continue
            hist = np.bincount((patch * 255).astype(np.int32).ravel(), minlength=256).astype(np.float32)
            limit = max(clip * hist.mean(), 1.0)
            excess = np.maximum(hist - limit, 0).sum()
            hist = np.minimum(hist, limit) + excess / 256.0
            cdf = np.cumsum(hist) / max(hist.sum(), EPS)
            maps[i, j] = cdf

    idx = (luma * 255).astype(np.int32)
    out = np.zeros((h, w), dtype=np.float32)
    for i in range(tiles):
        for j in range(tiles):
            y0, y1 = i * th, min((i + 1) * th, h)
            x0, x1 = j * tw, min((j + 1) * tw, w)
            if y0 >= y1 or x0 >= x1:
                continue
            out[y0:y1, x0:x1] = maps[i, j][idx[y0:y1, x0:x1]]

    out = gaussian_blur(out, 2.0)  # soften tile seams
    gain = out / np.maximum(luma, EPS)
    gain = np.clip(gain, 0.5, 2.0)
    return np.clip(img * gain[..., None], 0.0, 1.0).astype(np.float32)


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    return (box_mean(mask.astype(np.float32), radius) > 1e-6).astype(np.float32)


def _erode(mask: np.ndarray, radius: int) -> np.ndarray:
    return (box_mean(mask.astype(np.float32), radius) > 0.999).astype(np.float32)


def detect_glare_mask(img: np.ndarray, pct_bright: float = 74.0,
                      pct_sat: float = 45.0, sigma_frac: float = 0.04,
                      verbose: bool = False) -> np.ndarray:
    """Heuristic glare mask.

    Cues used, in order of how well they survived testing:
      * low-frequency luminance   -- a reflection adds a smooth light field
      * low saturation            -- it adds white light, washing colour out
      * local flatness            -- rejected: with alpha < 1 the paint texture
                                     still shows through, so this cue missed most
                                     of the true glare area (24% recall on 61%)
    """
    luma = to_gray(img)
    sigma = max(6.0, sigma_frac * max(img.shape[:2]))
    low = gaussian_blur(luma, sigma)

    mx = img.max(axis=-1)
    mn = img.min(axis=-1)
    sat = (mx - mn) / np.maximum(mx, 1e-3)
    sat_low = gaussian_blur(sat, sigma)

    mask = ((low > np.percentile(low, pct_bright))
            & (sat_low < np.percentile(sat_low, pct_sat))).astype(np.float32)
    mask = _erode(_dilate(mask, 4), 2)   # close holes, then trim the ragged edge
    mask = _dilate(mask, 2)
    if verbose:
        print(f"    glare mask covers {100.0 * mask.mean():.1f}% of pixels")
    return np.clip(mask, 0, 1)


def _diffuse_fill(img: np.ndarray, mask: np.ndarray, iters: int = 40) -> np.ndarray:
    """Fill masked pixels by multi-scale diffusion from the known border.

    Box filters (integral images) keep each pass O(N) instead of the O(N log N)
    of an FFT convolution, and this runs dozens of times per image.
    """
    out = img.astype(np.float32).copy()
    known = (1.0 - mask)[..., None]
    out = out * known + box_mean(out, 16) * mask[..., None]

    radii = (8, 4, 2, 1)
    per_radius = max(1, iters // len(radii))
    for r in radii:
        for _ in range(per_radius):
            smooth = box_mean(out, r)
            out = out * known + smooth * mask[..., None]
    return out


def m_ours(img: np.ndarray, iters: int = 30, pct_bright: float = 74.0,
           expo: float = 0.60, return_mask: bool = False):
    """Structure-preserving glare suppression (proposed method).

    The physics is a superposition:  I_obs = (1-a)*I + a*R.
    Removing the reflection therefore needs TWO operations, and an early version
    only did the first:

      Stage 1  estimate the reflection-free scene from valid pixels (diffusion)
      Stage 2  subtract the *excess* brightness above that estimate
               -> removes the additive light, keeps the surviving texture
      Stage 3  **divide** by the normalised low-frequency illumination inside the
               mask -> restores the contrast gain 1/(1-a) that the glass destroyed

    Stage 3 is what the first version was missing. A diagnosis on oracle masks
    showed that a perfect mask only buys +0.09..0.14 dB, while algebraically
    undoing the superposition is worth ~7 dB -- i.e. the bottleneck was the
    restoration, not the detection. Adding the masked division raised medium-glare
    PSNR from 18.58 to 19.89 dB and strong from 14.87 to 16.47 dB (15-painting
    benchmark, painting-wise validation 19.84 / 16.47 mean over 5 folds).

    Stage 3 stays strictly inside the mask: a global stretch was tried and it
    wrecked the ~88% of pixels that were never degraded.

    Parameters chosen by painting-wise cross-validation (never on the test
    painting): pct_bright=74, expo=0.60.
    """
    mask = detect_glare_mask(img, pct_bright=pct_bright)
    cov = float(mask.mean())
    if cov < 1e-4:                      # C1: nothing detected -> return the input untouched
        return (img.copy(), mask) if return_mask else img.copy()
    if cov > 0.80:                      # C2: too much of the frame selected -> low trust
        print(f"    [C2] glare mask covers {100.0 * cov:.0f}% of the frame - low trust")

    filled = _diffuse_fill(img, mask, iters=iters)
    cur, tgt = to_gray(img), to_gray(filled)

    # Stage 2: remove the additive light (only pull down, never up)
    excess = np.clip(cur - tgt, 0.0, None) * mask
    out = np.clip(img - excess[..., None], 0.0, 1.0)

    # Stage 3: restore the contrast gain lost to transmission (1 - a).
    # Dividing by the normalised illumination brightens the dimmed detail; the
    # exponent controls how aggressive that recovery is.
    ref = float(np.mean(tgt)) + 1e-3
    gain = np.clip((ref / np.maximum(tgt, 0.05)) ** expo, 0.6, 2.4)[..., None]
    divided = np.clip(out * gain, 0.0, 1.0)
    out = out * (1.0 - mask[..., None]) + divided * mask[..., None]

    local = gaussian_blur(to_gray(out), 5.0)[..., None]
    out = np.clip(out + 0.30 * (out - local) * mask[..., None], 0.0, 1.0)
    out = out.astype(np.float32)
    return (out, mask) if return_mask else out


def m_oracle(img: np.ndarray, alpha: np.ndarray, reflected: np.ndarray) -> np.ndarray:
    """Upper bound: invert the superposition model with the true layers (not realistic)."""
    out = (img - alpha[..., None] * reflected) / np.maximum(1.0 - alpha[..., None], 0.10)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


METHODS = {
    "identity": m_identity,
    "illum_div": m_illum_div,
    "retinex_ssr": m_retinex_ssr,
    "retinex_msr": m_retinex_msr,
    "clahe_like": m_clahe_like,
    "ours": m_ours,
}
