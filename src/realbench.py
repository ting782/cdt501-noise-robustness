"""Adapter: run experiments on the group's original module and paintings.

Nothing here re-implements the pipeline -- `glarelib` is imported unmodified from
the group archive, so `m_ours` is exactly the submitted method.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "data").is_dir() else HERE
sys.path.insert(0, str(HERE))
import glarelib as G  # noqa: E402

CLEAN = ROOT / "data" / "clean"
SEVERITIES = ("weak", "medium", "strong")
GLARE_THR = 0.15


def images():
    return sorted(CLEAN.glob("*.jpg"))


def clean_image(idx: int, long_edge: int = 600) -> np.ndarray:
    return G.load_rgb(str(images()[idx]), long_edge)


def degrade(clean: np.ndarray, severity: str, seed: int = 0):
    """The group's own degradation, including its blur, noise floor and vignette."""
    return G.synth_reflection(clean, severity, seed=seed, return_layers=True)


def run(img: np.ndarray, cond: str):
    """One of the conditions compared in the report."""
    if cond == "none":
        return img.copy(), np.zeros(img.shape[:2], dtype=np.float32)
    if cond == "full":
        return G.m_ours(img, return_mask=True)
    if cond == "nodiv":                      # division stage off: gain == 1
        return G.m_ours(img, expo=0.0, return_mask=True)
    if cond == "presmooth":                  # 3x3 box in front of the pipeline
        return G.m_ours(G.box_mean(img, 1), return_mask=True)
    raise ValueError(cond)


def masked_psnr(ref, test, mask) -> float:
    """Identical to run_experiment.masked_psnr: over truly reflected pixels."""
    if mask is None or int(mask.sum()) < 100:
        return float("nan")
    d = (ref.astype(np.float64) - test.astype(np.float64))[mask]
    mse = float(np.mean(d ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(1.0 / mse))


def measure(truth, out, alpha, mask=None, do_ssim=True) -> dict:
    g = alpha > GLARE_THR
    rec = {
        "psnr": G.psnr(truth, out),
        "psnr_glare": masked_psnr(truth, out, g),
        "de76": G.delta_e76(truth, out),
    }
    if do_ssim:
        rec["ssim"] = G.ssim(truth, out)
    if mask is not None and mask.any() and g.any():
        e = mask > 0.5
        tp = float(np.logical_and(e, g).sum())
        rec["mask_area"] = float(e.mean())
        rec["recall"] = tp / float(g.sum())
        rec["precision"] = tp / float(max(e.sum(), 1))
        rec["iou"] = tp / float(np.logical_or(e, g).sum())
    return rec


def add_gaussian(img, sigma, seed=0):
    if sigma <= 0:
        return img.copy()
    rng = np.random.default_rng(30_000 + seed)
    return np.clip(img + rng.normal(0.0, sigma, img.shape).astype(np.float32), 0, 1)


def add_shot(img, sigma_mid, seed=0):
    rng = np.random.default_rng(40_000 + seed)
    var = (sigma_mid ** 2) * (0.35 + 0.9 * img)
    return np.clip(img + rng.normal(0.0, 1.0, img.shape).astype(np.float32) * np.sqrt(var), 0, 1)


def add_jpeg(img, quality):
    import io
    from PIL import Image
    u8 = (np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, format="JPEG", quality=int(quality), subsampling=2)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0


def residual_std(noisy, clean) -> float:
    d = noisy - clean
    y = 0.299 * d[..., 0] + 0.587 * d[..., 1] + 0.114 * d[..., 2]
    return float(np.sqrt(np.mean(y ** 2)))
