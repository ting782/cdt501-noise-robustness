"""Both experiments of the noise report, run on the group's own module.

Blocks
  grid       sigma sweep x severity x condition (none / full / nodiv)
  presmooth  3x3 pre-filter in front of the pipeline
  presmooth0 the same at zero added noise (so the filter's cost is comparable)
  transfer   response decomposition: pixels whose mask decision changed or not
  type       matched-error comparison of Gaussian / shot / JPEG degradation
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import realbench as R  # noqa: E402

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent if (_HERE.parent / "data").is_dir() else _HERE
OUT = _ROOT / "results"
OUT.mkdir(exist_ok=True)

SIGMAS = (0.0, 0.02, 0.05, 0.10, 0.15, 0.22)
SEVS = R.SEVERITIES
N_IMG = 15


def save(name, rows):
    (OUT / name).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"wrote {OUT / name}  ({len(rows)} rows)", flush=True)


def block_grid():
    rows = []
    t0 = time.time()
    for i in range(N_IMG):
        clean = R.clean_image(i, 600)
        for sev in SEVS:
            deg, alpha, _ = R.degrade(clean, sev, seed=0)
            for sigma in SIGMAS:
                noisy = R.add_gaussian(deg, sigma, seed=i * 97 + int(sigma * 1000))
                std = R.residual_std(noisy, deg)
                for cond in ("none", "full", "nodiv"):
                    out, m = R.run(noisy, cond)
                    rec = {"exp": "grid", "img": i, "severity": sev, "sigma": sigma,
                           "obs_sigma": std, "condition": cond}
                    rec.update(R.measure(clean, out, alpha, m if cond != "none" else None))
                    rows.append(rec)
        print(f"  grid img {i:2d}  {len(rows):4d} rows  {time.time()-t0:6.1f}s", flush=True)
    save("grid.json", rows)


def block_presmooth():
    rows = []
    for i in range(N_IMG):
        clean = R.clean_image(i, 600)
        for sev in SEVS:
            deg, alpha, _ = R.degrade(clean, sev, seed=0)
            for sigma in (0.0, 0.05, 0.15):
                noisy = R.add_gaussian(deg, sigma, seed=i * 97 + int(sigma * 1000))
                out, m = R.run(noisy, "presmooth")
                rec = {"exp": "presmooth", "img": i, "severity": sev, "sigma": sigma,
                       "condition": "presmooth", "obs_sigma": R.residual_std(noisy, deg)}
                rec.update(R.measure(clean, out, alpha, m))
                rows.append(rec)
        print(f"  presmooth img {i:2d}", flush=True)
    save("presmooth.json", rows)


def block_transfer():
    rows = []
    for i in range(N_IMG):
        clean = R.clean_image(i, 600)
        for sev in SEVS:
            deg, alpha, _ = R.degrade(clean, sev, seed=0)
            out_c, m_c = R.run(deg, "full")
            for sigma in (0.02, 0.05, 0.15):
                noisy = R.add_gaussian(deg, sigma, seed=i * 131 + int(sigma * 1000))
                std = R.residual_std(noisy, deg)
                out_n, m_n = R.run(noisy, "full")
                d = (out_n - out_c).mean(axis=2)
                inside = m_n > 0.5
                flip = (m_n > 0.5) != (m_c > 0.5)
                stable = inside & ~flip
                e_all = float(np.sum(d[inside] ** 2)) if inside.any() else float("nan")
                rows.append({
                    "exp": "transfer", "img": i, "severity": sev, "sigma": sigma,
                    "obs_sigma": std,
                    "transfer_all": float(np.sqrt(np.mean(d[inside] ** 2)) / std),
                    "transfer_stable": float(np.sqrt(np.mean(d[stable] ** 2)) / std) if stable.any() else float("nan"),
                    "flip_frac_mask": float((flip & m_n.astype(bool)).sum() / max(m_n.sum(), 1)),
                    "energy_share_flip": float(np.sum(d[inside & flip] ** 2)) / max(e_all, 1e-12),
                    "area_clean": float(m_c.mean()), "area_noisy": float(m_n.mean()),
                })
        print(f"  transfer img {i:2d}", flush=True)
    save("transfer.json", rows)


def block_type():
    rows = []
    for i in range(N_IMG):
        clean = R.clean_image(i, 600)
        deg, alpha, _ = R.degrade(clean, "medium", seed=0)
        variants = {
            "clean": deg,
            "gauss0.03": R.add_gaussian(deg, 0.03, seed=i),
            "shot0.03": R.add_shot(deg, 0.03, seed=i),
            "jpeg85": R.add_jpeg(deg, 85),
            "jpeg60": R.add_jpeg(deg, 60),
        }
        for name, noisy in variants.items():
            std = R.residual_std(noisy, deg)
            for cond in ("none", "full"):
                out, m = R.run(noisy, cond)
                rec = {"exp": "type", "img": i, "severity": "medium", "variant": name,
                       "obs_sigma": std, "condition": cond}
                rec.update(R.measure(clean, out, alpha, m if cond != "none" else None))
                rows.append(rec)
        print(f"  type img {i:2d}", flush=True)
    save("type.json", rows)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    if which in ("all", "grid"):
        block_grid()
    if which in ("all", "presmooth"):
        block_presmooth()
    if which in ("all", "transfer"):
        block_transfer()
    if which in ("all", "type"):
        block_type()
    print(f"done in {time.time()-t0:.0f}s")
