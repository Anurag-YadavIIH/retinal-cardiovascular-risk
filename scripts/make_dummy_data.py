"""Generate a tiny synthetic ODIR-style dataset so you can test the whole pipeline
before downloading real data. Images are fake "fundus-like" circles with random
vessel-like lines. "Hypertensive" (H=1) patients get thinner vessels, so the
biomarker baseline should pick up the signal: a quick sanity check that code works.

Usage:  python scripts/make_dummy_data.py --n-patients 40
Then point configs/dummy.yaml at it (already set up).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def fake_fundus(rng: np.random.Generator, size: int = 512, thin: bool = False) -> np.ndarray:
    img = np.zeros((size, size, 3), np.uint8)
    c = size // 2
    cv2.circle(img, (c, c), int(size * 0.45), (40, 80, 190), -1)  # BGR orange-red retina
    disc = (int(c + rng.integers(-60, 60)), int(c + rng.integers(-30, 30)))
    cv2.circle(img, disc, 30, (150, 200, 240), -1)  # optic disc
    for _ in range(10):
        pts = [disc]
        angle = rng.uniform(0, 2 * np.pi)
        for _ in range(8):
            angle += rng.normal(0, 0.3)
            last = pts[-1]
            pts.append((int(last[0] + 25 * np.cos(angle)), int(last[1] + 25 * np.sin(angle))))
        width = int(rng.integers(2, 4) if thin else rng.integers(3, 6))
        cv2.polylines(img, [np.array(pts)], False, (20, 30, 110), width)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    mask = np.zeros((size, size), np.uint8)
    cv2.circle(mask, (c, c), int(size * 0.45), 1, -1)
    return img * mask[..., None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-patients", type=int, default=40)
    ap.add_argument("--out", default=str(ROOT / "data/raw/dummy"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    (out / "preprocessed_images").mkdir(parents=True, exist_ok=True)
    rows = []
    for pid in range(args.n_patients):
        h = int(rng.random() < 0.3)
        labels = dict(N=int(not h), D=0, G=0, C=0, A=0, H=h, M=0, O=0)
        for eye in ("left", "right"):
            fname = f"{pid}_{eye}.jpg"
            cv2.imwrite(str(out / "preprocessed_images" / fname), fake_fundus(rng, thin=bool(h)))
            rows.append({"ID": pid, "Patient Age": int(rng.integers(30, 80)),
                         "Patient Sex": rng.choice(["Male", "Female"]), "filename": fname, **labels})
    pd.DataFrame(rows).to_csv(out / "full_df.csv", index=False)
    print(f"Wrote {len(rows)} images to {out}")


if __name__ == "__main__":
    main()
