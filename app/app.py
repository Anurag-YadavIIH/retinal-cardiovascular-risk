"""RetinaVasc demo (local, CPU only): upload a fundus photo, get a calibrated score,
how it compares with the training data, and a Grad-CAM map. The UI is in
src/retinavasc/app/web.py, shared with the hosted Hugging Face Space.

Run from the repository root:
    python app/app.py                      # then open http://127.0.0.1:7860
    python app/app.py --example jsiec_crvo # open with an example already analysed

Needs two local files that are not in the repository (see the README's Quick start):
    outputs/efficientnet_b0_image_H/best.pt          from scripts/train.py
    outputs/efficientnet_b0_image_H/calibrator.json  from scripts/calibrate.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

from retinavasc.app.web import EXAMPLE_LABELS, Scorer, build_app
from retinavasc.config import load_config

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "outputs" / "efficientnet_b0_image_H"
EXAMPLES = ROOT / "app" / "examples"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--example", choices=list(EXAMPLE_LABELS), help="open with this example already analysed")
    args = ap.parse_args()
    for f in ["best.pt", "calibrator.json"]:
        if not (RUN_DIR / f).exists():
            raise SystemExit(f"Missing {RUN_DIR / f}. Train the image model and run scripts/calibrate.py first.")
    cfg = load_config(args.config)
    scorer = Scorer(RUN_DIR / "best.pt", RUN_DIR / "calibrator.json", cfg.model.backbone, cfg.model.dropout,
                    cfg.data.image_size)
    preload = EXAMPLES / f"{args.example}.jpg" if args.example else None
    build_app(scorer, EXAMPLES, preload).launch(server_name="127.0.0.1", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
