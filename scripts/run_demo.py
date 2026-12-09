"""Step 8: launch the Gradio demo locally (http://127.0.0.1:7860)."""
import argparse

from retinavasc.app.demo import build_demo
from retinavasc.config import load_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoint", default=None, help="e.g. outputs/efficientnet_b0_image_H/best.pt")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    build_demo(load_config(args.config), args.checkpoint).launch(share=args.share)
