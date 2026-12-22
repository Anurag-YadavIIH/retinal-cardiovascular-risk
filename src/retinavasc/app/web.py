"""RetinaVasc demo UI, shared by the local app (app/app.py) and the Hugging Face Space.

Upload a fundus photo, get a calibrated score, how it compares with the training data,
and a Grad-CAM map. Research demo only: the wording rules and band cut-offs live in risk.py.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F

from retinavasc.app.risk import (BASE_RATE, DISCLAIMER, HIGHER_FROM, LOWER_BELOW, SENTENCES,
                                 describe_relative_risk, relative_risk, risk_band)
from retinavasc.calibration import from_dict
from retinavasc.data.dataset import build_transforms
from retinavasc.explain.analysis import BatchGradCAM, to_model_frame
from retinavasc.models.classifier import ImageClassifier
from retinavasc.preprocessing.fundus import crop_to_fundus

EXAMPLE_LABELS = {  # open JSIEC images (not ODIR), class as labelled by JSIEC
    "jsiec_normal": "JSIEC: normal",
    "jsiec_severe_hypertensive_retinopathy": "JSIEC: severe hypertensive retinopathy",
    "jsiec_crvo": "JSIEC: central retinal vein occlusion",
}
DISPLAY = 448  # size of the Grad-CAM picture shown
PRIVACY_LOCAL = ("The demo runs only on this computer; Gradio's temporary copies of uploaded photos are "
                 "deleted after an hour.")
PRIVACY_HOSTED = ("Uploaded photos are processed on this Hugging Face Space and not kept by the app; Gradio's "
                  "temporary copies are deleted after an hour. Do not upload photos that identify a person.")


class Scorer:
    """Same steps as training and evaluation: crop to the fundus, resize the shorter side
    to 224 and centre-crop, ImageNet normalisation; then the model, then Platt calibration."""

    def __init__(self, checkpoint: Path, calibrator: Path, backbone: str = "efficientnet_b0",
                 dropout: float = 0.2, image_size: int = 224):
        torch.set_grad_enabled(True)  # Grad-CAM needs gradients; nothing is trained
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model = ImageClassifier(backbone, False, dropout)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.cam = BatchGradCAM(self.model)
        self.tf = build_transforms(image_size, train=False)
        self.calibrator = from_dict(json.loads(Path(calibrator).read_text()))

    def __call__(self, rgb: np.ndarray) -> dict:
        t0 = time.perf_counter()
        crop = crop_to_fundus(rgb)
        cam, prob = self.cam(self.tf(crop).unsqueeze(0))
        p_raw = float(prob[0])
        p_cal = float(self.calibrator.predict(np.array([p_raw]))[0])
        seconds = time.perf_counter() - t0
        # Same geometry as the model input (shorter side resized, centre crop), shown larger.
        frame = to_model_frame(crop, DISPLAY, cv2.INTER_AREA)
        cam_big = F.interpolate(torch.from_numpy(cam)[:, None], size=(DISPLAY, DISPLAY), mode="bilinear",
                                align_corners=False)[0, 0].numpy()
        heat = cv2.applyColorMap((np.clip(cam_big, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
        overlay = (0.55 * frame + 0.45 * heat).astype(np.uint8)
        return {"p_raw": p_raw, "p_cal": p_cal, "overlay": overlay, "seconds": seconds}


def result_markdown(r: dict) -> str:
    rr = relative_risk(r["p_cal"])
    band = risk_band(r["p_cal"])
    return (
        f"### Calibrated probability: {100 * r['p_cal']:.1f}%\n"
        f"That is **{describe_relative_risk(rr)}** (in the training data, {100 * BASE_RATE:.1f}% of images "
        f"were labelled hypertensive retinopathy).\n\n"
        f"**Compared with other photos: {band}.** Bands from the validation split: lower below "
        f"{100 * LOWER_BELOW:.1f}%, higher from {100 * HIGHER_FROM:.1f}%.\n\n"
        f"{SENTENCES[band]}\n\n"
        f"<sub>Raw model score {r['p_raw']:.2f} (not a probability). CPU time {r['seconds']:.2f} s.</sub>"
    )


def build_app(scorer: Scorer, examples_dir: Path, preload: Path | None = None, hosted: bool = False) -> gr.Blocks:
    def analyse(img):
        if img is None:
            return "Upload a colour fundus photograph, or pick an example below.", None
        r = scorer(img)
        return result_markdown(r), r["overlay"]

    # delete_cache: Gradio keeps temporary copies of uploads and outputs; check hourly, delete after an hour.
    with gr.Blocks(title="RetinaVasc demo", analytics_enabled=False, delete_cache=(3600, 3600)) as demo:
        gr.Markdown("## RetinaVasc: retinal signs linked to hypertension\n" f"**{DISCLAIMER}**")
        with gr.Row():
            with gr.Column():
                img = gr.Image(type="numpy", image_mode="RGB", label="Fundus photograph", height=360)
                btn = gr.Button("Analyse", variant="primary")
            with gr.Column():
                out_text = gr.Markdown()
                out_cam = gr.Image(label="Where the model looked (Grad-CAM; red = more influence on the score)",
                                   height=360, interactive=False)
        gr.Examples(examples=[[str(Path(examples_dir) / f"{k}.jpg")] for k in EXAMPLE_LABELS], inputs=img,
                    example_labels=list(EXAMPLE_LABELS.values()), outputs=[out_text, out_cam], fn=analyse,
                    cache_examples=False, run_on_click=True)
        gr.Markdown("Grad-CAM is coarse (a 7 x 7 grid, smoothed) and shows where the score came from, not what "
                    "the model saw. Example photos: JSIEC 1000 fundus images (Zenodo 3477553), not used for "
                    "training. " + (PRIVACY_HOSTED if hosted else PRIVACY_LOCAL))
        btn.click(analyse, inputs=img, outputs=[out_text, out_cam])
        if preload is not None:
            demo.load(lambda: (str(preload), *analyse(cv2.cvtColor(cv2.imread(str(preload)), cv2.COLOR_BGR2RGB))),
                      outputs=[img, out_text, out_cam])
    return demo
