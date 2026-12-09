"""Gradio demo: upload a fundus photo -> quality check, biomarkers, risk score, Grad-CAM."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from retinavasc.biomarkers.vessels import segment_vessels, vessel_biomarkers
from retinavasc.data.dataset import build_transforms
from retinavasc.explain.gradcam import GradCAM, last_conv_layer, overlay
from retinavasc.models.classifier import ImageClassifier
from retinavasc.preprocessing.fundus import crop_to_fundus
from retinavasc.preprocessing.quality import assess_quality

DISCLAIMER = (
    "Research prototype for learning purposes. Estimates a hypertension-associated "
    "retinal pattern; it is not a medical diagnosis. Consult a clinician."
)


def build_demo(cfg, checkpoint: str | None = None):
    import gradio as gr

    model = ImageClassifier(cfg.model.backbone, pretrained=checkpoint is None, dropout=cfg.model.dropout,
                            retfound_weights=cfg.model.retfound_weights)
    if checkpoint and Path(checkpoint).exists():
        model.load_state_dict(torch.load(checkpoint, map_location="cpu")["model"])
        status = f"Loaded checkpoint {checkpoint}"
    else:
        status = "No trained checkpoint found: scores are from an UNTRAINED model."
    model.eval()
    tf = build_transforms(cfg.data.image_size, train=False)
    try:
        cam = GradCAM(model, last_conv_layer(model.backbone))
    except ValueError:
        cam = None

    def analyse(img: np.ndarray):
        if img is None:
            return None, None, {}, "Upload an image."
        q = assess_quality(img, **{k: v for k, v in cfg.quality.items() if k != "enabled"})
        rgb = crop_to_fundus(img)
        x = tf(rgb).unsqueeze(0)
        with torch.no_grad():
            prob = float(torch.sigmoid(model(x)))
        heat = overlay(rgb, cam(x.clone().requires_grad_(True))) if cam else rgb
        mask, _ = segment_vessels(rgb)
        bio = {k: round(v, 4) for k, v in vessel_biomarkers(rgb).items()}
        info = f"Quality: {'PASS' if q.passed else 'FAIL'} ({q.reason})\nRisk score: {prob:.2f}\n{status}"
        return heat, (mask * 255).astype(np.uint8), bio, info

    return gr.Interface(
        fn=analyse,
        inputs=gr.Image(type="numpy", label="Fundus photograph"),
        outputs=[gr.Image(label="Grad-CAM"), gr.Image(label="Vessel map (baseline)"),
                 gr.JSON(label="Vessel biomarkers"), gr.Textbox(label="Result")],
        title="RetinaVasc: retinal vascular risk-factor estimation",
        description=DISCLAIMER,
    )
