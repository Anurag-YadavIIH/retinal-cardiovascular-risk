"""Export the image model to ONNX for the in-browser demo (docs/web, Hugging Face static Space).

The exported graph returns the probability and the Grad-CAM map in one forward pass, so
the browser needs no gradients. This works because, for EfficientNet-B0 with a linear head
on average-pooled features, the gradient of the logit with respect to the last conv layer
has a closed form:

    A      = conv_head(...)                     last conv layer (what BatchGradCAM hooks)
    u      = BN(A) = (A - mean) * g / sqrt(var + eps) + b
    logit  = w . mean_hw(SiLU(u)) + bias
    dlogit/dA = w / (H W) * SiLU'(u) * g / sqrt(var + eps)

Grad-CAM then follows BatchGradCAM exactly: channel weights = mean over H, W of the
gradient, cam = ReLU(sum_c weight_c A_c), bilinear upsampling to 224, min-max to [0, 1].
The script checks the ONNX outputs against the PyTorch model and BatchGradCAM.

    python scripts/export_onnx.py --checkpoint outputs/efficientnet_b0_image_H/best.pt \
        --out docs/web/retinavasc_b0.onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from retinavasc.data.dataset import build_transforms
from retinavasc.explain.analysis import BatchGradCAM
from retinavasc.models.classifier import ImageClassifier
from retinavasc.preprocessing.fundus import crop_to_fundus


class WebModel(nn.Module):
    """ImageClassifier forward plus closed-form Grad-CAM on the last conv layer."""

    def __init__(self, clf: ImageClassifier, size: int = 224):
        super().__init__()
        b = clf.backbone
        self.stem = nn.Sequential(b.conv_stem, b.bn1, b.blocks)
        self.conv_head = b.conv_head
        bn = b.bn2
        if not isinstance(bn.act, nn.SiLU):
            raise ValueError(f"expected SiLU after the last BatchNorm, found {type(bn.act).__name__}")
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        self.register_buffer("scale", scale.detach()[None, :, None, None])
        self.register_buffer("shift", (bn.bias - bn.running_mean * scale).detach()[None, :, None, None])
        lin = clf.head[-1]
        self.register_buffer("w", lin.weight.detach()[0][None, :, None, None])
        self.register_buffer("bias", lin.bias.detach())
        self.size = size

    def forward(self, x: torch.Tensor):
        a = self.conv_head(self.stem(x))                      # (N, C, H, W)
        u = a * self.scale + self.shift                        # BatchNorm in eval mode
        s = torch.sigmoid(u)
        hw = a.shape[2] * a.shape[3]
        logit = (self.w * u * s).sum(1).mean((1, 2)) + self.bias   # w . mean_hw(SiLU(u)) + bias
        grad = self.w / hw * s * (1 + u * (1 - s)) * self.scale    # dlogit / dA
        cam = torch.relu((grad.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(self.size, self.size), mode="bilinear", align_corners=False)[:, 0]
        flat = cam.flatten(1)
        lo, hi = flat.min(1).values[:, None, None], flat.max(1).values[:, None, None]
        cam = (cam - lo) / (hi - lo + 1e-8)
        return torch.sigmoid(logit), cam


def load_classifier(checkpoint: Path, backbone: str = "efficientnet_b0", dropout: float = 0.2) -> ImageClassifier:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    clf = ImageClassifier(backbone, False, dropout)
    clf.load_state_dict(ckpt["model"])
    return clf.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="outputs/efficientnet_b0_image_H/best.pt")
    ap.add_argument("--out", default="docs/web/retinavasc_b0.onnx")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--examples", default="app/examples", help="real photos used in the checks")
    args = ap.parse_args()
    try:  # before any work: torch.onnx.export needs onnx, the final check needs onnxruntime
        import onnx  # noqa: F401
        import onnxruntime as ort
    except ImportError as e:
        raise SystemExit(f"Missing package: {e.name}. Run: pip install onnx onnxruntime \"ml_dtypes<0.6\"")

    clf = load_classifier(Path(args.checkpoint))
    web = WebModel(clf, args.size).eval()
    # Check on noise and on the real example photos, preprocessed as in evaluation.
    tf = build_transforms(args.size, train=False)
    photos = sorted(Path(args.examples).glob("*.jpg"))
    if not photos:
        raise SystemExit(f"No example photos in {args.examples}")
    real = [tf(crop_to_fundus(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))) for p in photos]
    x = torch.cat([torch.randn(3, 3, args.size, args.size), torch.stack(real)])

    # 1. The closed form matches the PyTorch model and BatchGradCAM.
    with torch.no_grad():
        p_ref = torch.sigmoid(clf(x)).numpy()
        p_web, cam_web = (t.numpy() for t in web(x))
    cam_ref, _ = BatchGradCAM(clf)(x)
    print(f"prob max abs diff vs PyTorch: {np.abs(p_web - p_ref).max():.2e}")
    print(f"cam  max abs diff vs BatchGradCAM: {np.abs(cam_web - cam_ref).max():.2e}")
    assert np.abs(p_web - p_ref).max() < 1e-5 and np.abs(cam_web - cam_ref).max() < 1e-3

    # 2. Export and check ONNX Runtime against PyTorch.
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(web, x[:1], out, input_names=["image"], output_names=["prob", "cam"],
                      dynamic_axes={"image": {0: "n"}, "prob": {0: "n"}, "cam": {0: "n"}},
                      opset_version=17, dynamo=False)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    p_ort, cam_ort = sess.run(None, {"image": x.numpy()})
    print(f"ONNX Runtime vs PyTorch: prob {np.abs(p_ort - p_web).max():.2e}, cam {np.abs(cam_ort - cam_web).max():.2e}")
    assert np.abs(p_ort - p_web).max() < 1e-4 and np.abs(cam_ort - cam_web).max() < 1e-3
    for p, v in zip(photos, p_ort[3:]):
        print(f"  {p.stem}: {v:.3f}")
    print(f"Saved {out} ({out.stat().st_size / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
