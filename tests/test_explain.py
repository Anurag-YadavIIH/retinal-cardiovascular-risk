import numpy as np
import torch

from retinavasc.explain.analysis import (BatchGradCAM, attention_shares, occlude, randomized_copy,
                                         to_model_frame)


def fake_fundus(size=400):
    import cv2
    img = np.zeros((size, size, 3), np.uint8)
    cv2.circle(img, (size // 2, size // 2), int(size * 0.45), (190, 80, 40), -1)
    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        end = (int(size / 2 + 150 * np.cos(a)), int(size / 2 + 150 * np.sin(a)))
        cv2.line(img, (size // 2, size // 2), end, (110, 30, 20), 4)
    return img


def test_model_frame_matches_eval_geometry():
    m = np.zeros((300, 400), bool)
    m[:, 200:] = True  # right half
    out = to_model_frame(m, 224)
    assert out.shape == (224, 224)
    # 400 -> 299 wide, centre crop 224 keeps cols 37..261 of the resized; right half starts at ~149.5
    assert out[:, :100].sum() == 0 and out[:, 120:].all()


def test_attention_enrichment():
    fov = np.ones((10, 10), bool)
    ves = np.zeros((10, 10), bool)
    ves[:, :2] = True  # 20% of area
    cam = np.zeros((10, 10))
    cam[:, :2] = 1.0  # all attention on vessels
    s = attention_shares(cam, {"fov": fov, "vessels": ves, "disc": np.zeros((10, 10), bool)})
    assert abs(s["vessels_share"] - 1) < 1e-6 and abs(s["vessels_enrichment"] - 5) < 1e-4
    assert s["outside_fov_share"] == 0


def test_occlusion_variants_keep_shape():
    img = fake_fundus()
    for v in ("vessels", "vessels_control", "disc", "disc_control"):
        out = occlude(img, v, seed=1)
        assert out.shape == img.shape and out.dtype == np.uint8
    assert np.abs(occlude(img, "vessels").astype(int) - img).sum() > 0
    half = np.abs(occlude(img, "vessels_fade_0.5").astype(int) - img).sum()
    full = np.abs(occlude(img, "vessels").astype(int) - img).sum()
    assert 0.3 * full < half < 0.7 * full


def test_batch_gradcam_and_randomized_copy():
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.ReLU(),
                              torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 1))
    model = torch.nn.Sequential(net, torch.nn.Flatten(0))
    cam, prob = BatchGradCAM(model)(torch.randn(2, 3, 16, 16))
    assert cam.shape == (2, 16, 16) and prob.shape == (2,)
    r = randomized_copy(model, frac=1.0)
    assert not torch.equal(r[0][0].weight, model[0][0].weight)
