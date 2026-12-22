from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")
web = pytest.importorskip("retinavasc.app.web")

EXAMPLES = Path(__file__).resolve().parents[1] / "app" / "examples"


def test_every_example_image_exists():
    for name in web.EXAMPLE_LABELS:
        assert (EXAMPLES / f"{name}.jpg").exists(), name


def test_build_app_without_a_model():
    # build_app only needs something callable that returns the scorer's dict
    def fake_scorer(img):
        return {"p_raw": 0.5, "p_cal": 0.05, "overlay": img, "seconds": 0.0}

    demo = web.build_app(fake_scorer, EXAMPLES)
    assert isinstance(demo, gr.Blocks)


def test_scorer_runs_grad_cam_one_at_a_time():
    # Grad-CAM keeps activations on a shared object, so overlapping requests must not interleave
    import threading
    import time

    import numpy as np
    import torch

    busy, overlaps = [], []

    def fake_cam(x):
        overlaps.append(bool(busy))
        busy.append(1)
        time.sleep(0.05)
        busy.pop()
        return np.zeros((1, 224, 224), np.float32), np.array([0.5])

    class Identity:
        def predict(self, p):
            return p

    scorer = web.Scorer.__new__(web.Scorer)
    scorer.cam, scorer._lock, scorer.calibrator = fake_cam, threading.Lock(), Identity()
    scorer.tf = lambda img: torch.zeros(3, 224, 224)
    img = np.full((300, 300, 3), 120, np.uint8)
    threads = [threading.Thread(target=scorer, args=(img,)) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(overlaps) == 4 and not any(overlaps)
