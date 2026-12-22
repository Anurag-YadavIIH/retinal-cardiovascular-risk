from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")
web = pytest.importorskip("retinavasc.app.web")

EXAMPLES = Path(__file__).resolve().parents[1] / "app" / "examples"


def test_every_example_image_exists():
    for name in web.EXAMPLE_LABELS:
        assert (EXAMPLES / f"{name}.jpg").exists(), name


@pytest.mark.parametrize("hosted", [False, True])
def test_build_app_without_a_model(hosted):
    # build_app only needs something callable that returns the scorer's dict
    def fake_scorer(img):
        return {"p_raw": 0.5, "p_cal": 0.05, "overlay": img, "seconds": 0.0}

    demo = web.build_app(fake_scorer, EXAMPLES, hosted=hosted)
    assert isinstance(demo, gr.Blocks)


def test_privacy_note_matches_where_it_runs():
    assert "only on this computer" in web.PRIVACY_LOCAL
    assert "only on this computer" not in web.PRIVACY_HOSTED
    assert "Hugging Face" in web.PRIVACY_HOSTED
