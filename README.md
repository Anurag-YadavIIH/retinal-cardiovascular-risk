# RetinaVasc

Estimating cardiovascular risk factors (starting with **hypertension**) from retinal fundus photographs, by combining interpretable **vessel biomarkers** with a fine-tuned **image model**.

> Research and learning project. It estimates a risk-factor pattern; it is **not** a diagnostic tool.

Builds on Prasad et al., 2024, *Diagnostics* 14(9):928 (vessel biomarkers + EfficientNet-B0 on private data). This project uses public data, adds a quality gate, a biomarker baseline, foundation-model backbones (DINOv2 / RETFound), fusion, explainability and a demo.

```
fundus image ─► quality gate ─┬─► vessel biomarkers (density, fractal dim, tortuosity, width; CRAE/CRVE/AVR via AutoMorph) ─┐
                              └─► CNN / ViT backbone (EfficientNet-B0, DINOv2, RETFound) ────────────────────────────────┴─► fusion head ─► risk score
                                                                                                    Grad-CAM + SHAP ◄──┘          └─► Gradio demo
```

## Quick start (5 minutes, no download)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
# Install PyTorch for your machine first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
pip install -e .                     # makes `import retinavasc` work everywhere

python scripts/make_dummy_data.py                         # 80 synthetic images
python scripts/prepare_odir.py      --config configs/dummy.yaml
python scripts/extract_biomarkers.py --config configs/dummy.yaml
python scripts/train_tabular.py     --config configs/dummy.yaml
python scripts/train.py             --config configs/dummy.yaml
pytest
```

If all of that runs, your environment is good. Then follow **[BUILD_GUIDE.md](BUILD_GUIDE.md)** for the real data and the full build, step by step.

## Get the real data (ODIR-5K)

1. Create a Kaggle account, then *Settings → API → Create New Token*. Put `kaggle.json` in `~/.kaggle/` (Windows: `C:\Users\<you>\.kaggle\`).
2. Download and unzip:
   ```bash
   kaggle datasets download -d andrewmvd/ocular-disease-recognition-odir5k -p data/raw/odir5k --unzip
   ```
3. Check that `data/raw/odir5k/full_df.csv` and `data/raw/odir5k/preprocessed_images/` exist. If the folder layout differs, edit `paths:` in `configs/default.yaml`.

Later datasets: **BRSET** (PhysioNet, needs credentialing + a short course), **UK Biobank** (true CVD outcomes, paid access). See BUILD_GUIDE phase 9.

## Project layout

```
configs/            default.yaml (real data), dummy.yaml (smoke test)
data/raw/           downloaded datasets (git-ignored)
data/processed/     metadata.csv, metadata_biomarkers.csv
notebooks/          01_explore_odir.ipynb
outputs/            checkpoints, metrics, plots (git-ignored)
scripts/            one script per pipeline step (see below)
src/retinavasc/
  data/             ODIR loading, patient-grouped splits, PyTorch Dataset
  preprocessing/    fundus crop/CLAHE, quality gate
  biomarkers/       classical vessel segmentation + biomarkers, Knudtson CRAE/CRVE/AVR, AutoMorph loader
  models/           timm backbones (+ RETFound loader), image and fusion classifiers
  explain/          Grad-CAM, SHAP
  app/              Gradio demo
tests/              pytest unit tests
```

| Step | Script | Output |
|---|---|---|
| 1 | `scripts/prepare_odir.py` | `data/processed/metadata.csv` |
| 2 | `scripts/extract_biomarkers.py [--automorph CSV]` | `data/processed/metadata_biomarkers.csv` |
| 3 | `scripts/train_tabular.py [--shap]` | `outputs/tabular/results.json` |
| 4 | `scripts/train.py` | `outputs/<run>/best.pt` |
| 5 | `scripts/train.py --fusion` | `outputs/<run>/best.pt` |
| 6 | `scripts/evaluate.py --checkpoint ...` | `test_metrics.json`, `test_predictions.csv` |
| 7 | `scripts/run_demo.py --checkpoint ...` | local web app |

## VS Code

Open the folder (`File → Open Folder`), install the recommended extensions when prompted, and select the `.venv` interpreter (`Ctrl+Shift+P → Python: Select Interpreter`). The *Run and Debug* panel has a launch config for every step; the *Testing* panel runs pytest.

## Honest limitations

- ODIR's hypertension label is patient-level and rare (a few percent), so expect modest AUROC. Report AUPRC and confidence intervals, not just accuracy.
- Age is a strong confounder. Compare against an age+sex-only baseline before claiming the retina adds signal.
- The built-in vessel segmentation is a classical Frangi baseline. Swap in AutoMorph for real biomarkers (BUILD_GUIDE phase 3).
