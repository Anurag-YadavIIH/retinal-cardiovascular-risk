# RetinaVasc build guide: step by step

Ten phases, roughly 10 weeks part-time. Each phase ends with a **checkpoint**: something you can see or measure. Don't move on until it's ticked. Commit to git at the end of every phase.

---

## Phase 0 · Setup (day 1)

1. Install **Python 3.10–3.12**, **Git** and **VS Code**.
2. Unzip this project, then in VS Code: `File → Open Folder → retinavasc`. Accept the recommended extensions.
3. Open a terminal in VS Code (`` Ctrl+` ``) and run:
   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
   ```
4. Install PyTorch from https://pytorch.org/get-started/locally/ (choose CUDA if you have an NVIDIA GPU, otherwise CPU).
5. `pip install -r requirements.txt` then `pip install -e .`
6. `Ctrl+Shift+P → Python: Select Interpreter → .venv`.
7. `git init && git add . && git commit -m "Initial scaffold"` and push to a new GitHub repo.

**No GPU?** Phases 1–4 run fine on a laptop CPU. For phases 5–6 use Google Colab or Kaggle Notebooks (free GPU): push your repo to GitHub, `git clone` it in the notebook, `pip install -e .`, and run the same scripts.

✅ **Checkpoint:** `pytest` shows all tests passing.

---

## Phase 1 · Smoke test on synthetic data (day 1)

Run the whole pipeline on fake images so you know the code works before real data adds problems:

```bash
python scripts/make_dummy_data.py
python scripts/prepare_odir.py       --config configs/dummy.yaml
python scripts/extract_biomarkers.py --config configs/dummy.yaml
python scripts/train_tabular.py      --config configs/dummy.yaml
python scripts/train.py              --config configs/dummy.yaml
python scripts/evaluate.py           --config configs/dummy.yaml --checkpoint outputs/dummy/efficientnet_b0_image_H/best.pt
```

Read each script top to bottom while it runs. Use the VS Code debugger (Run and Debug panel) to step through `prepare_odir.py` once.

✅ **Checkpoint:** every command finishes and `outputs/dummy/` contains `tabular/results.json` and a `best.pt`. (The dummy config writes to `data/processed_dummy/` and `outputs/dummy/`, so real results are never overwritten.)

---

## Phase 2 · Real data + exploration (week 1)

1. Download ODIR-5K (README → *Get the real data*).
2. `python scripts/prepare_odir.py` (uses `configs/default.yaml`).
   - Look at how many images the **quality gate** rejects and why. Open some rejected ones. If it rejects good images, lower `quality.min_sharpness`; if blurry ones pass, raise it.
3. Open `notebooks/01_explore_odir.ipynb` and run all cells. Write down:
   - How many patients and images? What % are `H=1`?
   - Do `H=1` patients differ in age/sex? (They will. This matters later.)
4. Understand **patient-grouped splitting** (`data/odir.py`): both eyes of a patient share a label, so if the left eye is in train and the right eye in test, the model "cheats". Run `pytest tests/test_data.py`.

✅ **Checkpoint:** `data/processed/metadata.csv` exists, and you can explain the class imbalance and the age confound in two sentences.

---

## Phase 3 · Vessel biomarkers (weeks 2–3)

**3a. Baseline (built in).** `python scripts/extract_biomarkers.py`. This uses a classical Frangi filter and takes about 1 s per image (around 2 hours for ODIR on CPU; leave it running). In the notebook's last cell, look at vessel maps for a few images and check they look like vessels.

**3b. AutoMorph (the real thing).** AutoMorph is a deep-learning pipeline that gives proper vessel segmentation, **artery/vein separation**, optic-disc detection and the clinical calibre measures **CRAE, CRVE, AVR**.
1. Clone it next to this project (not inside): `git clone https://github.com/rmaphoh/AutoMorph`
2. Follow its README to install (it has its own environment; use a separate venv or conda env) and run it on `data/raw/odir5k/preprocessed_images/`. A GPU helps a lot here; Colab works.
3. Find the feature CSV it writes. Check its column names:
   ```python
   from retinavasc.biomarkers.automorph import list_columns
   list_columns("path/to/features.csv")
   ```
   Adjust `KEYWORDS` in `biomarkers/automorph.py` if needed.
4. Merge: `python scripts/extract_biomarkers.py --automorph path/to/features.csv`

Learn what each biomarker means: **AVR** falls with arteriolar narrowing (classic hypertension sign); **fractal dimension** measures branching complexity; **tortuosity** is vessel twistiness. `biomarkers/caliber.py` implements the Knudtson formulas so you can explain exactly how CRAE/CRVE are computed.

✅ **Checkpoint:** `metadata_biomarkers.csv` has biomarker columns, and the printed group means show at least one biomarker differing between `H=0` and `H=1`.

---

## Phase 4 · Biomarker-only model (week 3)

```bash
python scripts/train_tabular.py --shap
```

This trains three models and reports test AUROC with a 95% CI:
- `age_sex_only`: the **confounder baseline**. Anything you build must beat this to claim the retina adds information.
- `logreg` and `gboost` on biomarkers (+ age, sex).

Open `outputs/tabular/shap.png`: which biomarkers push risk up?

✅ **Checkpoint:** a small results table (model, AUROC, 95% CI, AUPRC) in your notes.

---

## Phase 5 · Image model (weeks 4–5)

1. **Baseline, same family as the paper:** `python scripts/train.py` (EfficientNet-B0, ImageNet weights).
2. **Foundation model:** in `configs/default.yaml` set `model.backbone: vit_base_patch14_dinov2.lvd142m`, `train.batch_size: 16`, `train.lr: 1.0e-4`, then rerun. Try `freeze_backbone: true` first (fast "linear probe"), then full fine-tuning.
3. **RETFound (optional, retina-specific):** request access to the weights (gated on Hugging Face; links in https://github.com/rmaphoh/RETFound), download the MAE checkpoint, set `model.backbone: retfound` and `model.retfound_weights: path/to/file.pth`. The built-in loader expects the original RETFound-MAE (ViT-Large/16) checkpoint.
4. Evaluate each: `python scripts/evaluate.py --checkpoint outputs/<run>/best.pt`

Tips: watch `val_auroc` per epoch; if train loss falls but val AUROC drops, you're overfitting (more augmentation, fewer epochs, freeze more layers). Keep a copy of each config you run (e.g. `configs/dinov2.yaml`) so results are reproducible.

✅ **Checkpoint:** test AUROC (+ CI) for at least two backbones, compared against Phase 4.

---

## Phase 6 · Fusion (week 6)

```bash
python scripts/train.py --fusion
python scripts/evaluate.py --checkpoint outputs/<backbone>_fusion_H/best.pt
```

The fusion model concatenates the image embedding with standardised biomarkers (`fusion.tabular_features` in the config; add AutoMorph columns like `am_...AVR...` there once you have them).

✅ **Checkpoint:** one table comparing age/sex-only, biomarkers-only, image-only and fusion. Whatever the result, it's a finding; write down why you think it happened.

---

## Phase 7 · Explainability (week 7)

- **Grad-CAM** (`explain/gradcam.py`): heatmaps for CNN backbones. Check whether the model focuses on vessels and the optic disc, or on image borders and artefacts (a red flag). For ViTs, use the `pytorch-grad-cam` library with a `reshape_transform`.
- **SHAP** (Phase 4 plot): global biomarker importance.
- Look at the 10 most confident false positives and false negatives in `test_predictions.csv`. What do they have in common?

✅ **Checkpoint:** a figure with 4–6 Grad-CAM examples and one paragraph of error analysis.

---

## Phase 8 · Demo (week 8)

```bash
python scripts/run_demo.py --checkpoint outputs/efficientnet_b0_image_H/best.pt
```

Open http://127.0.0.1:7860, upload a fundus image, and see the quality check, risk score, Grad-CAM and vessel map. To publish, create a Hugging Face Space (Gradio SDK), add an `app.py` that calls `build_demo(...).launch()`, plus `requirements.txt` and the checkpoint (use Git LFS). Keep the disclaimer visible.

✅ **Checkpoint:** a working local demo (and optionally a public Space link).

---

## Phase 9 · Stronger data (weeks 9–10, optional)

- **BRSET** (Brazilian retinal dataset, PhysioNet): has hypertension/diabetes labels with more metadata. Requires a PhysioNet credentialed account and a short research-ethics course; apply early, approval takes time. Write a `data/brset.py` loader mirroring `data/odir.py`, then **train on ODIR, test on BRSET**. External validation is the strongest evidence you can show.
- **UK Biobank**: real CVD outcomes, but paid access and analysis only inside their research platform. A stretch goal.

---

## Phase 10 · Write-up

README results table, figures (ROC curves, Grad-CAM, SHAP), limitations (label noise, rarity of `H`, age confounding, single dataset), and a clear statement that this estimates risk factors and is not a diagnostic tool. Link the demo and the original paper.

---

### When something breaks

| Symptom | Likely fix |
|---|---|
| `ModuleNotFoundError: retinavasc` | Activate `.venv` and run `pip install -e .` |
| `No images found` | Check `paths:` in the config matches where you unzipped |
| CUDA out of memory | Lower `train.batch_size`, or use `efficientnet_b0` |
| Windows DataLoader hangs | Set `train.num_workers: 0` |
| `val_auroc` is `nan` | Validation split has no positives: use the real dataset, not a tiny subset |
| Pretrained weights won't download | Check internet/proxy, or set `model.pretrained: false` to test the code |
