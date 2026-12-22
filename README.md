# RetinaVasc: cardiovascular risk from retinal images

An open, reproducible study of whether retinal photographs carry signs of hypertension, using public data, honest baselines and measured explanations.

> **Not a diagnostic tool.** This is a research and portfolio project. It has not been clinically validated and must not be used to make decisions about anyone's health.

**Try it:** [live demo on Hugging Face](https://huggingface.co/spaces/anurag325/retinavasc-demo). The model runs in your browser, so photos are never uploaded. Model card: [anurag325/retinavasc-efficientnet-b0](https://huggingface.co/anurag325/retinavasc-efficientnet-b0).

## At a glance

- **What:** a pipeline that scores retinal fundus photographs for hypertensive retinopathy, using classical vessel measurements, a fine-tuned image model (EfficientNet-B0), and a fusion of the two.
- **Question:** can the retina show cardiovascular risk factors, and does a deep model add anything beyond age, sex and simple vessel measurements?
- **Result:** on the same test patients, an age and sex baseline scores AUROC 0.509. The image model scores 0.843 [95% CI 0.727, 0.936] on its first training run, but 0.757 and 0.737 on two more seeds; averaging the three runs' probabilities (a seed ensemble) gives 0.835 [0.742, 0.923]. Fusing the image with vessel measurements scores 0.793 to 0.857 (seed ensemble 0.855), higher than the image model in every seed but never by a clear margin. Vessel measurements alone reach 0.63 to 0.65 in 5-fold cross-validation.
- **How:** patient-grouped splits (both eyes of a person stay together), confidence intervals from a patient-level bootstrap, paired comparisons on identical test patients, and explanations that are tested rather than only shown.
- **Built with:** Python, PyTorch, timm, scikit-learn, OpenCV, SHAP, Grad-CAM, ONNX Runtime Web, Gradio, pytest.

**Summary.** I re-implemented the approach of Prasad et al. (2024), who combined retinal vessel measurements with an EfficientNet-B0 classifier on private data, using the public ODIR-5K dataset instead (6,304 images from 3,330 patients after a quality check). The image model outperforms an age and sex baseline and a vessel-measurement model, though its test AUROC moves a lot between training runs (0.737 to 0.843 over three seeds). Explainability tests show its predictions depend on learned features, that removing vessels changes its scores in a graded way, and that it does not rely on the optic disc. The main caveat is the label: in ODIR, "hypertension" means hypertensive retinopathy visible in the image, not a blood pressure reading, so these results show the model detects visible retinal damage, not that it predicts blood pressure.

## In plain words

Doctors can see small blood vessels directly when they photograph the back of the eye. Long-term high blood pressure can narrow and damage those vessels, which is called hypertensive retinopathy. I trained computer models to spot it in eye photographs and checked them against a simple baseline that only knows a person's age and sex. The image model does much better than that baseline. I also tested where the model looks and what happens when parts of the image are hidden. It is a study of what is possible on public data, not a medical device.

## Results

All models are scored on the same held-out test set: 905 images from 476 patients, of whom 15 have the condition. AUROC measures how well a model ranks positive cases above negative ones: 0.5 is a coin flip, 1.0 is perfect. Brackets show 95% confidence intervals from resampling patients (both eyes together).

| Model | Inputs | Test AUROC [95% CI] | Patient-level AUROC | Gain over age and sex, paired [95% CI] | 5-fold CV AUROC [95% CI] |
| --- | --- | --- | --- | --- | --- |
| age_sex_only | age, sex | 0.509 [0.358, 0.671] | 0.513 | (baseline) | 0.550 [0.492, 0.609] |
| biomarkers_only | 4 vessel measurements | 0.681 [0.546, 0.824] | 0.696 | +0.176 [-0.060, +0.398] | 0.626 [0.573, 0.678] |
| logreg | vessels + age, sex | 0.663 [0.530, 0.790] | 0.691 | +0.156 [-0.008, +0.312] | 0.636 [0.587, 0.686] |
| gboost | vessels + age, sex | 0.644 [0.553, 0.736] | 0.626 | +0.138 [-0.063, +0.327] | 0.651 [0.610, 0.692] |
| **Image model** | fundus photo (EfficientNet-B0) | **0.843 [0.727, 0.936]** | **0.869** | **+0.338 [+0.129, +0.535]** | not run |
| **Fusion** | photo + vessels + age, sex | **0.857 [0.771, 0.935]** | **0.902** | **+0.351 [+0.187, +0.518]** | not run |

The image and fusion rows are the first training run (seed 42), the one used for explainability, the external test and the demo. Two more seeds of each ([scripts/summarise_seeds.py](scripts/summarise_seeds.py)):

| Model | Seed 42 | Seed 1 | Seed 2 | Mean of the 3 AUROCs | Seed ensemble (mean probability) [95% CI] | Ensemble gain over age and sex |
| --- | --- | --- | --- | --- | --- | --- |
| Image model | 0.843 | 0.757 | 0.737 | 0.779 | 0.835 [0.742, 0.923] | +0.329 [+0.136, +0.521] |
| Fusion | 0.857 | 0.838 | 0.793 | 0.830 | 0.855 [0.761, 0.932] | +0.348 [+0.153, +0.537] |

How to read this:

- **The image model beats the vessel models** on the same patients: +0.200 [+0.077, +0.300] over gboost. Against biomarkers_only the gain is +0.162 [-0.006, +0.319], likely real but not conclusive with 15 positive patients.
- **Single training runs vary a lot.** With 15 positive patients in both validation and test, the epoch picked on validation ranges from 1 to 10 and test AUROC spans 0.107 across seeds for the image model and 0.064 for fusion. Every fusion run beats age and sex clearly; for the image model, two of three runs do, and the third gains +0.232 [-0.023, +0.473].
- **Fusion is a little higher and steadier, but not clearly better.** It beats the image model in all three seeds (+0.013, +0.081 and +0.056 on paired comparisons), and its seed ensemble scores above the image model's by +0.019 [-0.032, +0.075]. No single difference has an interval that excludes zero, so the four classical vessel measurements add at most a little to what the image model sees.
- **The paper's AND rule loses most positives.** Prasad et al. flag risk only when both the vessel model and the image model say so. With each threshold chosen on the validation split (and the vessel model refit on the training split only), the rule catches 4 of 30 positive test images: sensitivity 0.133 [0.000, 0.312], specificity 0.976 [0.965, 0.987]. Its accuracy of 0.948 looks better than the paper's 85% only because 97% of test images are negative; balanced accuracy is 0.555, against 0.777 for the image model alone at its own threshold. Averaging the two models' ranked scores instead gives AUROC 0.788 [0.681, 0.889], below the image model by -0.056 [-0.103, -0.012]. An AND rule can catch no more positives than the weaker of its two models, and here the vessel model alone catches the same 4 of 30 ([scripts/compare.py](scripts/compare.py)).
- **Vessel measurements carry some signal.** With only 15 positive test patients the holdout intervals are wide, so cross-validation over all 103 positive patients is the steadier estimate for the tabular models. There, gboost gains +0.101 [+0.035, +0.165] over age and sex, and logreg +0.085 [+0.023, +0.146].
- **Artery and vein calibres point the expected way.** On the 741 patients with usable AutoMorph artery and vein measurements (zone B), the artery-to-vein ratio is lower in eyes with hypertensive retinopathy (AUROC 0.626 [0.574, 0.679]). The three calibre features together (the ratio plus artery and vein calibres scaled to disc size) reach 0.635 [0.576, 0.697] in 5-fold cross-validation, +0.131 [+0.041, +0.224] over age and sex. The lower ratio comes from wider veins rather than narrower arteries, unlike Prasad et al.
- **Age does not explain the result.** Positive patients are slightly younger than the rest (56.1 vs 57.9 years), and the age and sex baseline is close to chance.
- **It is not just a diabetes detector.** The image model's AUROC is 0.78 among diabetic eyes, 0.90 among non-diabetic eyes, and 0.87 after excluding every image with another named disease.
- **It transfers to another hospital, as an abnormality detector.** On JSIEC (Joint Shantou International Eye Centre, China; open data), without retraining, the image model separates the 15 images of severe hypertensive retinopathy from the other 985 with AUROC 0.816 [0.732, 0.887] (0.782 [0.690, 0.868] when blurred photos, easy negatives, are left out) and from normal eyes with 0.993 [0.973, 1.000]. Against look-alike diseases (diabetic retinopathy grades 1 to 3, branch and central vein occlusion, massive hard exudates, cotton-wool spots, vessel tortuosity, preretinal haemorrhage) it drops to 0.689 [0.574, 0.805] ([scripts/external_jsiec.py](scripts/external_jsiec.py)). Central vein occlusion scores as high as the true cases and branch vein occlusion close behind. Hypertension is the main systemic risk factor for vein occlusion and both show haemorrhages and vessel damage, so the model appears to respond to hypertension-related vascular damage in general rather than to hypertensive retinopathy specifically.

![ROC curves on the test split](docs/figures/roc_test.png)
*ROC curves on the 905 test images: the image model and fusion sit well above the vessel model and the age and sex baseline.*

![SHAP summary for the gradient boosting model](docs/figures/shap.png)
*Which inputs push the vessel model's score up or down. Lower fractal dimension (less complex branching) and higher tortuosity (twistier vessels) push the score up, as does male sex.*

## Explainability

Heatmaps are easy to show and easy to over-read, so I tested them over all 905 test images ([scripts/explain.py](scripts/explain.py)).

- **The heatmaps reflect learning.** Grad-CAM maps from the trained model barely correlate with maps from a model with randomised top layers (Spearman 0.09). A heatmap that survived randomisation would mean nothing.
- **Attention does not favour vessels or the optic disc.** For positive images, the share of attention falling on vessels is 0.71 times what their area would predict, and on the disc 0.60 times. The model attends a band across the lower central retina.
- **Hiding vessels changes scores, in a graded way.** Inpainting the vessels lowers AUROC from 0.843 to 0.764 (change -0.081 [-0.153, -0.017]). Inpainting the same number of pixels elsewhere changes nothing (+0.003 [-0.008, +0.018]). Fading vessels by 25, 50, 75 and 100% lowers AUROC step by step (0.836, 0.820, 0.791, 0.764).
- **The drop comes from healthy eyes looking worse.** As vessels fade, the average score of negative images rises from 0.20 to 0.49. Fainter vessels count as evidence for the condition, which is consistent with arteriolar narrowing. Fading dims arteries and veins alike, so this cannot show the model reads the artery to vein ratio specifically.
- **The optic disc is not used.** Inpainting it changes AUROC by -0.001 [-0.019, +0.014].
- **It detects what the label describes.** 29 of 30 positive test images have "hypertensive retinopathy" in that eye's own diagnostic notes; the one that does not scored 0.00.

![Grad-CAM examples](docs/figures/gradcam_examples.png)
*Grad-CAM on test images: highest-scored positives (top), highest-scored negatives labelled "normal fundus" (middle) and lowest-scored positives (bottom), each with the model's score and the ODIR diagnostic keywords.*

![Average Grad-CAM heatmaps](docs/figures/mean_cam.png)
*Average heatmaps in the model's input frame. True positives concentrate in a compact zone below the centre; false positives share it but more diffusely.*

## Demo

**[Live demo](https://huggingface.co/spaces/anurag325/retinavasc-demo)**, hosted free as a static Hugging Face Space. The image model is exported to ONNX ([scripts/export_onnx.py](scripts/export_onnx.py)) and runs in the visitor's browser with ONNX Runtime Web, so no photo leaves the device and no server is needed. The exported graph returns the score and the Grad-CAM map together: for EfficientNet-B0 with a linear head, the gradient Grad-CAM needs has a closed form, which matches the PyTorch Grad-CAM to within 6e-7. The preprocessing is ported to JavaScript ([docs/web/retinavasc.js](docs/web/retinavasc.js)), including Pillow's bilinear resampling, and produces pixel-identical model inputs; on the three examples the page gives the same scores as Python (0.022, 0.833 and 0.809). A test keeps its numbers and wording in step with the Python demo.

The page shows a calibrated probability, how that compares with the average training image ("about N times the average"), a lower, typical or higher band with cut-offs chosen on validation data, a Grad-CAM overlay and a fixed disclaimer. Calibrated probabilities are low for everyone because only 3% of training images are positive, so the demo talks about relative risk, never a diagnosis. The three examples are JSIEC images (credited in [app/examples/SOURCE.md](app/examples/SOURCE.md)). The central vein occlusion example lands in the same band as true hypertensive retinopathy, which is the specificity limit seen in the external test.

**No fundus photo to hand?** Use the three example buttons on the page, or download the open [JSIEC set of 1,000 labelled fundus images](https://zenodo.org/records/3477553) (403 MB) and try photos from different disease folders. None of them were used for training. The demo expects a colour fundus photograph; an ordinary photo of an eye will still get a score, but it means nothing.

![In-browser demo](docs/figures/web_demo.png)
*The in-browser demo on a JSIEC image of severe hypertensive retinopathy.*

The same demo also runs locally as a Gradio app ([app/app.py](app/app.py), UI in [src/retinavasc/app/web.py](src/retinavasc/app/web.py)), on the CPU in under a second once loaded.

## Relation to Prasad et al. 2024

Prasad et al. (2024, *Diagnostics* 14(9):928) used 529 subjects with private, optic-disc-centred images. Their pipeline measured vessel calibres by zone, separated arteries from veins, and trained an EfficientNet-B0 classifier, reporting about 86 to 88% accuracy on 66 validation images and 85% for a combined rule.

**What I reproduced:** an EfficientNet-B0 image classifier, classical vessel measurements fed to tabular models, image and measurement fusion, and Grad-CAM.

**What I added:**

- public data, so anyone can rerun it
- AUROC with confidence intervals instead of accuracy alone, which is misleading when only 3% of images are positive
- splits grouped by patient, so one person's two eyes never land on both sides
- an age and sex baseline, and paired tests against it on identical patients
- 5-fold cross-validation for the tabular models
- quantitative explainability: attention shares over 905 images, a randomisation sanity check, occlusion with matched controls, and a vessel dose-response test

**Partly reproduced:** the paper's key vessel features, the artery and vein calibres CRAE, CRVE and AVR, measured here with AutoMorph on a subsample. The lower artery-to-vein ratio replicates (in eyes with hypertensive retinopathy here, in people with hypertension in the paper), but it comes from wider veins rather than the narrower arteries the paper found. The numbers are not directly comparable: different data, a different label, and a different metric.

## Why you can trust it

Every model goes through one evaluation function ([src/retinavasc/metrics.py](src/retinavasc/metrics.py)), with image-level AUROC, a patient-cluster bootstrap and patient-level AUROC. Model comparisons use a paired bootstrap on the same resampled patients. Splits are stratified and grouped by patient in plain NumPy ([src/retinavasc/data/odir.py](src/retinavasc/data/odir.py)), so they come out identical across scikit-learn versions. The image checkpoint is chosen on validation data only. There are 37 unit tests (`python -m pytest -q`). Training is seeded; rerunning the image model reproduced the same validation scores to four decimals.

## Worth a closer look

- **A leak through missing values.** Gradient boosting learned that "vessel measurements missing" meant "probably not hypertensive", because hazy images (mostly cataract) fail segmentation. Median imputation before fitting removed the shortcut ([scripts/train_tabular.py](scripts/train_tabular.py)).
- **Vessel segmentation that silently failed.** The first Frangi-filter segmentation kept only about 1% of the retina as vessel on real images. I replaced it with a morphological black-hat on the contrast-enhanced green channel, and images too hazy to segment get no measurements instead of wrong ones ([src/retinavasc/biomarkers/vessels.py](src/retinavasc/biomarkers/vessels.py)).
- **Occlusion with controls.** Hiding a region always disturbs a model somewhat. Each occlusion is paired with a same-size control region, and the vessel test is repeated at five strengths, so a drop can be attributed to the content rather than to the editing ([src/retinavasc/explain/analysis.py](src/retinavasc/explain/analysis.py)).

## Quick start

Tested on Windows 11 with conda, Python 3.10, PyTorch 2.7.1 with CUDA 11.8, and a 4 GB GTX 1050. A GPU is needed for the image models; the tabular steps run on a CPU.

```bash
conda create -n retina310 python=3.10
conda activate retina310
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install -e .
python -m pytest -q                          # 37 tests
```

**Get the data.** Download ODIR-5K from Kaggle (`kaggle datasets download -d andrewmvd/ocular-disease-recognition-odir5k --unzip`) and point `paths:` in [configs/default.yaml](configs/default.yaml) at `full_df.csv` and `preprocessed_images/`.

**Run the pipeline:**

```bash
python scripts/prepare_odir.py               # quality check and patient splits
python scripts/extract_biomarkers.py         # vessel measurements, about 14 min
python scripts/train_tabular.py --shap       # tabular models, holdout and 5-fold CV
python scripts/train.py                      # image model, about 13 min on a GTX 1050
python scripts/train.py --fusion             # fusion model
python scripts/train.py --seed 1             # more seeds (also with --fusion); then evaluate.py on each
python scripts/summarise_seeds.py            # seed table, fusion vs image, seed ensembles, gain over age and sex
python scripts/evaluate.py --checkpoint outputs/efficientnet_b0_image_H/best.pt
python scripts/evaluate.py --checkpoint outputs/efficientnet_b0_fusion_H/best.pt
python scripts/evaluate.py --checkpoint outputs/efficientnet_b0_image_H/best.pt --split val   # for the AND-rule thresholds
python scripts/compare.py                    # results table, paired against age_sex_only, and the AND rule
python scripts/explain.py --checkpoint outputs/efficientnet_b0_image_H/best.pt   # about 15 min
python scripts/make_figures.py               # ROC figure and Grad-CAM figures into docs/figures/
python scripts/calibrate.py                  # Platt calibration on val, used by the demo
python app/app.py                            # demo at http://127.0.0.1:7860
python scripts/export_onnx.py                # ONNX model for the in-browser demo (docs/web/)
```

If CUDA runs out of memory, set `train.batch_size: 16`. On Windows with limited RAM, keep `train.num_workers` at 2 or lower.

**Smoke test without real data:** `python scripts/make_dummy_data.py`, then run the pipeline with `--config configs/dummy.yaml`. It writes to `data/processed_dummy/` and `outputs/dummy/`, so it never touches real results.

## Repository map

| Path | What it holds |
| --- | --- |
| [configs/](configs/) | `default.yaml` for real data, `dummy.yaml` for the smoke test |
| [scripts/](scripts/) | one script per pipeline step, from data preparation to explainability |
| [src/retinavasc/data/](src/retinavasc/data/) | ODIR loading, patient-grouped splits, PyTorch dataset |
| [src/retinavasc/preprocessing/](src/retinavasc/preprocessing/) | fundus cropping, contrast enhancement, quality check |
| [src/retinavasc/biomarkers/](src/retinavasc/biomarkers/) | vessel segmentation and measurements, Knudtson calibre formulas, AutoMorph loader |
| [src/retinavasc/models/](src/retinavasc/models/) | timm backbones, image and fusion classifiers |
| [src/retinavasc/explain/](src/retinavasc/explain/) | Grad-CAM, SHAP, attention and occlusion analysis |
| [docs/web/](docs/web/) | in-browser demo: page, JavaScript preprocessing, ONNX model |
| [app/](app/) | local Gradio launcher and three JSIEC example images |
| [src/retinavasc/app/](src/retinavasc/app/) | demo UI, risk wording and bands |
| [tests/](tests/) | unit tests |
| [BUILD_GUIDE.md](BUILD_GUIDE.md) | the phase-by-phase build plan |

Data and model outputs are not in the repository.

## Status and limitations

**Done:** AutoMorph artery and vein calibres (CRAE, CRVE, AVR, zone B), external test on JSIEC, data preparation with a quality check, vessel measurements, tabular models with cross-validation, the EfficientNet-B0 image model, fusion, quantitative explainability, the paper's AND-rule baseline, probability calibration, three-seed runs of the image and fusion models, and a demo (in the browser on Hugging Face, and as a local Gradio app).

**Limitations:**

- **The label is hypertensive retinopathy, not blood pressure.** ODIR's "H" is a diagnosis made by looking at the image. These results show the model detects visible retinal damage. They do not show it can predict blood pressure or hypertension in people without visible signs. That needs a dataset with recorded systemic hypertension; the planned open test set is HRDC (CGI 2023 challenge), whose Task 1 labels patients with hypertension.
- **Few positive cases.** 103 positive patients in total and 15 in the test set, so confidence intervals are wide.
- **Limited external validation.** Training and the main results use ODIR-5K. The external test on JSIEC has only 15 positive images, all severe cases (an easier test than ODIR), and JSIEC has no patient IDs, so its confidence intervals resample images.
- **Few positives make single runs noisy.** Test AUROC for the image model ranges from 0.737 to 0.843 over three seeds, and the explainability analyses, the external test and the demo all use the first run (seed 42, trained before the other seeds), which turned out to be the best of the three image runs.
- **Calibration rests on few positives.** Raw model scores are ranking scores (negative images average 0.20). Platt scaling fitted on validation data ([scripts/calibrate.py](scripts/calibrate.py)) cuts the test Brier score from 0.111 to 0.026 without changing AUROC, but the validation set has only 15 positive patients, and the calibrated probabilities are low for everyone (positive images average 0.17) because only 3% of images are positive. See [docs/figures/calibration_test.png](docs/figures/calibration_test.png).
- **Simple vessel measurements.** The classical segmentation behind the vessel measurements does not separate arteries from veins (AutoMorph does, but only on the subsample below), over-segments heavily diseased retinas and misses fine vessels in dark images.
- **Lenient quality check.** Some missed positives are poor-quality images (ring artefacts, haze) that passed it.
- **AutoMorph on a subsample.** AutoMorph was run on a case-control subsample (all positive patients plus 10 negatives per positive), and its quality filter passed positive images more often than negative ones (89% vs 71%). The calibre results therefore come from complete cases only.

**Not done yet:** DINOv2 and RETFound backbones (code present, not yet evaluated), and external validation with a systemic hypertension label (HRDC, open data).

## Data, credits and licence

- **Data:** ODIR-5K, from the Peking University International Competition on Ocular Disease Intelligent Recognition (ODIR-2019), via [Kaggle](https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k). The dataset is not redistributed here; the example figures show a few of its test images, de-identified by the dataset's publishers. ODIR-5K has no stated licence, so check its terms before reuse.
- **Paper:** Prasad et al. (2024), *Diagnostics* 14(9):928.
- **Tools:** [timm](https://github.com/huggingface/pytorch-image-models), Grad-CAM (Selvaraju et al., 2017; implemented in this repository), [SHAP](https://github.com/shap/shap), [AutoMorph](https://github.com/rmaphoh/AutoMorph).
- **Licence:** MIT, see [LICENSE](LICENSE). This covers the code only; ODIR-5K is not included (apart from the example images in the figures) and keeps its own terms.

## Contact

Anurag Yadav, [github.com/Anurag-YadavIIH](https://github.com/Anurag-YadavIIH)
