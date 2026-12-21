"""Phase 7: quantitative explainability for an image-only checkpoint.

Runs four analyses on the test split and writes them to outputs/<run>/explain/:

  1. gradcam_examples.png  Grad-CAM for the most confident true positives, the
                           most confident false positives labelled "normal fundus",
                           and the missed positives.
  2. attention.csv/.json   For every test image: share of Grad-CAM attention on
                           vessels, optic disc and outside the retina, and the
                           enrichment (share / area). Enrichment > 1 = the model
                           looks there more than the region's size explains.
  3. sanity.json           Spearman correlation between heatmaps from the trained
                           model and from a copy with its top layers randomised.
                           Low correlation = the maps reflect what was learned.
  2b. mean_cam.png        Average heatmap for true positives, for high-scored
      template.json        negatives, and overall; plus how closely each image's
                           map matches the average positive map. If most maps match
                           it closely, the model is using a fixed location rather than
                           image-specific findings.
  4. occlusion.json        Test AUROC after inpainting the vessels, the disc, and
                           matched control regions. A drop for vessels/disc that is
                           larger than for the controls = the model is sensitive to
                           them. Caveat: an image with its vessels painted out is
                           itself abnormal (out of distribution), so a vessel effect
                           shows sensitivity to vessel appearance, not proof that the
                           model uses vessels to detect H. Watch mean p for H- too:
                           if it jumps, the inpainting looks like disease to the model.

Usage:
  python scripts/explain.py --checkpoint outputs/efficientnet_b0_image_H/best.pt
  options: --skip-occlusion, --n-sanity 100, --limit N (debug on N test images)
  --dose-only: skip everything else and run the vessel dose-response test (fade vessels
  25/50/75/100%). If mean p for H- rises steadily with the fade, the model reads vessel
  visibility (as in arteriolar attenuation); if nothing happens until the vessels are fully
  gone, the full-occlusion effect was the image looking unnatural.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from tqdm import tqdm  # noqa: E402

from retinavasc.config import get_device, load_config  # noqa: E402
from retinavasc.data.dataset import build_transforms, read_rgb  # noqa: E402
from retinavasc.engine import predict  # noqa: E402
from retinavasc.explain.analysis import (OCCLUSIONS, BatchGradCAM, attention_shares, occlude,  # noqa: E402
                                         randomized_copy, region_masks, to_model_frame)
from retinavasc.explain.gradcam import overlay  # noqa: E402
from retinavasc.metrics import evaluate_predictions, paired_auroc_diff  # noqa: E402
from retinavasc.models.classifier import ImageClassifier  # noqa: E402
from retinavasc.preprocessing.fundus import crop_to_fundus  # noqa: E402


def eye_keywords(df: pd.DataFrame) -> pd.Series:
    if not {"Left-Diagnostic Keywords", "Right-Diagnostic Keywords", "eye"} <= set(df.columns):
        return pd.Series([""] * len(df), index=df.index)
    left = df["eye"].eq("left")
    return pd.Series(np.where(left, df["Left-Diagnostic Keywords"], df["Right-Diagnostic Keywords"]),
                     index=df.index).astype(str)


class MaskedTestSet(Dataset):
    """Model input + region masks (in the model frame) for each test image."""

    def __init__(self, df, image_size):
        self.df, self.size = df.reset_index(drop=True), image_size
        self.tf = build_transforms(image_size, train=False)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        rgb = crop_to_fundus(read_rgb(self.df.loc[i, "image_path"]))
        m = region_masks(rgb, self.size)
        return self.tf(rgb), i, {k: torch.from_numpy(v) for k, v in m.items()}


class OccludedTestSet(Dataset):
    def __init__(self, df, image_size, label, variant):
        self.df, self.label, self.variant = df.reset_index(drop=True), label, variant
        self.tf = build_transforms(image_size, train=False)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        rgb = crop_to_fundus(read_rgb(self.df.loc[i, "image_path"]))
        return self.tf(occlude(rgb, self.variant, seed=i)), torch.tensor(float(self.df.loc[i, self.label]))


def load_image_model(ckpt_path, cfg, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("fusion"):
        raise SystemExit("explain.py works on image-only checkpoints (fusion models also need biomarker input).")
    model = ImageClassifier(cfg.model.backbone, False, cfg.model.dropout)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def run_attention(model, te, cfg, device, loader_kw):
    cam_fn = BatchGradCAM(model)
    rows, cams = [], {}
    dl = DataLoader(MaskedTestSet(te, cfg.data.image_size), shuffle=False, **loader_kw)
    for x, idx, masks in tqdm(dl, desc="grad-cam"):
        cam, prob = cam_fn(x.to(device))
        for j, i in enumerate(idx.tolist()):
            m = {k: v[j].numpy().astype(bool) for k, v in masks.items()}
            rows.append({"row": i, "cam_prob": float(prob[j]), **attention_shares(cam[j], m)})
            cams[i] = cam[j].astype(np.float16)
    cam_fn.remove()
    return pd.DataFrame(rows).set_index("row").sort_index(), cams


def run_sanity(model, te, cfg, device, loader_kw, cams, n):
    rnd = randomized_copy(model).to(device).eval()
    cam_fn = BatchGradCAM(rnd)
    sub = te.iloc[:n]
    dl = DataLoader(MaskedTestSet(sub, cfg.data.image_size), shuffle=False, **loader_kw)
    rs = []
    for x, idx, _ in tqdm(dl, desc="sanity"):
        cam_r, _ = cam_fn(x.to(device))
        for j, i in enumerate(idx.tolist()):
            r = spearmanr(cams[i].astype(np.float32).ravel()[::7], cam_r[j].ravel()[::7]).statistic
            rs.append(float(np.nan_to_num(r)))
    cam_fn.remove()
    return {"n_images": len(rs), "spearman_mean": float(np.mean(rs)), "spearman_median": float(np.median(rs)),
            "note": "correlation between trained-model and top-layer-randomised Grad-CAM; near 0 is good"}


def run_occlusion(model, te, cfg, device, loader_kw, label, variants=OCCLUSIONS):
    pids = te["patient_id"].to_numpy()
    probs, out = {}, {}
    for variant in ("original", *variants):
        dl = DataLoader(OccludedTestSet(te, cfg.data.image_size, label, variant), shuffle=False, **loader_kw)
        y, p = predict(model, dl, device)
        probs[variant] = p
        r = evaluate_predictions(pids, y, p)
        out[variant] = {"auroc": r["auroc"], "auroc_95ci": r["auroc_95ci"], "patient_auroc": r["patient_auroc"],
                        "mean_prob_pos": float(p[y == 1].mean()), "mean_prob_neg": float(p[y == 0].mean())}
        if variant != "original":
            d, lo, hi, pr = paired_auroc_diff(y, p, probs["original"], pids)
            out[variant].update({"auroc_change": d, "change_95ci": [lo, hi], "share_resamples_auroc_down": 1 - pr})
    return out, probs


def template_analysis(att, cams, label, out_dir):
    """Average maps per group, and per-image correlation with the mean true-positive map."""
    idx = att.index.to_numpy()
    stack = np.stack([cams[i].astype(np.float32) for i in idx])
    hi = att["prob"].to_numpy() >= 0.5
    y = att[label].to_numpy() == 1
    groups = {"true positives (H+, scored>=0.5)": hi & y, "false positives (H-, scored>=0.5)": hi & ~y,
              "all H+": y, "all images": np.ones(len(idx), bool)}
    means = {g: stack[m].mean(0) for g, m in groups.items() if m.any()}
    tmpl = means.get("true positives (H+, scored>=0.5)", means["all H+"] if "all H+" in means else stack.mean(0))
    t = tmpl.ravel()[::7]
    corr = np.array([spearmanr(c.ravel()[::7], t).statistic for c in stack])
    corr = np.nan_to_num(corr)
    res = {g: {"n": int(m.sum()), "corr_with_mean_TP_map_mean": float(corr[m].mean()),
               "corr_with_mean_TP_map_median": float(np.median(corr[m]))} for g, m in groups.items() if m.any()}
    res["note"] = ("Spearman correlation of each image's Grad-CAM with the average true-positive map. "
                   "High values for false positives too = a fixed spatial habit, not image-specific evidence.")
    # Left vs right eye: the eyes are mirror images, so attention that follows anatomy should
    # mirror between them; attention fixed in the image frame (camera, eyelid) should not.
    if "eye" in att.columns:
        eye = att["eye"].to_numpy()
        lm, rm = hi & (eye == "left"), hi & (eye == "right")
        if lm.sum() >= 3 and rm.sum() >= 3:
            L, R = stack[lm].mean(0), stack[rm].mean(0)
            direct = float(spearmanr(L.ravel()[::7], R.ravel()[::7]).statistic)
            mirrored = float(spearmanr(L.ravel()[::7], R[:, ::-1].ravel()[::7]).statistic)
            res["left_vs_right_scored_ge_0.5"] = {
                "n_left": int(lm.sum()), "n_right": int(rm.sum()),
                "corr_same_position": direct, "corr_mirrored": mirrored,
                "note": ("mirrored > same_position: attention follows anatomy; same_position > mirrored: fixed "
                         "image position. Training used horizontal-flip augmentation, which pushes maps towards "
                         "symmetry, so small differences are not meaningful.")}
            means[f"scored>=0.5, left eyes"] = L
            groups[f"scored>=0.5, left eyes"] = lm
            means[f"scored>=0.5, right eyes"] = R
            groups[f"scored>=0.5, right eyes"] = rm
    (out_dir / "template.json").write_text(json.dumps(res, indent=2))
    fig, axes = plt.subplots(1, len(means), figsize=(3.2 * len(means), 3.4))
    for ax, (g, m) in zip(np.atleast_1d(axes), means.items()):
        ax.imshow(m, cmap="jet", vmin=0, vmax=max(float(m.max()), 1e-6))
        ax.set_title(f"{g}\nn={int(groups[g].sum())}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Average Grad-CAM in the model's 224x224 input frame", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "mean_cam.png", dpi=130)
    plt.close(fig)
    return res


def example_grid(te, att, cams, cfg, out_png, n_per=4):
    kw = eye_keywords(te)
    p = te["prob"].to_numpy()
    y = te[cfg.data.label].to_numpy()
    tp = np.where(y == 1)[0][np.argsort(-p[y == 1])][:n_per]
    normal_fp = np.where((y == 0) & kw.str.contains("normal fundus").to_numpy())[0]
    fp = normal_fp[np.argsort(-p[normal_fp])][:n_per]
    fn = np.where(y == 1)[0][np.argsort(p[y == 1])][:n_per]
    groups = [("Highest-scored positives", tp), ('Highest-scored negatives labelled "normal fundus"', fp),
              ("Lowest-scored positives", fn)]
    fig, axes = plt.subplots(len(groups), n_per * 2, figsize=(n_per * 4.2, len(groups) * 2.6))
    for r, (title, idxs) in enumerate(groups):
        for c in range(n_per):
            a_img, a_cam = axes[r, 2 * c], axes[r, 2 * c + 1]
            a_img.axis("off"), a_cam.axis("off")
            if c >= len(idxs):
                continue
            i = int(idxs[c])
            rgb = to_model_frame(crop_to_fundus(read_rgb(te.iloc[i]["image_path"])), cfg.data.image_size,
                                 interpolation=3)  # INTER_AREA
            a_img.imshow(rgb)
            a_cam.imshow(overlay(rgb, cams[i].astype(np.float32)))
            a_img.set_title(f"{title if c == 0 else ''}\np={p[i]:.2f}  {kw.iloc[i].replace('，', ', ')[:28]}", fontsize=7, loc="left")
            a_cam.set_title(f"vessel enr {att.loc[i, 'vessels_enrichment']:.2f}  disc enr "
                            f"{att.loc[i, 'disc_enrichment']:.2f}", fontsize=7)
    fig.suptitle("Grad-CAM (EfficientNet-B0). Enrichment = attention share / area share; 1 = chance", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--skip-occlusion", action="store_true")
    ap.add_argument("--n-sanity", type=int, default=100)
    ap.add_argument("--limit", type=int, default=None, help="debug: only the first N test images")
    ap.add_argument("--dose-only", action="store_true", help="only run the vessel fade dose-response test")
    args = ap.parse_args()
    cfg = load_config(args.config)
    label = cfg.data.label
    device = get_device(cfg.train.device)
    run_dir = Path(args.checkpoint).parent
    out_dir = run_dir / "explain"
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_path = run_dir / "test_predictions.csv"
    if not pred_path.exists():
        raise SystemExit(f"Missing {pred_path}. Run evaluate.py on this checkpoint first.")
    te = pd.read_csv(pred_path).reset_index(drop=True)
    if args.limit:
        te = te.iloc[: args.limit].reset_index(drop=True)
    model = load_image_model(args.checkpoint, cfg, device)
    nw = cfg.train.num_workers
    loader_kw = dict(batch_size=16, num_workers=nw, persistent_workers=nw > 0)

    if args.dose_only:
        levels = ("vessels_fade_0.25", "vessels_fade_0.5", "vessels_fade_0.75", "vessels")
        occ, _ = run_occlusion(model, te, cfg, device, loader_kw, label, variants=levels)
        (out_dir / "occlusion_dose.json").write_text(json.dumps(occ, indent=2))
        print(f"\nVessel dose-response ({len(te)} test images; fade vessels towards the inpainted image)")
        print(f"{'fade':8s} {'AUROC':>6s} {'change vs original (95% CI)':>30s} {'mean p, H+':>10s} {'mean p, H-':>10s}")
        names = {"original": "0%", "vessels_fade_0.25": "25%", "vessels_fade_0.5": "50%",
                 "vessels_fade_0.75": "75%", "vessels": "100%"}
        for k, r in occ.items():
            ch = f"{r['auroc_change']:+.3f} [{r['change_95ci'][0]:+.3f}, {r['change_95ci'][1]:+.3f}]" if "auroc_change" in r else ""
            print(f"{names[k]:8s} {r['auroc']:6.3f} {ch:>30s} {r['mean_prob_pos']:10.3f} {r['mean_prob_neg']:10.3f}")
        print(f"\nSaved {out_dir / 'occlusion_dose.json'}")
        return

    # 1 + 2. attention
    att, cams = run_attention(model, te, cfg, device, loader_kw)
    keep = [c for c in ["image_path", "patient_id", label, "prob", "eye"] if c in te.columns]
    att = pd.concat([te[keep], eye_keywords(te).rename("eye_keywords"), att], axis=1)
    att.to_csv(out_dir / "attention.csv", index=False)
    cols = ["outside_fov_share", "vessels_share", "vessels_area", "vessels_enrichment",
            "disc_share", "disc_area", "disc_enrichment"]
    # Grad-CAM shows evidence FOR the positive class. On a confidently negative image that
    # evidence is near zero and the min-max-normalised map is mostly noise, so read the
    # H+ and "scored >= 0.5" rows; the H- row is reported only for completeness.
    groups = {"H+": att[label] == 1, "scored>=0.5": att["prob"] >= 0.5, "H-": att[label] == 0}
    summary = {g: {**att.loc[m, cols].mean().to_dict(), "n": int(m.sum())} for g, m in groups.items()}
    summary["note"] = "H- maps are mostly noise (little evidence for the positive class); interpret H+ and scored>=0.5"
    (out_dir / "attention.json").write_text(json.dumps(summary, indent=2))
    example_grid(te, att, cams, cfg, out_dir / "gradcam_examples.png")
    tmpl = template_analysis(att, cams, label, out_dir)

    print(f"\nGrad-CAM attention over {len(att)} test images (enrichment 1.0 = chance)")
    print(f"{'':11s} {'outside retina':>14s} {'vessel share':>12s} {'vessel area':>11s} {'vessel enr':>10s} "
          f"{'disc share':>10s} {'disc area':>9s} {'disc enr':>8s}")
    for g in groups:
        s = summary[g]
        if not s["n"]:
            continue
        print(f"{g:11s} {s['outside_fov_share']:14.3f} {s['vessels_share']:12.3f} {s['vessels_area']:11.3f} "
              f"{s['vessels_enrichment']:10.2f} {s['disc_share']:10.3f} {s['disc_area']:9.3f} {s['disc_enrichment']:8.2f}"
              f"   n={s['n']}")
    print("(H- maps are mostly noise: a confidently negative image has little evidence for the positive class.)")
    print("\nSimilarity to the average true-positive map (Spearman; high for false positives = fixed spatial habit)")
    for g, r in tmpl.items():
        if isinstance(r, dict) and "n" in r:
            print(f"  {g:36s} mean {r['corr_with_mean_TP_map_mean']:.2f}  median {r['corr_with_mean_TP_map_median']:.2f}  n={r['n']}")
    lr = tmpl.get("left_vs_right_scored_ge_0.5")
    if lr:
        print(f"Left vs right eyes (scored>=0.5, n={lr['n_left']}/{lr['n_right']}): same position {lr['corr_same_position']:.2f}, "
              f"mirrored {lr['corr_mirrored']:.2f}  (mirrored higher = follows anatomy; same higher = fixed image position)")

    # 3. sanity check
    sanity = run_sanity(model, te, cfg, device, loader_kw, cams, min(args.n_sanity, len(te)))
    (out_dir / "sanity.json").write_text(json.dumps(sanity, indent=2))
    print(f"\nSanity check: Spearman(trained CAM, randomised CAM) = {sanity['spearman_mean']:.2f} "
          f"(median {sanity['spearman_median']:.2f}, n={sanity['n_images']}); near 0 means the maps depend on learning")

    # 4. occlusion
    if not args.skip_occlusion:
        occ, probs = run_occlusion(model, te, cfg, device, loader_kw, label)
        (out_dir / "occlusion.json").write_text(json.dumps(occ, indent=2))
        pd.DataFrame({"image_path": te["image_path"], **{f"p_{k}": v for k, v in probs.items()}}).to_csv(
            out_dir / "occlusion_predictions.csv", index=False)
        print(f"\nOcclusion test ({len(te)} test images; inpaint a region, re-score)")
        print(f"{'variant':16s} {'AUROC':>6s} {'change vs original (95% CI)':>30s} {'mean p, H+':>10s} {'mean p, H-':>10s}")
        for k, r in occ.items():
            ch = f"{r['auroc_change']:+.3f} [{r['change_95ci'][0]:+.3f}, {r['change_95ci'][1]:+.3f}]" if "auroc_change" in r else ""
            print(f"{k:16s} {r['auroc']:6.3f} {ch:>30s} {r['mean_prob_pos']:10.3f} {r['mean_prob_neg']:10.3f}")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
