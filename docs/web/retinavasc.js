/* RetinaVasc in-browser demo: preprocessing, calibration and wording.
 *
 * A JavaScript port of the Python evaluation pipeline, checked pixel for pixel against it:
 *   crop_to_fundus (src/retinavasc/preprocessing/fundus.py), then torchvision Resize(224) on a
 *   PIL image (Pillow's bilinear resampling with antialiasing, 8-bit fixed point) and
 *   CenterCrop(224), then ImageNet normalisation (src/retinavasc/data/dataset.py).
 * Calibration and wording follow src/retinavasc/calibration.py and src/retinavasc/app/risk.py.
 * Works in the browser (window.RetinaVasc) and in Node (module.exports) for testing.
 */
(function (root) {
  "use strict";

  const SIZE = 224;
  const MEAN = [0.485, 0.456, 0.406];
  const STD = [0.229, 0.224, 0.225];

  // Platt calibration fitted on the validation split (outputs/efficientnet_b0_image_H/calibrator.json).
  const PLATT = { a: 0.5313941568396047, b: -2.825018730020225 };
  const EPS = 1e-6;

  // From src/retinavasc/app/risk.py (cut-offs from the validation split, never test).
  const BASE_RATE = 142 / 4503;
  const LOWER_BELOW = 0.0164;
  const HIGHER_FROM = 0.0554;
  const BANDS = ["lower than average", "typical", "higher than average"];
  const SENTENCES = {
    "lower than average": "The model found fewer of the retinal changes it learned from hypertensive " +
      "retinopathy than in most photos it was trained on.",
    "typical": "The model's score is in the usual range for the photos it was trained on.",
    "higher than average": "The model found more of the visible retinal changes it learned from hypertensive " +
      "retinopathy than in most photos it was trained on. This is not a diagnosis: other eye conditions, " +
      "such as retinal vein occlusion, can produce similar changes.",
  };
  const DISCLAIMER = "Research demo. The model was trained on hypertensive retinopathy visible in fundus photos " +
    "(ODIR-5K), not on blood pressure readings. It does not measure blood pressure, it is not a medical device, " +
    "and it must not be used for diagnosis or treatment decisions.";

  // ---- fundus crop: red channel > 15, 5x5 morphological opening, bounding box + 4 px ----
  function openMask(mask, w, h, r) {
    // Separable square erosion then dilation; pixels outside the image are ignored (as in OpenCV).
    const tmp = new Uint8Array(w * h), out = new Uint8Array(w * h);
    const pass = (src, dst, isMin, horizontal) => {
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          let v = isMin ? 1 : 0;
          for (let d = -r; d <= r; d++) {
            const xx = horizontal ? x + d : x, yy = horizontal ? y : y + d;
            if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
            const s = src[yy * w + xx];
            if (isMin) { if (s === 0) { v = 0; break; } } else if (s === 1) { v = 1; break; }
          }
          dst[y * w + x] = v;
        }
      }
    };
    pass(mask, tmp, true, true); pass(tmp, out, true, false);     // erode
    pass(out, tmp, false, true); pass(tmp, out, false, false);    // dilate
    return out;
  }

  function cropToFundus(rgba, w, h, thresh = 15, pad = 4) {
    const mask = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) mask[i] = rgba[4 * i] > thresh ? 1 : 0;
    const m = openMask(mask, w, h, 2);
    let n = 0, y0 = h, y1 = -1, x0 = w, x1 = -1;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (m[y * w + x]) {
          n++;
          if (y < y0) y0 = y; if (y > y1) y1 = y;
          if (x < x0) x0 = x; if (x > x1) x1 = x;
        }
      }
    }
    if (n < 0.05 * w * h) return { x: 0, y: 0, w, h };
    const ya = Math.max(y0 - pad, 0), yb = Math.min(y1 + pad, h);
    const xa = Math.max(x0 - pad, 0), xb = Math.min(x1 + pad, w);
    return { x: xa, y: ya, w: xb - xa, h: yb - ya };
  }

  // ---- Pillow bilinear resampling (ImagingResample, 8-bit, PRECISION_BITS = 22) ----
  const PB = 22;
  function coeffs(inSize, outSize) {
    const scale = inSize / outSize, fs = Math.max(scale, 1), support = fs;
    const res = [];
    for (let xx = 0; xx < outSize; xx++) {
      const center = (xx + 0.5) * scale;
      const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
      const xmax = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
      const k = []; let ww = 0;
      for (let x = 0; x < xmax; x++) {
        const t = Math.abs((x + xmin - center + 0.5) / fs);
        const v = t < 1 ? 1 - t : 0; k.push(v); ww += v;
      }
      const ki = k.map((v) => { const n = ww ? v / ww : 0; return Math.trunc(n * (1 << PB) + (n < 0 ? -0.5 : 0.5)); });
      res.push([xmin, ki]);
    }
    return res;
  }

  // img: {data: Uint8Array RGB, w, h}; resample along one axis with uint8 rounding as Pillow does
  function resample(img, outSize, horizontal) {
    const inSize = horizontal ? img.w : img.h;
    const ow = horizontal ? outSize : img.w, oh = horizontal ? img.h : outSize;
    const out = new Uint8Array(ow * oh * 3), cs = coeffs(inSize, outSize), half = 1 << (PB - 1), div = 2 ** PB;
    for (let y = 0; y < oh; y++) {
      for (let x = 0; x < ow; x++) {
        const [xmin, ki] = cs[horizontal ? x : y];
        for (let c = 0; c < 3; c++) {
          let ss = half;
          for (let j = 0; j < ki.length; j++) {
            const sx = horizontal ? xmin + j : x, sy = horizontal ? y : xmin + j;
            ss += img.data[(sy * img.w + sx) * 3 + c] * ki[j];
          }
          const v = Math.floor(ss / div);
          out[(y * ow + x) * 3 + c] = v < 0 ? 0 : v > 255 ? 255 : v;
        }
      }
    }
    return { data: out, w: ow, h: oh };
  }

  function roundHalfEven(x) {
    const f = Math.floor(x), d = x - f;
    return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1);
  }

  // Full eval pipeline. rgba: RGBA bytes of the whole photo. Returns the 224x224 RGB frame
  // the model sees, the NCHW float tensor, and the crop box (for display).
  function preprocess(rgba, w, h) {
    const box = cropToFundus(rgba, w, h);
    const rgb = new Uint8Array(box.w * box.h * 3);
    for (let y = 0; y < box.h; y++) {
      for (let x = 0; x < box.w; x++) {
        const s = ((box.y + y) * w + box.x + x) * 4, d = (y * box.w + x) * 3;
        rgb[d] = rgba[s]; rgb[d + 1] = rgba[s + 1]; rgb[d + 2] = rgba[s + 2];
      }
    }
    let img = { data: rgb, w: box.w, h: box.h };
    let ow, oh;
    if (box.w < box.h) { ow = SIZE; oh = Math.trunc(SIZE * box.h / box.w); }
    else { oh = SIZE; ow = Math.trunc(SIZE * box.w / box.h); }
    if (ow !== img.w) img = resample(img, ow, true);
    if (oh !== img.h) img = resample(img, oh, false);
    const top = roundHalfEven((oh - SIZE) / 2), left = roundHalfEven((ow - SIZE) / 2);
    const frame = new Uint8Array(SIZE * SIZE * 3), tensor = new Float32Array(3 * SIZE * SIZE);
    for (let y = 0; y < SIZE; y++) {
      for (let x = 0; x < SIZE; x++) {
        for (let c = 0; c < 3; c++) {
          const v = img.data[((top + y) * img.w + left + x) * 3 + c];
          frame[(y * SIZE + x) * 3 + c] = v;
          tensor[c * SIZE * SIZE + y * SIZE + x] = (v / 255 - MEAN[c]) / STD[c];
        }
      }
    }
    return { frame, tensor, box };
  }

  function calibrate(p) {
    const q = Math.min(Math.max(p, EPS), 1 - EPS);
    return 1 / (1 + Math.exp(-(PLATT.a * Math.log(q / (1 - q)) + PLATT.b)));
  }

  const relativeRisk = (pCal) => pCal / BASE_RATE;
  const riskBand = (pCal) => (pCal >= HIGHER_FROM ? BANDS[2] : pCal >= LOWER_BELOW ? BANDS[1] : BANDS[0]);
  function describeRelativeRisk(rr) {
    if (rr < 0.1) return "less than 0.1 times the average image in the training data";
    return `about ${rr < 10 ? rr.toFixed(1) : rr.toFixed(0)} times the average image in the training data`;
  }

  // Jet colormap (as OpenCV COLORMAP_JET) for the Grad-CAM overlay; t in [0, 1] -> [r, g, b]
  function jet(t) {
    const c = (x) => Math.max(0, Math.min(1, x));
    return [c(1.5 - Math.abs(4 * t - 3)), c(1.5 - Math.abs(4 * t - 2)), c(1.5 - Math.abs(4 * t - 1))].map((v) => Math.round(255 * v));
  }

  const api = { SIZE, PLATT, BASE_RATE, LOWER_BELOW, HIGHER_FROM, BANDS, SENTENCES, DISCLAIMER,
    cropToFundus, preprocess, calibrate, relativeRisk, riskBand, describeRelativeRisk, jet, roundHalfEven };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.RetinaVasc = api;
})(typeof window !== "undefined" ? window : globalThis);
