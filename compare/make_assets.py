#!/usr/bin/env python3
"""Prepare comparison-page assets and neural-denoised variants.

Subcommands:
  prepare  Convert the darktable-exported TIFFs to 16-bit sRGB PNGs (+ thumbs,
           manifest.json) under img/. Handles the two export flavours found in
           the source folder:
             - ``*_01.tif``  : ICC "sRGB" (display-referred sRGB codes)
             - ``*.tif``     : ICC "PQ P3 RGB" (PQ transfer, Display-P3 primaries,
                               linear 1.0 = 10000 nits -- verified against the
                               paired sRGB exports: median ratio 1.00000 on
                               neutral pixels)
           The sRGB (_01) file is preferred when both exist (it is darktable's
           own display rendering; the PQ file converts to within ~1-2 codes of
           it except at gamut/clipped pixels). The PQ->sRGB conversion error is
           measured and recorded in the manifest either way.
           Both subcommands colour-match every variant to the spatial-nr23
           anchor with a per-channel linear-light LUT (see
           variant_matched_float): sr2x's sidecar XMP stacks filmic x3 +
           exposure x5, which renders it darker/warmer than the others
           (verified by re-rendering its DNG through its own vs a clean
           history with darktable-cli — see README).
  scunet   Run SCUNet (scunet_color_real_psnr.pth) on each variant's
           colour-matched sRGB codes
           (float [0, 1], RGB order, fp32 -- what the network was trained on)
           and write ``<id>-scunet.png`` / ``<id>-scunet.tif`` (16-bit sRGB).
           A narrow clipped-white chroma guard is applied (see
           guard_clipped_white): pixels whose *input* is clipped in all three
           channels carry no colour information, so any strong chroma the
           network invents there is suppressed toward neutral grey at the same
           luminance. Saturated-but-unclipped colours (e.g. the owl's yellow
           eye, input min-channel ~0.2) are untouched.

  video     Encode each dataset's *input* burst frames as a stabilized
            video (img/<dataset>-input.mp4): every NEF developed through
            the clean template at the dataset crop (no denoise), shifted
            by its per-frame medoid alignment shift within the crop
            (geometric medoid of tile phase-correlation shifts vs the
            reference frame, cf. medoidShift in src/viz.js), H.264 CRF 12
            so the input noise survives encoding.
  regenerate  Re-merge each dataset's burst from scratch (headless Chrome
           harness compare/regen_merge.mjs driving the app's own
           mergeBurst/writeDNG: spatial NR23 + frequency NR23 + sr2x NR0,
           reference frame first), re-develop every DNG through one clean
           darktable chain patched to the dataset crop (darktable-cli EXR
           export), then run prepare + denoise (Restormer by default) on
           the staged renders. Workdir: compare/regen/<dataset>/.

Run with the chaiNNer-bundled Python (has torch + spandrel + cv2 + PIL):
  ~/Library/Application Support/chaiNNer/python/python/bin/python3.11 \
      compare/make_assets.py prepare
  ~/Library/Application Support/chaiNNer/python/python/bin/python3.11 \
      compare/make_assets.py scunet
Any Python with numpy/opencv/PIL (+ torch & spandrel for `scunet`) works too.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")  # darktable-cli EXR develop

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
_LEGACY_SRC = os.path.expanduser(
    "~/Downloads/lkr vs wronski comparison/darktable_exported")
_STAGED_SRC = os.path.join(HERE, "regen")  # per-dataset staged/ subdirs live here
# Regenerated renders (compare/regen/<dataset>/staged) supersede the legacy
# exports when present; the legacy folder only has the owl dataset.
DEFAULT_SRC = _STAGED_SRC if os.path.isdir(_STAGED_SRC) else _LEGACY_SRC
DEFAULT_OUT = os.path.join(HERE, "img")
DEFAULT_MODEL = os.path.expanduser("~/Downloads/scunet_color_real_psnr.pth")

# Datasets: a burst + reference frame + crop fractions (x0,y0,x1,y1 of the
# full frame) + its staged-render filenames. Variants are
# (id, label, group, scale, PQ-P3 filename, sRGB _01 filename); staged
# renders live in regen/<dataset>/staged/.
def _variants_for(ref_base):
    return [
        ("reference", "Reference frame", "Single frame", 1,
         f"{ref_base}.tif", f"{ref_base}_01.tif"),
        ("spatial-nr23", "Spatial \u00b7 NR 23", "HDR+ spatial merge", 1,
         f"{ref_base}.NEF_merged_web spatial nr23.tif",
         f"{ref_base}.NEF_merged_web spatial nr23_01.tif"),
        ("frequency-nr23", "Frequency \u00b7 NR 23", "HDR+ frequency merge", 1,
         f"{ref_base}.NEF_merged_web frequency nr23.tif",
         f"{ref_base}.NEF_merged_web frequency nr23_01.tif"),
        ("sr2x-nr0", "Super-res 2\u00d7 (Wronski) \u00b7 NR 0",
         "Super-resolution / reconstruction 2\u00d7", 2,
         f"{ref_base}.NEF_superres2x nr0_web 1.tif",
         f"{ref_base}.NEF_superres2x nr0_web 1_01.tif"),
    ]


DATASETS = [
    {"id": "owl-10", "label": "Owl (10 frames \u00d7 ISO 25600)", "ref": "DSC_0331.NEF",
     "frames": [f"DSC_{i:04d}.NEF" for i in range(329, 339)],
     "crop": (0.322, 0.295, 0.563, 0.890), "variants": _variants_for("DSC_0331")},
    {"id": "owlet-10", "label": "Owlet (10 frames \u00d7 ISO 800)", "ref": "DSC_4551.NEF",
     "frames": [f"DSC_{i:04d}.NEF" for i in range(4546, 4556)],
     "crop": (0.4575, 0.314, 0.6675, 0.706), "variants": _variants_for("DSC_4551")},
    {"id": "owlet-79", "label": "Owlet (79 frames \u00d7 ISO 800)", "ref": "DSC_4551.NEF",
     "frames": [f"DSC_{i:04d}.NEF" for i in range(4521, 4600)],
     "crop": (0.4575, 0.314, 0.6675, 0.706), "variants": _variants_for("DSC_4551")},
]
# Flat view for scale lookup by variant id (ids repeat across datasets with
# the same scale).
VARIANTS = [v for ds in DATASETS for v in ds["variants"]]

# ---------------------------------------------------------------- colour math

def _rgb_to_xyz_matrix(primaries_xy, white_xy):
    xyz = np.empty((3, 3))
    for i, (x, y) in enumerate(primaries_xy):
        xyz[:, i] = [x / y, 1.0, (1 - x - y) / y]
    w = np.array([white_xy[0] / white_xy[1], 1.0,
                  (1 - white_xy[0] - white_xy[1]) / white_xy[1]])
    return xyz * np.linalg.solve(xyz, w)


_D65 = (0.3127, 0.3290)
_SRGB_TO_XYZ = _rgb_to_xyz_matrix(
    [(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)], _D65)
_P3_TO_XYZ = _rgb_to_xyz_matrix(
    [(0.680, 0.320), (0.265, 0.690), (0.150, 0.060)], _D65)
P3_TO_SRGB = np.linalg.inv(_SRGB_TO_XYZ) @ _P3_TO_XYZ


def pq_decode(code):
    """PQ code 0..1 -> linear, 1.0 = 10000 nits (darktable PQ-P3 export)."""
    c = np.clip(code.astype(np.float64), 0, 1)
    m1, m2 = 0.1593017578125, 78.84375
    c1, c2, c3 = 0.8359375, 18.8515625, 18.6875
    cp = np.power(c, 1.0 / m2)
    return np.power(np.maximum(cp - c1, 0.0) / (c2 - c3 * cp), 1.0 / m1)


def srgb_encode(linear):
    l = np.clip(linear, 0, None)
    return np.where(l <= 0.0031308, l * 12.92,
                    1.055 * np.power(l, 1 / 2.4) - 0.055)


def srgb_decode(code):
    c = np.clip(code, 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def icc_description(path):
    """Short human label for the embedded ICC profile (e.g. 'sRGB',
    'PQ P3 RGB'), or '' if none/unrecognised. The raw profile bytes are
    mostly binary tag data, so just look for the known description strings
    darktable writes."""
    try:
        with Image.open(path) as im:
            icc = im.info.get("icc_profile") or b""
    except Exception:
        return ""
    for needle in (b"PQ P3 RGB", b"Linear Rec2020 RGB", b"sRGB"):
        if needle in icc:
            return needle.decode()
    return f"ICC {len(icc)}B" if icc else ""


def load_tiff_uint16_rgb(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise RuntimeError(f"could not read {path}")
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(im[:, :, ::-1])  # BGR -> RGB


def tiff_to_srgb_float(path):
    """TIFF path -> (sRGB code float64 HxWx3 in [0,1], profile label).

    Sniffs the embedded ICC profile: PQ-P3 files are PQ-decoded and converted
    P3 -> sRGB; everything else is taken as sRGB codes.
    """
    desc = icc_description(path)
    u16 = load_tiff_uint16_rgb(path)
    if "PQ" in desc:
        lin_p3 = pq_decode(u16.astype(np.float64) / 65535.0)
        lin_srgb = lin_p3 @ P3_TO_SRGB.T
        return srgb_encode(np.clip(lin_srgb, 0, 1)), desc
    return u16.astype(np.float64) / 65535.0, (desc or "sRGB (assumed)")


def write_png16_rgb(path, rgb_float):
    u16 = np.round(np.clip(rgb_float, 0, 1) * 65535).astype(np.uint16)
    if not cv2.imwrite(path, np.ascontiguousarray(u16[:, :, ::-1])):
        raise RuntimeError(f"failed writing {path}")


def write_tiff16_rgb(path, rgb_float):
    u16 = np.round(np.clip(rgb_float, 0, 1) * 65535).astype(np.uint16)
    if not cv2.imwrite(path, np.ascontiguousarray(u16[:, :, ::-1])):
        raise RuntimeError(f"failed writing {path}")


def write_thumb(path, rgb_float, width=320):
    h, w = rgb_float.shape[:2]
    im8 = np.round(np.clip(rgb_float, 0, 1) * 255).astype(np.uint8)
    resample = getattr(Image, "Resampling", Image).LANCZOS
    Image.fromarray(im8).resize(
        (width, max(1, round(width * h / w))), resample).save(
            path, quality=88)


def pq_conversion_check(src, pq_name, srgb_name):
    """Median/p99 |converted PQ - _01 sRGB| in 16-bit codes (None if N/A)."""
    pq_p, srgb_p = os.path.join(src, pq_name), os.path.join(src, srgb_name)
    if not (os.path.exists(pq_p) and os.path.exists(srgb_p)):
        return None
    conv, _ = tiff_to_srgb_float(pq_p)
    ref, _ = tiff_to_srgb_float(srgb_p)
    if conv.shape != ref.shape:
        return None
    d = np.abs(conv - ref) * 65535
    return {"median_codes": round(float(np.median(d)), 2),
            "p99_codes": round(float(np.percentile(d, 99)), 1),
            "frac_gt_256": round(float(np.mean(d > 256)), 5)}


# ------------------------------------------------------------------- prepare

def load_manifest(out):
    p = os.path.join(out, "manifest.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {"scene": {"width": 845, "height": 642}, "variants": []}


def save_manifest(out, man):
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)


def variant_srgb_float(src, pq_name, srgb_name):
    """Preferred display source: the _01 sRGB export if present, else the PQ
    file converted. Returns (float, source filename, profile label)."""
    srgb_p = os.path.join(src, srgb_name)
    if os.path.exists(srgb_p):
        arr, prof = tiff_to_srgb_float(srgb_p)
        return arr, srgb_name, prof
    pq_p = os.path.join(src, pq_name)
    if not os.path.exists(pq_p):
        raise SystemExit(
            f"variant source not found in {src}: neither {srgb_name} nor "
            f"{pq_name} (run `regenerate` first, or point --src at the "
            "darktable exports)")
    arr, prof = tiff_to_srgb_float(pq_p)
    return arr, pq_name, prof


# ------------------------------------------------------- colour matching
# Every variant is matched (per-channel monotonic LUT in linear-light sRGB)
# to the spatial-nr23 anchor, estimated from corresponding pixels of the
# same scene, so the page compares detail/noise only. For most variants the
# LUT is near-identity; for sr2x it undoes its stacked darktable history
# (filmic x3 + exposure x5 in its sidecar XMP — see README). The anchor
# itself maps through the identity. Estimation bins by anchor value on
# 2x2-smoothed copies (avoids noise attenuation), excludes clipped pixels,
# and pins (0,0)/(1,1) endpoints.

ANCHOR_ID = "spatial-nr23"
_LUT_EDGES = np.array([0, .0005, .001, .002, .0035, .005, .0075, .01, .015,
                       .02, .03, .045, .065, .09, .12, .16, .21, .27, .34,
                       .42, .51, .61, .72, .84, 1.0001])
_anchor_cache = {}


def _down2(lin):
    h, w, _ = lin.shape
    lin = lin[:h // 2 * 2, :w // 2 * 2]
    return lin.reshape(lin.shape[0] // 2, 2, lin.shape[1] // 2, 2, 3).mean(axis=(1, 3))


def _anchor_linear(src, ds_id):
    key = (os.path.abspath(src), ds_id)
    if key not in _anchor_cache:
        ds = next(d for d in DATASETS if d["id"] == ds_id)
        _, _, _, _, pq_name, srgb_name = next(
            v for v in ds["variants"] if v[0] == ANCHOR_ID)
        codes, _, _ = variant_srgb_float(src, pq_name, srgb_name)
        _anchor_cache[key] = srgb_decode(codes)
    return _anchor_cache[key]


def _manifest_datasets(man):
    """Manifest datasets list (older flat manifests become the owl dataset)."""
    if man.get("datasets"):
        return man["datasets"]
    return [{"id": "owl-10", "label": "Owl (10 frames \\u00d7 ISO 25600)",
             "scene": man.get("scene", {}), "variants": man.get("variants", [])}]


def _dataset_src(src, ds_id):
    for cand in (os.path.join(src, ds_id, "staged"), os.path.join(src, ds_id)):
        if os.path.isdir(cand):
            return cand
    return src  # flat legacy layout (single dataset's files directly in src)


def _estimate_lut(s_aligned_lin, t_lin):
    """Per-channel (xs, ys) LUT nodes mapping source linear -> anchor linear."""
    s, t = _down2(s_aligned_lin), _down2(t_lin)
    nodes = []
    for c in range(3):
        sv, tv = s[:, :, c].ravel(), t[:, :, c].ravel()
        xs, ys = [0.0], [0.0]
        for i in range(len(_LUT_EDGES) - 1):
            m = (tv >= _LUT_EDGES[i]) & (tv < _LUT_EDGES[i + 1]) \
                & (sv < 0.998) & (tv < 0.998)
            if m.sum() >= 200:
                xs.append(float(np.median(sv[m])))
                ys.append(float(np.median(tv[m])))
        xs.append(1.0)
        ys.append(1.0)
        xs = np.maximum.accumulate(np.array(xs) + np.arange(len(xs)) * 1e-9)
        ys = np.maximum.accumulate(np.clip(np.array(ys), 0, 1))
        nodes.append((xs, ys))
    return nodes


def _apply_lut(lin, nodes):
    out = np.empty_like(lin)
    for c in range(3):
        xs, ys = nodes[c]
        out[:, :, c] = np.clip(np.interp(lin[:, :, c], xs, ys), 0, 1)
    return out


def _ratio_table(img_lin_aligned, anchor_lin):
    lum = anchor_lin.mean(axis=2)
    rows = []
    for lo, hi in [(0.005, 0.02), (0.02, 0.08), (0.08, 0.25), (0.25, 0.6), (0.6, 1.01)]:
        m = (lum >= lo) & (lum < hi)
        rows.append([round(float(np.median(
            img_lin_aligned[:, :, c][m] / np.maximum(anchor_lin[:, :, c][m], 1e-9))), 3)
            for c in range(3)] if m.sum() > 100 else None)
    return rows


def variant_matched_float(src, ds_id, vid, pq_name, srgb_name):
    """(matched sRGB codes, source filename, profile, match-info dict,
    unmatched sRGB codes). Colour-matched to the dataset anchor."""
    codes, fname, prof = variant_srgb_float(src, pq_name, srgb_name)
    anchor = _anchor_linear(src, ds_id)
    lin = srgb_decode(codes)
    scale = next(v[3] for v in VARIANTS if v[0] == vid)
    aligned = _down2(lin) if scale == 2 else lin
    nodes = _estimate_lut(aligned, anchor)
    matched_lin = _apply_lut(lin, nodes)
    matched = srgb_encode(np.clip(matched_lin, 0, 1))
    xsamp = np.linspace(0, 1, 1001)
    maxdev = [round(float(np.max(np.abs(
        np.interp(xsamp, nodes[c][0], nodes[c][1]) - xsamp))), 4) for c in range(3)]
    info = {
        "anchor": ANCHOR_ID,
        "max_deviation_linear": maxdev,
        "nodes": [[[round(float(x), 6) for x in nodes[c][0]],
                   [round(float(y), 6) for y in nodes[c][1]]] for c in range(3)],
        "ratio_to_anchor_before": _ratio_table(aligned, anchor),
        "ratio_to_anchor_after": _ratio_table(
            _apply_lut(aligned, nodes), anchor),
    }
    return matched, fname, prof, info, codes


def cmd_prepare(args):
    import shutil
    src, out = args.src, args.out
    os.makedirs(os.path.join(out, "thumb"), exist_ok=True)
    man = load_manifest(out)
    prev = {(ds["id"], v["id"]): v
            for ds in _manifest_datasets(man) for v in ds.get("variants", [])}
    prev_video = {ds["id"]: ds.get("video") for ds in _manifest_datasets(man)}
    datasets_out = []
    for ds in DATASETS:
        src_ds = _dataset_src(src, ds["id"])
        entries = []
        scene = None
        for vid, label, group, scale, pq_name, srgb_name in ds["variants"]:
            arr, fname, prof, match_info, unmatched = variant_matched_float(
                src_ds, ds["id"], vid, pq_name, srgb_name)
            h, w = arr.shape[:2]
            stem = f"{ds['id']}-{vid}"
            write_png16_rgb(os.path.join(out, f"{stem}.png"), arr)
            write_thumb(os.path.join(out, "thumb", f"{stem}.jpg"), arr)
            if max(match_info["max_deviation_linear"]) > 0.05:
                write_png16_rgb(os.path.join(out, f"{stem}-unmatched.png"), unmatched)
            check = pq_conversion_check(src_ds, pq_name, srgb_name)
            old = prev.get((ds["id"], vid), {})
            entry = {
                "id": vid, "label": label, "group": group, "scale": scale,
                "width": w, "height": h,
                "png": f"{stem}.png", "thumb": f"thumb/{stem}.jpg",
                "restormer_png": None, "restormer_tif": None,
                "restormer_stats": old.get("restormer_stats"),
                "source_file": fname, "source_profile": prof,
                "pq_check": check,
                "color_match": match_info,
            }
            # carry denoise outputs over under the new per-dataset names, but
            # only if they postdate the staged input (else they're stale —
            # e.g. restormer of the previous 9-frame owl merges)
            staged_path = os.path.join(src_ds, srgb_name)
            staged_mtime = os.path.getmtime(staged_path) if os.path.exists(staged_path) else 0
            for suf in ("png", "tif"):
                old_name = old.get(f"restormer_{suf}")
                old_path = os.path.join(out, old_name) if old_name else None
                if old_path and os.path.exists(old_path) \
                        and os.path.getmtime(old_path) >= staged_mtime:
                    new_name = f"{stem}-restormer.{suf}"
                    if os.path.abspath(old_path) != os.path.join(out, new_name):
                        shutil.copyfile(old_path, os.path.join(out, new_name))
                    entry[f"restormer_{suf}"] = new_name
                elif old_path and os.path.exists(old_path):
                    entry["restormer_stats"] = None
            entries.append(entry)
            if vid == "reference":
                scene = {"width": w, "height": h}
            print(f"[{ds['id']}] {vid:16s} {w}x{h} from {fname} [{prof}]"
                  + (f" PQ-conv median {check['median_codes']} codes"
                     if check else "")
                  + f" colour-match maxdev {match_info['max_deviation_linear']}")
        ds_out = {"id": ds["id"], "label": ds["label"],
                  "scene": scene, "variants": entries}
        # carry the input-frame video entry over (built by `video`)
        vid_info = prev_video.get(ds["id"])
        if vid_info and os.path.exists(os.path.join(out, vid_info.get("file", ""))):
            ds_out["video"] = vid_info
        datasets_out.append(ds_out)
    man["datasets"] = datasets_out
    man["scene"] = datasets_out[0]["scene"]
    man["variants"] = datasets_out[0]["variants"]
    save_manifest(out, man)
    print(f"wrote {sum(len(d['variants']) for d in datasets_out)} variants "
          f"in {len(datasets_out)} datasets + manifest to {out}")



# ------------------------------------------------------------------- denoise
# Additional neural denoise models: SCUNet (spandrel arch), NAFNet (spandrel
# arch, config inferred from the state dict), Restormer (vendored official
# arch in restormer_arch.py — the chaiNNer-bundled spandrel has no Restormer).
# All take sRGB float [0,1] RGB and return raw float (unclamped).

DENOISE_MODELS = ("restormer",)  # page default; --models can add scunet/nafnet
DEFAULT_NAFNET_MODEL = os.path.expanduser("~/Downloads/NAFNet-SIDD-width64.pth")
DEFAULT_RESTORMER_MODEL = os.path.expanduser("~/Downloads/real_denoising.pth")


def _unwrap_state_dict(sd):
    # Official checkpoints wrap the state dict under "params".
    if isinstance(sd, dict) and "params" in sd and isinstance(sd["params"], dict):
        return sd["params"]
    return sd


def load_denoise_model(model_id, model_path, device):
    import torch
    if not os.path.exists(model_path):
        raise SystemExit(
            f"{model_id} weights not found: {model_path} (see README for "
            "download sources)")
    sd = _unwrap_state_dict(torch.load(model_path, map_location="cpu"))
    if model_id == "scunet":
        from spandrel.architectures.SCUNet.arch.SCUNet import SCUNet
        model = SCUNet(in_nc=3, config=[4, 4, 4, 4, 4, 4, 4], dim=64,
                       drop_path_rate=0.0, input_resolution=256)
    elif model_id == "nafnet":
        from spandrel.architectures.NAFNet.arch.NAFNet_arch import NAFNet
        from spandrel.util import get_seq_len
        model = NAFNet(
            img_channel=3,
            width=sd["intro.weight"].shape[0],
            middle_blk_num=get_seq_len(sd, "middle_blks"),
            enc_blk_nums=[get_seq_len(sd, f"encoders.{i}")
                          for i in range(get_seq_len(sd, "encoders"))],
            dec_blk_nums=[get_seq_len(sd, f"decoders.{i}")
                          for i in range(get_seq_len(sd, "decoders"))],
        )
    elif model_id == "restormer":
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "restormer_arch", os.path.join(HERE, "restormer_arch.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model = mod.Restormer(
            inp_channels=3, out_channels=3, dim=48, num_blocks=[4, 6, 6, 8],
            num_refinement_blocks=4, heads=[1, 2, 4, 8],
            ffn_expansion_factor=2.66, bias=False, LayerNorm_type="BiasFree",
            dual_pixel_task=False)
    else:
        raise SystemExit(f"unknown denoise model {model_id!r}")
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def pick_device(want):
    import torch
    if want != "auto":
        return want
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def denoise_forward(model, arr_f64, device):
    """One forward pass, reflect-padded to a multiple of 64 (all three
    architectures downsample by 8 and want generous multiples)."""
    import torch
    h, w = arr_f64.shape[:2]
    ph, pw = (-h) % 64, (-w) % 64
    arr = np.pad(arr_f64, ((0, ph), (0, pw), (0, 0)), mode="reflect") \
        if (ph or pw) else arr_f64
    x = torch.from_numpy(np.ascontiguousarray(
        arr, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        y = model(x)
    out = y.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float64)
    return out[:h, :w]


def denoise_tiled(model, arr, device, core=512, ctx=64):
    """Tile with `core` px output tiles and `ctx` px of reflected context."""
    padded = np.pad(arr, ((ctx, ctx), (ctx, ctx), (0, 0)), mode="reflect")
    h, w = arr.shape[:2]
    out = np.empty_like(arr)
    for y0 in range(0, h, core):
        for x0 in range(0, w, core):
            y1, x1 = min(y0 + core, h), min(x0 + core, w)
            tile = padded[y0:y1 + 2 * ctx, x0:x1 + 2 * ctx]
            res = denoise_forward(model, tile, device)
            out[y0:y1, x0:x1] = res[ctx:ctx + (y1 - y0), ctx:ctx + (x1 - x0)]
    return out


def _output_sane(inp, out):
    """A denoiser must not shift global colour balance: per-channel code
    medians of the output stay within ~±20% of the input's. (Caught a real
    transient MPS divergence: Restormer whole-image on one frame returned
    R x0.4 / B x3.0 — a blue cast — under memory pressure.)"""
    if not np.isfinite(out).all():
        return False
    oc = np.clip(out, 0, 1)
    for c in range(3):
        mi = float(np.median(inp[:, :, c]))
        mo = float(np.median(oc[:, :, c]))
        if mi > 0.02 and not (0.8 < mo / mi < 1.25):
            return False
    return True


def denoise_image(model, arr, device, force_tiled=False):
    """Whole-image when modest, tiled for large frames (memory-safe).
    Restormer whole-image OOMs on MPS above ~2.5 MP, and failed attempts
    waste minutes on allocation churn — go straight to tiling past that
    (and for Restormer at any size: tiled is equally fast and stable)."""
    if not force_tiled and arr.shape[0] * arr.shape[1] <= 2_500_000:
        try:
            out = denoise_forward(model, arr, device)
            if _output_sane(arr, out):
                return out, "whole-image"
            print("  whole-image output implausible (median colour shift); tiling")
        except RuntimeError as e:
            print(f"  whole-image forward failed ({e}); tiling")
    out = denoise_tiled(model, arr, device)
    if not _output_sane(arr, out):
        raise RuntimeError("denoise output implausible even tiled "
                           "(median colour shift) — refusing to write it")
    return out, "tiled 512+64"


def guard_clipped_white(inp_srgb, out_srgb):
    """Suppress invented chroma where the input is clipped white.

    strength ramps 0 -> 1 as min(input channels) goes 0.96 -> 1.0. At full
    strength the pixel becomes neutral grey at its (output) luminance.
    Pixels with any genuinely coloured input (min channel well below 0.96,
    e.g. a yellow iris at ~0.2) get strength 0 and are untouched.
    Returns (guarded, n_touched, max_abs_change).
    """
    min_in = inp_srgb.min(axis=2)
    t = np.clip((min_in - 0.96) / 0.04, 0, 1)
    if not np.any(t > 0):
        return out_srgb, 0, 0.0
    lum = out_srgb.mean(axis=2, keepdims=True)
    guarded = out_srgb * (1 - t[:, :, None]) + lum * t[:, :, None]
    return guarded, int(np.count_nonzero(t > 0)), float(
        np.abs(guarded - out_srgb).max())


def yellow_stats(disp):
    r, g, b = disp[:, :, 0], disp[:, :, 1], disp[:, :, 2]
    yel = (r > 0.75) & (g > 0.65) & (b < 0.85 * np.minimum(r, g)) \
        & (np.minimum(r, g) - b > 0.10)
    return int(yel.sum())


def cmd_denoise(args, models):
    """Run each denoise model on the colour-matched variants (same loader as
    prepare), applying the clipped-white guard. Identical inputs (the three
    lkr2x NR variants within a dataset) are denoised once and copied."""
    import hashlib
    import torch
    device = pick_device(args.device)
    print(f"device: {device} (torch {torch.__version__})")
    paths = {"scunet": args.model, "nafnet": args.nafnet_model,
             "restormer": args.restormer_model}
    src, out = args.src, args.out
    os.makedirs(out, exist_ok=True)
    man = load_manifest(out)
    datasets_m = _manifest_datasets(man)
    by_key = {(ds["id"], v["id"]): v
              for ds in datasets_m for v in ds.get("variants", [])}
    only = set(args.only.split(",")) if args.only else None
    for model_id in models:
        model = load_denoise_model(model_id, paths[model_id], device)
        print(f"model {model_id}: {os.path.basename(paths[model_id])}", flush=True)
        cache = {}
        for ds in DATASETS:
            src_ds = _dataset_src(src, ds["id"])
            for vid, label, group, scale, pq_name, srgb_name in ds["variants"]:
                if only and vid not in only:
                    continue
                stem = f"{ds['id']}-{vid}"
                entry = by_key.setdefault(
                    (ds["id"], vid),
                    {"id": vid, "label": label, "group": group, "scale": scale})
                if getattr(args, "resume", False) and entry.get(f"{model_id}_stats") \
                        and os.path.exists(os.path.join(out, f"{stem}-{model_id}.png")):
                    print(f"[{ds['id']}] {vid:16s} {model_id:9s} skipped (--resume)", flush=True)
                    continue
                t0 = time.time()
                inp, fname, prof, match_info, _unmatched = variant_matched_float(
                    src_ds, ds["id"], vid, pq_name, srgb_name)
                key = hashlib.sha1(np.ascontiguousarray(inp).tobytes()).hexdigest()
                if key in cache:
                    guarded32, base_stats, first_vid = cache[key]
                    guarded = guarded32.astype(np.float64)
                    stats = {**base_stats, "seconds": 0.0, "deduped_from": first_vid}
                    how = base_stats["how"]
                else:
                    raw, how = denoise_image(model, inp, device,
                                             force_tiled=(model_id == "restormer"))
                    frac_over = [round(float(np.mean(raw[:, :, c] > 1)), 5) for c in range(3)]
                    frac_under = [round(float(np.mean(raw[:, :, c] < 0)), 5) for c in range(3)]
                    clamped = np.clip(raw, 0, 1)
                    yellow_before = yellow_stats(clamped)
                    guarded, touched, maxchg = guard_clipped_white(inp, clamped)
                    yellow_after = yellow_stats(guarded)
                    stats = {"model": model_id,
                             "model_file": os.path.basename(paths[model_id]),
                             "how": how, "device": device,
                             "seconds": round(time.time() - t0, 1),
                             "raw_frac_over_1": frac_over,
                             "raw_frac_under_0": frac_under,
                             "yellow_before_guard": yellow_before,
                             "yellow_after_guard": yellow_after,
                             "guard_pixels_touched": touched,
                             "guard_max_change": round(maxchg, 5)}
                    cache[key] = (guarded.astype(np.float32), stats, vid)
                write_png16_rgb(os.path.join(out, f"{stem}-{model_id}.png"), guarded)
                write_tiff16_rgb(os.path.join(out, f"{stem}-{model_id}.tif"), guarded)
                try:
                    torch.mps.empty_cache()
                except Exception:
                    pass
                entry.update({f"{model_id}_png": f"{stem}-{model_id}.png",
                              f"{model_id}_tif": f"{stem}-{model_id}.tif",
                              f"{model_id}_stats": stats,
                              "color_match": match_info})
                print(f"[{ds['id']}] {vid:16s} {model_id:9s} {inp.shape[1]}x{inp.shape[0]} {how} "
                      f"{stats['seconds']}s yellow {stats['yellow_before_guard']}->"
                      f"{stats['yellow_after_guard']} guard {stats['guard_pixels_touched']} px"
                      + (f" (deduped from {stats['deduped_from']})" if "deduped_from" in stats else ""),
                      flush=True)
                man["datasets"] = datasets_m
                save_manifest(out, man)
    man["datasets"] = datasets_m
    man["scene"] = datasets_m[0]["scene"]
    man["variants"] = datasets_m[0]["variants"]
    save_manifest(out, man)
    print("manifest updated:", os.path.join(out, "manifest.json"))


def cmd_scunet(args):
    """Backward-compatible alias: SCUNet only."""
    cmd_denoise(args, ["scunet"])



# -------------------------------------------------------------- regenerate

def _find_darktable_cli():
    import shutil
    p = shutil.which("darktable-cli") or \
        "/Applications/darktable.app/Contents/MacOS/darktable-cli"
    if not os.path.exists(p):
        raise SystemExit(f"darktable-cli not found (looked for {p})")
    return p


def _patched_template(template_path, fractions, dst_path):
    """Copy a template XMP with its crop module fractions replaced."""
    import re
    import struct
    s = open(template_path).read()
    hexnew = struct.pack("<6f", *fractions, 0.0, 0.0).hex()

    def repl(m):
        return re.sub(r'darktable:params="[^"]*"',
                      f'darktable:params="{hexnew}"', m.group(0))

    s2, n = re.subn(r'<rdf:li[^>]*darktable:operation="crop"[^>]*/>', repl, s)
    if n != 1:
        raise SystemExit(f"crop entry not found in template {template_path}")
    open(dst_path, "w").write(s2)
    return dst_path


# ------------------------------------------------- input-frame videos
# Each input NEF is developed full-frame through the clean Bayer template
# (no denoise). Its medoid alignment shift within the dataset crop — the
# geometric medoid (src/viz.js medoidShift) of per-tile phase-correlation
# shifts vs the reference frame, coarse-to-fine (whole-crop correlation,
# then tile medoid of the residual) on 4x-downscaled crops — gives the
# offset at which the crop window is extracted from that frame (integer
# px, real pixels only), holding the video steady. Residual medoid after
# alignment is recomputed and logged as a sanity check.

def _medoid_shift(shifts):
    """Geometric medoid of [dx, dy] samples (port of medoidShift in
    src/viz.js): the actual sample minimizing total Euclidean distance."""
    pts = {}
    for dx, dy in shifts:
        if not (np.isfinite(dx) and np.isfinite(dy)):
            continue
        e = pts.setdefault((dx, dy), [dx, dy, 0])
        e[2] += 1
    vals = list(pts.values())
    if not vals:
        return None
    best, best_sum = vals[0], float("inf")
    for cand in vals:
        s = 0.0
        for other in vals:
            s += other[2] * float(np.hypot(cand[0] - other[0], cand[1] - other[1]))
            if s >= best_sum:
                break
        if s < best_sum:
            best_sum, best = s, cand
    return (best[0], best[1])


def _tile_medoid_shift(ref_ds, frame_ds, tile=64):
    """Medoid tile shift (downscaled px) of frame_ds vs ref_ds plus counts.
    phaseCorrelate(ref, frame) returns the frame content's displacement
    vs the reference."""
    hann = cv2.createHanningWindow((tile, tile), cv2.CV_32F)
    shifts = []
    total = 0
    for y in range(0, ref_ds.shape[0] - tile + 1, tile):
        for x in range(0, ref_ds.shape[1] - tile + 1, tile):
            total += 1
            # NOTE: phaseCorrelate applies the window in-place — pass copies,
            # never views into ref_ds/frame_ds (that cumulatively Hann-tapers
            # the reference and destroys the estimates after ~30 frames)
            (dx, dy), resp = cv2.phaseCorrelate(
                ref_ds[y:y + tile, x:x + tile].copy(),
                frame_ds[y:y + tile, x:x + tile].copy(), hann)
            if resp >= 0.15 and abs(dx) <= 8 and abs(dy) <= 8:
                shifts.append((float(dx), float(dy)))
    return _medoid_shift(shifts), len(shifts), total


def _medoid_shift_ds(ref_ds, frame_ds):
    """Total displacement (DS-scale px) of frame_ds vs ref_ds, coarse-to-fine:
    whole-crop phase correlation at half resolution (captures the tens-of-px
    reframing in the owlet burst), then the tile medoid of the residual.
    Returns ((dx, dy), good_tiles, total_tiles)."""
    r2 = cv2.resize(ref_ds, (ref_ds.shape[1] // 2, ref_ds.shape[0] // 2),
                    interpolation=cv2.INTER_AREA)
    f2 = cv2.resize(frame_ds, (frame_ds.shape[1] // 2, frame_ds.shape[0] // 2),
                    interpolation=cv2.INTER_AREA)
    hann = cv2.createHanningWindow((r2.shape[1], r2.shape[0]), cv2.CV_32F)
    (cx, cy), _resp = cv2.phaseCorrelate(r2, f2, hann)
    lim_x, lim_y = min(64, r2.shape[1] // 4), min(64, r2.shape[0] // 4)
    if abs(cx) > lim_x or abs(cy) > lim_y:
        cx, cy = 0.0, 0.0
    coarse = (cx * 2, cy * 2)  # -> DS-scale px
    warped = cv2.warpAffine(
        frame_ds, np.float32([[1, 0, -coarse[0]], [0, 1, -coarse[1]]]),
        (frame_ds.shape[1], frame_ds.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    resid, ngood, ntot = _tile_medoid_shift(ref_ds, warped)
    if resid is None:
        resid = (0.0, 0.0)
    return (coarse[0] + resid[0], coarse[1] + resid[1]), ngood, ntot


def _develop_input_frame(dt, tmpl_path, nef_path, cache_path, cfgdir, cachedir):
    """darktable-develop one NEF to the cache EXR (skipped if present)."""
    import glob as _glob
    import shutil as _shutil
    import subprocess as _subprocess
    if os.path.exists(cache_path):
        return cache_path
    stem = os.path.splitext(os.path.basename(nef_path))[0]
    outdir = os.path.join(os.path.dirname(cache_path), stem + "_out")
    os.makedirs(outdir, exist_ok=True)
    for stale in _glob.glob(os.path.join(outdir, "*.exr")):
        os.remove(stale)
    _subprocess.run([dt, nef_path, tmpl_path, outdir, "--out-ext", "exr",
                     "--hq", "true", "--core", "--library", ":memory:",
                     "--configdir", cfgdir, "--cachedir", cachedir],
                    check=True, stdout=_subprocess.DEVNULL,
                    stderr=_subprocess.STDOUT)
    exrs = sorted(_glob.glob(os.path.join(outdir, "*.exr")))
    if len(exrs) != 1:
        raise SystemExit(f"{stem}: expected one EXR in {outdir}, got {exrs}")
    _shutil.move(exrs[0], cache_path)
    _shutil.rmtree(outdir, ignore_errors=True)
    return cache_path


def cmd_video(args):
    """Encode each dataset's input frames as a stabilized video."""
    import shutil
    import subprocess

    burst_dir = os.path.expanduser(args.burst_dir)
    workdir = args.workdir
    os.makedirs(workdir, exist_ok=True)
    dt = _find_darktable_cli()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg not found (brew install ffmpeg)")
    encoders = subprocess.run([ffmpeg, "-hide_banner", "-encoders"],
                              capture_output=True, text=True).stdout
    have_vt = "h264_videotoolbox" in encoders
    if args.video_encoder == "videotoolbox" and not have_vt:
        raise SystemExit("h264_videotoolbox not available in this ffmpeg")
    use_vt = have_vt and args.video_encoder in ("auto", "videotoolbox")
    enc_args = (["-c:v", "h264_videotoolbox", "-b:v", str(args.video_bitrate)]
                if use_vt else
                ["-c:v", "libx264", "-crf", str(args.video_crf), "-preset", "slow"])
    enc_label = (f"VideoToolbox {args.video_bitrate}" if use_vt
                 else f"libx264 CRF {args.video_crf}")
    cfgdir = os.path.join(workdir, "dtconfig")
    cachedir = os.path.join(workdir, "dtcache")
    os.makedirs(cfgdir, exist_ok=True)
    os.makedirs(cachedir, exist_ok=True)
    cache_root = os.path.join(workdir, "input_full_exr")
    os.makedirs(cache_root, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    DS = 4  # alignment estimation downscale

    def load_rgb(path):
        im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if im is None:
            raise SystemExit(f"cv2 could not read EXR {path}")
        return np.clip(im[:, :, ::-1].astype(np.float32), 0, 1)

    def gray_ds(rgb):
        g = rgb.mean(axis=2).astype(np.float32)
        return cv2.resize(g, (g.shape[1] // DS, g.shape[0] // DS),
                          interpolation=cv2.INTER_AREA)

    man = load_manifest(args.out)
    man_ds = {d["id"]: d for d in _manifest_datasets(man)}
    for ds in DATASETS:
        if args.datasets and ds["id"] not in args.datasets:
            continue
        names = ds["frames"]
        missing = [n for n in names
                   if not os.path.exists(os.path.join(burst_dir, n))]
        if missing:
            raise SystemExit(f"{ds['id']}: missing burst frames {missing[:5]} "
                             f"({len(missing)} of {len(names)}) in {burst_dir}")
        os.makedirs(os.path.join(workdir, ds["id"]), exist_ok=True)
        # develop FULL frames (crop fractions 0..1); the dataset crop window
        # is extracted per frame at a shifted offset below, so large
        # alignment shifts still sample real pixels (no border smear)
        tmpl = _patched_template(
            os.path.join(HERE, "templates", "bayer_clean.xmp"), (0.0, 0.0, 1.0, 1.0),
            os.path.join(workdir, ds["id"], "template_full.xmp"))
        x0, y0, x1, y1 = ds["crop"]
        sx, sy = round(x0 * 6064), round(y0 * 4040)
        cw, ch = round(x1 * 6064) - sx, round(y1 * 4040) - sy

        def exr_for(name):
            stem = os.path.splitext(name)[0]
            cache = os.path.join(cache_root, f"{stem}.exr")
            return _develop_input_frame(
                dt, tmpl, os.path.join(burst_dir, name), cache, cfgdir, cachedir)

        def crop_ds(name):
            full = load_rgb(exr_for(name))
            return gray_ds(full[sy:sy + ch, sx:sx + cw])

        ref_ds = crop_ds(ds["ref"])
        # pass 1: per-frame medoid displacement (full-res px) vs reference
        shifts = []
        for name in names:
            fd = crop_ds(name)
            m, ngood, ntot = _medoid_shift_ds(ref_ds, fd)
            warped = cv2.warpAffine(
                fd, np.float32([[1, 0, -m[0]], [0, 1, -m[1]]]),
                (fd.shape[1], fd.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            rm, _, _ = _tile_medoid_shift(ref_ds, warped)
            resid = float(np.hypot(rm[0], rm[1]) * DS) if rm else float("nan")
            full = (m[0] * DS, m[1] * DS)
            shifts.append(full)
            print(f"[{ds['id']}] {name}: medoid shift ({full[0]:+.2f}, {full[1]:+.2f}) "
                  f"full-res px, tiles {ngood}/{ntot}, residual {resid:.2f} px")
        # pass 2: extract the crop window at the shifted offset (integer px,
        # no resampling — preserves per-pixel noise) and pipe to ffmpeg
        ew, eh = cw // 2 * 2, ch // 2 * 2  # even dims for yuv420p
        applied = []
        out_mp4 = os.path.join(args.out, f"{ds['id']}-input.mp4")
        log_path = os.path.join(workdir, ds["id"], "ffmpeg-input.log")
        print(f"[{ds['id']}] encoding {len(names)} frames {ew}x{eh} "
              f"@ {args.video_fps} fps {enc_label} -> {out_mp4}")
        with open(log_path, "w") as log:
            proc = subprocess.Popen(
                [ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{ew}x{eh}", "-r", str(args.video_fps), "-i", "-",
                 "-an", *enc_args, "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", out_mp4],
                stdin=subprocess.PIPE, stdout=log, stderr=log)
            try:
                for name, (dx, dy) in zip(names, shifts):
                    rgb = load_rgb(exr_for(name))
                    ox = min(max(sx + round(dx), 0), rgb.shape[1] - cw)
                    oy = min(max(sy + round(dy), 0), rgb.shape[0] - ch)
                    applied.append([int(ox - sx), int(oy - sy)])
                    win = rgb[oy:oy + ch, ox:ox + cw]
                    frame = np.round(np.clip(win, 0, 1) * 255).astype(np.uint8)[:eh, :ew]
                    proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            finally:
                proc.stdin.close()
            rc = proc.wait()
        if rc != 0:
            raise SystemExit(f"[{ds['id']}] ffmpeg failed (rc {rc}); see {log_path}")
        size_mb = os.path.getsize(out_mp4) / 1e6
        print(f"[{ds['id']}] video {size_mb:.1f} MB")
        info = {
            "file": os.path.basename(out_mp4),
            "frames": len(names), "fps": args.video_fps,
            "encoder": "h264_videotoolbox" if use_vt else "libx264",
            "crf": None if use_vt else args.video_crf,
            "bitrate": str(args.video_bitrate) if use_vt else None,
            "width": ew, "height": eh, "reference": ds["ref"],
            "medoid_shift_px": [[round(dx, 2), round(dy, 2)] for dx, dy in shifts],
            "extract_offset_px": applied,
        }
        if ds["id"] in man_ds:
            man_ds[ds["id"]]["video"] = info
        else:
            print(f"[{ds['id']}] WARNING: no manifest entry, video info not recorded "
                  "(run prepare first)")
    save_manifest(args.out, man)
    print(f"video done (manifest updated in {args.out})")


def cmd_regenerate(args):
    """Re-merge every dataset's burst from scratch and re-develop everything
    through one clean darktable chain, then run prepare + denoise.

    Per dataset (see DATASETS): merges via the headless Chrome harness
    (compare/regen_merge.mjs using the app's mergeBurst/writeDNG): spatial
    NR23, frequency NR23, sr2x NR0, reference frame first. Develop:
    darktable-cli EXR export (float display-referred codes — the CLI's
    TIFF/PNG exports are 8-bit only) with the clean templates patched to the
    dataset's crop."""
    import glob
    import subprocess

    burst_dir = os.path.expanduser(args.burst_dir)
    workdir = args.workdir
    os.makedirs(workdir, exist_ok=True)
    dt = _find_darktable_cli()
    cfgdir = os.path.join(workdir, "dtconfig")
    cachedir = os.path.join(workdir, "dtcache")
    os.makedirs(cfgdir, exist_ok=True)
    os.makedirs(cachedir, exist_ok=True)
    specs = ["spatial:23", "frequency:23", "sr2:0"]
    expected = ["regen_spatial_nr23.dng", "regen_frequency_nr23.dng",
                "regen_sr2x_nr0.dng"]

    for ds in DATASETS:
        if args.datasets and ds["id"] not in args.datasets:
            continue
        names = ds["frames"]
        missing = [n for n in names
                   if not os.path.exists(os.path.join(burst_dir, n))]
        if missing:
            raise SystemExit(f"{ds['id']}: missing burst frames {missing[:5]} "
                             f"({len(missing)} of {len(names)}) in {burst_dir}")
        dngdir = os.path.join(workdir, ds["id"], "dng")
        staged = os.path.join(workdir, ds["id"], "staged")
        os.makedirs(dngdir, exist_ok=True)
        os.makedirs(staged, exist_ok=True)
        if not args.force_merges and all(
                os.path.exists(os.path.join(dngdir, f)) for f in expected):
            print(f"[{ds['id']}] merges already present in {dngdir} (skipping)")
        else:
            cmd = ["node", os.path.join(HERE, "regen_merge.mjs"),
                   "--dir", burst_dir, "--names", ",".join(names),
                   "--ref", ds["ref"], "--spec", ",".join(specs),
                   "--out", dngdir, "--tile", str(args.tile),
                   "--search", str(args.search)]
            print(f"[{ds['id']}] merging {len(names)} frames:", " ".join(cmd))
            subprocess.run(cmd, cwd=os.path.dirname(HERE), check=True)

        tmpl_b = _patched_template(
            os.path.join(HERE, "templates", "bayer_clean.xmp"), ds["crop"],
            os.path.join(workdir, ds["id"], "template_bayer.xmp"))
        tmpl_l = _patched_template(
            os.path.join(HERE, "templates", "linear_clean.xmp"), ds["crop"],
            os.path.join(workdir, ds["id"], "template_linear.xmp"))
        byv = {v[0]: v for v in ds["variants"]}
        jobs = [
            ("reference", os.path.join(burst_dir, ds["ref"]), tmpl_b,
             byv["reference"][5], 1),
            ("spatial-nr23", os.path.join(dngdir, "regen_spatial_nr23.dng"),
             tmpl_b, byv["spatial-nr23"][5], 1),
            ("frequency-nr23", os.path.join(dngdir, "regen_frequency_nr23.dng"),
             tmpl_b, byv["frequency-nr23"][5], 1),
            ("sr2x-nr0", os.path.join(dngdir, "regen_sr2x_nr0.dng"),
             tmpl_l, byv["sr2x-nr0"][5], 2),
        ]
        x0, y0, x1, y1 = ds["crop"]
        for label, inp, tmpl, staged_name, scale in jobs:
            if not os.path.exists(inp):
                raise SystemExit(f"missing input for {ds['id']}/{label}: {inp}")
            outdir = os.path.join(workdir, ds["id"], "exr", label)
            os.makedirs(outdir, exist_ok=True)
            for stale in glob.glob(os.path.join(outdir, "*.exr")):
                os.remove(stale)
            print(f"[{ds['id']}] developing {label}: {os.path.basename(inp)}")
            subprocess.run([dt, inp, tmpl, outdir, "--out-ext", "exr",
                            "--hq", "true", "--core", "--library", ":memory:",
                            "--configdir", cfgdir, "--cachedir", cachedir],
                           check=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.STDOUT)
            exrs = sorted(glob.glob(os.path.join(outdir, "*.exr")))
            if len(exrs) != 1:
                raise SystemExit(f"{label}: expected one EXR in {outdir}, got {exrs}")
            im = cv2.imread(exrs[0], cv2.IMREAD_UNCHANGED)
            if im is None:
                raise SystemExit(f"{label}: cv2 could not read {exrs[0]} "
                                 "(needs OPENCV_IO_ENABLE_OPENEXR=1, set at import)")
            rgb = np.clip(im[:, :, ::-1].astype(np.float64), 0, 1)
            exp_w = round((x1 - x0) * 6064 * scale)
            exp_h = round((y1 - y0) * 4040 * scale)
            if abs(rgb.shape[1] - exp_w) > 3 or abs(rgb.shape[0] - exp_h) > 3:
                raise SystemExit(
                    f"{label}: unexpected developed size {rgb.shape} "
                    f"(expected ~{exp_w}x{exp_h}; template crop mismatch?)")
            write_tiff16_rgb(os.path.join(staged, staged_name), rgb)
            print(f"  staged {staged_name} {rgb.shape[1]}x{rgb.shape[0]}")

    args.src = workdir
    cmd_prepare(args)
    if not args.skip_scunet:
        cmd_denoise(args, list(DENOISE_MODELS))
    print(f"regenerate done (workdir {workdir})")



def cmd_web(args):
    """Generate the lightweight deployable asset set in compare/web/
    (AVIF q72 mirrors of img/*.png + copied thumbs + manifest with .avif
    filenames). scripts/build.mjs copies this to dist/compare/img/ for
    GitHub Pages; the full-res 16-bit PNGs stay local-only."""
    try:
        import pillow_avif  # noqa: F401  (registers AVIF in PIL)
    except ImportError as e:
        raise SystemExit("pillow-avif not found: pip install pillow-avif "
                         "(the chaiNNer-bundled Python has it)") from e
    import shutil
    man = load_manifest(args.out)
    webdir = os.path.join(HERE, "web")
    os.makedirs(os.path.join(webdir, "thumb"), exist_ok=True)
    total = 0
    count = 0
    web_datasets = []
    for ds in _manifest_datasets(man):
        web_variants = []
        for v in ds.get("variants", []):
            nv = dict(v)
            for field in ("png", "scunet_png", "nafnet_png", "restormer_png"):
                src_name = v.get(field)
                if not src_name:
                    continue
                src = os.path.join(args.out, src_name)
                if not os.path.exists(src):
                    print(f"  skip {field} (missing {src})")
                    nv[field] = None
                    continue
                im = cv2.imread(src, cv2.IMREAD_UNCHANGED)
                if im is None:
                    raise SystemExit(f"could not read {src}")
                rgb = im[:, :, ::-1]
                arr8 = np.round(rgb.astype(np.float32) / 257).clip(0, 255).astype(np.uint8) \
                    if rgb.dtype == np.uint16 else rgb
                stem = src_name[:-4] if src_name.endswith(".png") else os.path.splitext(src_name)[0]
                dst_name = stem + ".avif"
                dst = os.path.join(webdir, dst_name)
                Image.fromarray(arr8).save(dst, quality=args.avif_quality, speed=4)
                total += os.path.getsize(dst)
                nv[field] = dst_name
            for f in ("scunet_tif", "nafnet_tif", "restormer_tif"):
                if f in nv:
                    nv[f] = None
            thumb_src = os.path.join(args.out, v.get("thumb") or "")
            if v.get("thumb") and os.path.exists(thumb_src):
                shutil.copyfile(thumb_src, os.path.join(webdir, v["thumb"]))
            web_variants.append(nv)
            count += 1
        nds = {**ds, "variants": web_variants}
        # input-frame video: copy as-is (already web-encoded H.264)
        vid_info = ds.get("video")
        if vid_info:
            vidsrc = os.path.join(args.out, vid_info.get("file", ""))
            if os.path.exists(vidsrc):
                shutil.copyfile(vidsrc, os.path.join(webdir, vid_info["file"]))
                print(f"  video {vid_info['file']} "
                      f"({os.path.getsize(vidsrc) / 1e6:.1f} MB) copied")
            else:
                print(f"  skip video (missing {vidsrc})")
                nds["video"] = None
        web_datasets.append(nds)
    webman = {**man, "datasets": web_datasets,
              "scene": web_datasets[0]["scene"], "variants": web_datasets[0]["variants"]}
    with open(os.path.join(webdir, "manifest.json"), "w") as f:
        json.dump(webman, f, indent=1)
    print(f"web assets: {count} variants, {total / 1e6:.1f} MB AVIF "
          f"(q{args.avif_quality}) in {webdir}")



def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["prepare", "scunet", "denoise", "all", "regenerate", "web", "video"])
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--only", default=None,
                    help="comma-separated variant ids (scunet only)")
    ap.add_argument("--burst-dir", default="~/Downloads")
    ap.add_argument("--datasets", default=None,
                    help="comma-separated dataset ids to regenerate "
                         "(owl-10,owlet-10,owlet-79; default all)")
    ap.add_argument("--video-fps", type=int, default=10)
    ap.add_argument("--video-crf", type=int, default=12,
                    help="H.264 CRF for input-frame videos (libx264 path; "
                         "lower = noisier/preserved)")
    ap.add_argument("--video-encoder", default="auto",
                    choices=["auto", "videotoolbox", "libx264"],
                    help="auto = VideoToolbox if ffmpeg offers it, else libx264")
    ap.add_argument("--video-bitrate", default="60M",
                    help="VideoToolbox target bitrate (e.g. 60M)")
    ap.add_argument("--tile", type=int, default=32)
    ap.add_argument("--search", type=int, default=64)
    ap.add_argument("--force-merges", action="store_true",
                    help="re-merge even if the DNGs already exist in the workdir")
    ap.add_argument("--workdir", default=os.path.join(HERE, "regen"))
    ap.add_argument("--skip-scunet", "--skip-denoise", dest="skip_scunet",
                    action="store_true")
    ap.add_argument("--models", default=None,
                    help="comma-separated denoise models "
                         "(scunet,nafnet,restormer); denoise/all default to restormer")
    ap.add_argument("--resume", action="store_true",
                    help="skip variant/model combos already present in the manifest")
    ap.add_argument("--avif-quality", type=int, default=72)
    ap.add_argument("--nafnet-model", default=DEFAULT_NAFNET_MODEL)
    ap.add_argument("--restormer-model", default=DEFAULT_RESTORMER_MODEL)
    args = ap.parse_args()
    args.datasets = {d.strip() for d in str(args.datasets).split(",") if d.strip()} \
        if args.datasets else None
    args.model_list = [m.strip() for m in str(args.models).split(",") if m.strip()] \
        if args.models else None
    if args.cmd == "web":
        cmd_web(args)
    if args.cmd == "regenerate":
        cmd_regenerate(args)
    if args.cmd == "video":
        cmd_video(args)
    if args.cmd in ("prepare", "all"):
        cmd_prepare(args)
    if args.cmd == "scunet":
        cmd_denoise(args, args.model_list or ["scunet"])
    elif args.cmd == "denoise":
        cmd_denoise(args, args.model_list or list(DENOISE_MODELS))
    elif args.cmd == "all":
        cmd_denoise(args, args.model_list or list(DENOISE_MODELS))


if __name__ == "__main__":
    main()
