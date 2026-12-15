#!/usr/bin/env python3
"""Prepare comparison-page assets and SCUNet-denoised variants.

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

  regenerate  Re-merge the burst from scratch (headless Chrome harness
           compare/regen_merge.mjs driving the app's own mergeBurst/writeDNG:
           spatial + frequency at --nr values, sr2x/lkr2x at NR 0/13/23
           (lkr NR-independent without the DCT prior), reference frame
           first), re-develop every DNG through one clean
           darktable chain (darktable-cli EXR export with templates/*.xmp),
           then run prepare + scunet on the staged renders.
           Workdir: compare/regen/.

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
_STAGED_SRC = os.path.join(HERE, "regen", "staged")
# Regenerated renders (compare/regen/staged) supersede the legacy exports
# when present; the legacy folder lacks the NR13/SR-NR variants.
DEFAULT_SRC = _STAGED_SRC if os.path.isdir(_STAGED_SRC) else _LEGACY_SRC
DEFAULT_OUT = os.path.join(HERE, "img")
DEFAULT_MODEL = os.path.expanduser("~/Downloads/scunet_color_real_psnr.pth")

# (id, label, group, scale, PQ-P3 filename, sRGB _01 filename)
VARIANTS = [
    ("reference", "Reference frame", "Single frame", 1,
     "DSC_0331.tif", "DSC_0331_01.tif"),
    ("spatial-nr0", "Spatial · NR 0", "HDR+ spatial merge", 1,
     "DSC_0331.NEF_merged_web spatial nr0.tif",
     "DSC_0331.NEF_merged_web spatial nr0_01.tif"),
    ("spatial-nr13", "Spatial · NR 13", "HDR+ spatial merge", 1,
     "DSC_0331.NEF_merged_web spatial nr13.tif",
     "DSC_0331.NEF_merged_web spatial nr13_01.tif"),
    ("spatial-nr23", "Spatial · NR 23", "HDR+ spatial merge", 1,
     "DSC_0331.NEF_merged_web spatial nr23.tif",
     "DSC_0331.NEF_merged_web spatial nr23_01.tif"),
    ("frequency-nr0", "Frequency · NR 0", "HDR+ frequency merge", 1,
     "DSC_0331.NEF_merged_web frequency nr0.tif",
     "DSC_0331.NEF_merged_web frequency nr0_01.tif"),
    ("frequency-nr13", "Frequency · NR 13", "HDR+ frequency merge", 1,
     "DSC_0331.NEF_merged_web frequency nr13.tif",
     "DSC_0331.NEF_merged_web frequency nr13_01.tif"),
    ("frequency-nr23", "Frequency · NR 23", "HDR+ frequency merge", 1,
     "DSC_0331.NEF_merged_web frequency nr23.tif",
     "DSC_0331.NEF_merged_web frequency nr23_01.tif"),
    # NOTE: lkr2x NR 0/13/23 are byte-identical without the DCT prior
    # (noiseReduction only scales the prior) — kept as separate variants
    # because they were requested; see README.
    ("lkr2x-nr0", "LK-Reloaded 2× · NR 0", "Super-resolution / reconstruction 2×", 2,
     "DSC_0331.NEF_lkreloaded2x nr0_web 1.tif",
     "DSC_0331.NEF_lkreloaded2x nr0_web 1_01.tif"),
    ("lkr2x-nr13", "LK-Reloaded 2× · NR 13", "Super-resolution / reconstruction 2×", 2,
     "DSC_0331.NEF_lkreloaded2x nr13_web 1.tif",
     "DSC_0331.NEF_lkreloaded2x nr13_web 1_01.tif"),
    ("lkr2x-nr23", "LK-Reloaded 2× · NR 23", "Super-resolution / reconstruction 2×", 2,
     "DSC_0331.NEF_lkreloaded2x nr23_web 1.tif",
     "DSC_0331.NEF_lkreloaded2x nr23_web 1_01.tif"),
    ("sr2x-nr0", "Super-res 2× (Wronski) · NR 0", "Super-resolution / reconstruction 2×", 2,
     "DSC_0331.NEF_superres2x nr0_web 1.tif",
     "DSC_0331.NEF_superres2x nr0_web 1_01.tif"),
    ("sr2x-nr13", "Super-res 2× (Wronski) · NR 13", "Super-resolution / reconstruction 2×", 2,
     "DSC_0331.NEF_superres2x nr13_web 1.tif",
     "DSC_0331.NEF_superres2x nr13_web 1_01.tif"),
    ("sr2x-nr23", "Super-res 2× (Wronski) · NR 23", "Super-resolution / reconstruction 2×", 2,
     "DSC_0331.NEF_superres2x nr23_web 1.tif",
     "DSC_0331.NEF_superres2x nr23_web 1_01.tif"),
]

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


def _anchor_linear(src):
    key = os.path.abspath(src)
    if key not in _anchor_cache:
        _, _, _, _, pq_name, srgb_name = next(
            v for v in VARIANTS if v[0] == ANCHOR_ID)
        codes, _, _ = variant_srgb_float(src, pq_name, srgb_name)
        _anchor_cache[key] = srgb_decode(codes)
    return _anchor_cache[key]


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


def variant_matched_float(src, vid, pq_name, srgb_name):
    """(matched sRGB codes, source filename, profile, match-info dict,
    unmatched sRGB codes). Colour-matched to the anchor (see above)."""
    codes, fname, prof = variant_srgb_float(src, pq_name, srgb_name)
    anchor = _anchor_linear(src)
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
    src, out = args.src, args.out
    os.makedirs(os.path.join(out, "thumb"), exist_ok=True)
    man = load_manifest(out)
    by_id = {v["id"]: v for v in man.get("variants", [])}
    for vid, label, group, scale, pq_name, srgb_name in VARIANTS:
        arr, fname, prof, match_info, unmatched = variant_matched_float(
            src, vid, pq_name, srgb_name)
        h, w = arr.shape[:2]
        write_png16_rgb(os.path.join(out, f"{vid}.png"), arr)
        write_thumb(os.path.join(out, "thumb", f"{vid}.jpg"), arr)
        if max(match_info["max_deviation_linear"]) > 0.05:
            # materially colour-corrected (sr2x): keep the as-exported
            # rendering alongside for audit (not referenced by the page)
            write_png16_rgb(os.path.join(out, f"{vid}-unmatched.png"), unmatched)
        check = pq_conversion_check(src, pq_name, srgb_name)
        entry = {
            "id": vid, "label": label, "group": group, "scale": scale,
            "width": w, "height": h,
            "png": f"{vid}.png", "thumb": f"thumb/{vid}.jpg",
            "scunet_png": by_id.get(vid, {}).get("scunet_png"),
            "scunet_tif": by_id.get(vid, {}).get("scunet_tif"),
            "scunet_stats": by_id.get(vid, {}).get("scunet_stats"),
            "nafnet_png": by_id.get(vid, {}).get("nafnet_png"),
            "nafnet_tif": by_id.get(vid, {}).get("nafnet_tif"),
            "nafnet_stats": by_id.get(vid, {}).get("nafnet_stats"),
            "restormer_png": by_id.get(vid, {}).get("restormer_png"),
            "restormer_tif": by_id.get(vid, {}).get("restormer_tif"),
            "restormer_stats": by_id.get(vid, {}).get("restormer_stats"),
            "source_file": fname, "source_profile": prof,
            "pq_check": check,
            "color_match": match_info,
        }
        by_id[vid] = entry
        print(f"{vid:16s} {w}x{h} from {fname} [{prof}]"
              + (f" PQ-conv median {check['median_codes']} codes"
                 if check else "")
              + f" colour-match maxdev {match_info['max_deviation_linear']}")
    # scene dims = the 1x variant dims
    ref = by_id["reference"]
    man["scene"] = {"width": ref["width"], "height": ref["height"]}
    # keep canonical variant order
    man["variants"] = [by_id[v[0]] for v in VARIANTS]
    save_manifest(out, man)
    print(f"wrote {len(man['variants'])} variants + manifest to {out}")


# ------------------------------------------------------------------- denoise
# Additional neural denoise models: SCUNet (spandrel arch), NAFNet (spandrel
# arch, config inferred from the state dict), Restormer (vendored official
# arch in restormer_arch.py — the chaiNNer-bundled spandrel has no Restormer).
# All take sRGB float [0,1] RGB and return raw float (unclamped).

DENOISE_MODELS = ("scunet", "nafnet", "restormer")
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


def denoise_image(model, arr, device):
    """Whole-image when modest, tiled for large frames (memory-safe)."""
    if arr.shape[0] * arr.shape[1] <= 6_000_000:
        try:
            return denoise_forward(model, arr, device), "whole-image"
        except RuntimeError as e:
            print(f"  whole-image forward failed ({e}); tiling")
    return denoise_tiled(model, arr, device), "tiled 512+64"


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
    lkr2x NR variants) are denoised once and copied (stats say so)."""
    import hashlib
    import torch
    device = pick_device(args.device)
    print(f"device: {device} (torch {torch.__version__})")
    paths = {"scunet": args.model, "nafnet": args.nafnet_model,
             "restormer": args.restormer_model}
    src, out = args.src, args.out
    os.makedirs(out, exist_ok=True)
    man = load_manifest(out)
    by_id = {v["id"]: v for v in man.get("variants", [])}
    only = set(args.only.split(",")) if args.only else None
    for model_id in models:
        model = load_denoise_model(model_id, paths[model_id], device)
        print(f"model {model_id}: {os.path.basename(paths[model_id])}", flush=True)
        cache = {}
        for vid, label, group, scale, pq_name, srgb_name in VARIANTS:
            if only and vid not in only:
                continue
            if getattr(args, "resume", False):
                prev = by_id.get(vid, {})
                if prev.get(f"{model_id}_stats") and os.path.exists(
                        os.path.join(out, f"{vid}-{model_id}.png")):
                    print(f"{vid:16s} {model_id:9s} skipped (--resume)", flush=True)
                    continue
            t0 = time.time()
            inp, fname, prof, match_info, _unmatched = variant_matched_float(
                src, vid, pq_name, srgb_name)
            key = hashlib.sha1(np.ascontiguousarray(inp).tobytes()).hexdigest()
            if key in cache:
                guarded32, base_stats, first_vid = cache[key]
                guarded = guarded32.astype(np.float64)
                stats = {**base_stats, "seconds": 0.0, "deduped_from": first_vid}
                how = base_stats["how"]
            else:
                raw, how = denoise_image(model, inp, device)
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
            write_png16_rgb(os.path.join(out, f"{vid}-{model_id}.png"), guarded)
            write_tiff16_rgb(os.path.join(out, f"{vid}-{model_id}.tif"), guarded)
            entry = by_id.setdefault(vid, {"id": vid, "label": label,
                                           "group": group, "scale": scale})
            entry.update({f"{model_id}_png": f"{vid}-{model_id}.png",
                          f"{model_id}_tif": f"{vid}-{model_id}.tif",
                          f"{model_id}_stats": stats,
                          "color_match": match_info})
            print(f"{vid:16s} {model_id:9s} {inp.shape[1]}x{inp.shape[0]} {how} "
                  f"{stats['seconds']}s yellow {stats['yellow_before_guard']}->"
                  f"{stats['yellow_after_guard']} guard {stats['guard_pixels_touched']} px"
                  + (f" (deduped from {stats['deduped_from']})" if "deduped_from" in stats else ""),
                  flush=True)
            # incremental manifest: a killed run keeps completed work resumable
            man["variants"] = [by_id.get(v[0], {"id": v[0]}) for v in VARIANTS]
            save_manifest(out, man)
    man["variants"] = [by_id.get(v[0], {"id": v[0]}) for v in VARIANTS]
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


def cmd_regenerate(args):
    """Re-merge the burst from scratch and re-develop everything through one
    clean darktable chain, then run prepare (+ scunet unless --skip-scunet).

    Merges (headless Chrome harness, compare/regen_merge.mjs, using the app's
    own mergeBurst/writeDNG): spatial & frequency at each --nr value, plus
    sr2x/lkr2x at NR 13 and 23 (unless --skip-sr-lkr).
    Develop: darktable-cli EXR export (float display-referred codes — the
    CLI's TIFF/PNG exports are 8-bit only) with templates/bayer_clean.xmp for
    Bayer DNGs + the reference NEF and templates/linear_clean.xmp for linear
    DNGs (both templates carry this scene's crop)."""
    import glob
    import subprocess

    burst_dir = os.path.expanduser(args.burst_dir)
    files = sorted(glob.glob(os.path.join(burst_dir, args.pattern)))
    names = [os.path.basename(p) for p in files]
    if args.reference not in names:
        raise SystemExit(f"reference {args.reference} not in burst {names}")
    workdir = args.workdir
    dngdir = os.path.join(workdir, "dng")
    staged = os.path.join(workdir, "staged")
    for d in (dngdir, staged):
        os.makedirs(d, exist_ok=True)
    by_id = {v[0]: v for v in VARIANTS}

    specs = [f"{algo}:{nr}" for algo in ("spatial", "frequency") for nr in args.nr_list]
    sr_nrs = [] if args.skip_sr_lkr else [0, 13, 23]
    for nr in sr_nrs:
        specs.append(f"sr2:{nr}")
        specs.append(f"lkr2:{nr}")
    def _expected_dng(tok):
        a, _, nr = tok.partition(":")
        a = {"sr2": "sr2x", "lkr2": "lkr2x"}.get(a, a)
        return f"regen_{a}_nr{nr or 13}.dng"
    expected = [_expected_dng(s) for s in specs]
    if not args.force_merges and all(
            os.path.exists(os.path.join(dngdir, f)) for f in expected):
        print(f"merges already present in {dngdir} (skipping; --force-merges to redo)")
    else:
        repo_root = os.path.dirname(HERE)
        cmd = ["node", os.path.join(HERE, "regen_merge.mjs"),
               "--dir", burst_dir, "--names", ",".join(names),
               "--ref", args.reference, "--spec", ",".join(specs),
               "--out", dngdir, "--tile", str(args.tile), "--search", str(args.search)]
        print("merging:", " ".join(cmd))
        subprocess.run(cmd, cwd=repo_root, check=True)

    # (label, input, template, staged _01 filename)
    jobs = [("reference", os.path.join(burst_dir, args.reference),
             os.path.join(HERE, "templates", "bayer_clean.xmp"),
             by_id["reference"][5])]
    for algo in ("spatial", "frequency"):
        for nr in args.nr_list:
            vid = f"{algo}-nr{nr}"
            jobs.append((vid, os.path.join(dngdir, f"regen_{algo}_nr{nr}.dng"),
                         os.path.join(HERE, "templates", "bayer_clean.xmp"),
                         by_id[vid][5]))
    linear_tmpl = os.path.join(HERE, "templates", "linear_clean.xmp")
    for nr in sr_nrs:
        jobs.append((f"sr2x-nr{nr}", os.path.join(dngdir, f"regen_sr2x_nr{nr}.dng"),
                     linear_tmpl, by_id[f"sr2x-nr{nr}"][5]))
        jobs.append((f"lkr2x-nr{nr}", os.path.join(dngdir, f"regen_lkr2x_nr{nr}.dng"),
                     linear_tmpl, by_id[f"lkr2x-nr{nr}"][5]))

    dt = _find_darktable_cli()
    cfgdir, cachedir = os.path.join(workdir, "dtconfig"), os.path.join(workdir, "dtcache")
    os.makedirs(cfgdir, exist_ok=True)
    os.makedirs(cachedir, exist_ok=True)
    for label, inp, tmpl, staged_name in jobs:
        if not os.path.exists(inp):
            raise SystemExit(f"missing input for {label}: {inp}")
        outdir = os.path.join(workdir, "exr", label)
        os.makedirs(outdir, exist_ok=True)
        for stale in glob.glob(os.path.join(outdir, "*.exr")):
            os.remove(stale)  # darktable would otherwise suffix-collide (_01)
        print(f"developing {label}: {os.path.basename(inp)} + {os.path.basename(tmpl)}")
        subprocess.run([dt, inp, tmpl, outdir, "--out-ext", "exr", "--hq", "true",
                        "--core", "--library", ":memory:",
                        "--configdir", cfgdir, "--cachedir", cachedir],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        exrs = sorted(glob.glob(os.path.join(outdir, "*.exr")))
        if len(exrs) != 1:
            raise SystemExit(f"{label}: expected one EXR in {outdir}, got {exrs}")
        im = cv2.imread(exrs[0], cv2.IMREAD_UNCHANGED)
        if im is None:
            raise SystemExit(f"{label}: cv2 could not read {exrs[0]} "
                             "(needs OPENCV_IO_ENABLE_OPENEXR=1, set at import)")
        rgb = np.clip(im[:, :, ::-1].astype(np.float64), 0, 1)
        # Templates crop to the whole-owl rect: ~1461x2403 @1x, ~2922x4806 @2x
        # (darktable rounds fraction*dimension per axis, ±1px at 2x).
        exp = (4806, 2922) if rgb.shape[1] > 2000 else (2403, 1461)
        if abs(rgb.shape[0] - exp[0]) > 2 or abs(rgb.shape[1] - exp[1]) > 2:
            raise SystemExit(f"{label}: unexpected developed size {rgb.shape} "
                             "(template crop mismatch?)")
        write_tiff16_rgb(os.path.join(staged, staged_name), rgb)
        print(f"  staged {staged_name} {rgb.shape[1]}x{rgb.shape[0]}")

    args.src = staged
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
    web_variants = []
    for v in man.get("variants", []):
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
    webman = {**man, "variants": web_variants}
    with open(os.path.join(webdir, "manifest.json"), "w") as f:
        json.dump(webman, f, indent=1)
    print(f"web assets: {len(web_variants)} variants, {total / 1e6:.1f} MB AVIF "
          f"(q{args.avif_quality}) in {webdir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["prepare", "scunet", "denoise", "all", "regenerate", "web"])
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--only", default=None,
                    help="comma-separated variant ids (scunet only)")
    ap.add_argument("--burst-dir", default="~/Downloads")
    ap.add_argument("--pattern", default="DSC_033*.NEF")
    ap.add_argument("--reference", default="DSC_0331.NEF")
    ap.add_argument("--nr", dest="nr", default="0,13,23",
                    help="comma-separated NR values to merge (regenerate)")
    ap.add_argument("--tile", type=int, default=32)
    ap.add_argument("--search", type=int, default=64)
    ap.add_argument("--skip-sr-lkr", action="store_true",
                    help="skip re-merging sr2x/lkr2x at NR 13/23")
    ap.add_argument("--force-merges", action="store_true",
                    help="re-merge even if the DNGs already exist in the workdir")
    ap.add_argument("--workdir", default=os.path.join(HERE, "regen"))
    ap.add_argument("--skip-scunet", "--skip-denoise", dest="skip_scunet",
                    action="store_true")
    ap.add_argument("--models", default=None,
                    help="comma-separated denoise models "
                         "(scunet,nafnet,restormer); denoise/all default to all")
    ap.add_argument("--resume", action="store_true",
                    help="skip variant/model combos already present in the manifest")
    ap.add_argument("--avif-quality", type=int, default=72)
    ap.add_argument("--nafnet-model", default=DEFAULT_NAFNET_MODEL)
    ap.add_argument("--restormer-model", default=DEFAULT_RESTORMER_MODEL)
    args = ap.parse_args()
    args.nr_list = [int(x) for x in str(args.nr).split(",") if x.strip() != ""]
    args.model_list = [m.strip() for m in str(args.models).split(",") if m.strip()] \
        if args.models else None
    if args.cmd == "web":
        cmd_web(args)
    if args.cmd == "regenerate":
        cmd_regenerate(args)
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
