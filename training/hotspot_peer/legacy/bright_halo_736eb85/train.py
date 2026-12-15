"""IR Hotspot panel classifier on frame-relative ("peer") input, with synthetic hotspots.

Holdout run:  python -m training.hotspot_peer.train
Final run:    python -m training.hotspot_peer.train --final-from outputs/training/<holdout run>

- Input: inference.detectors.peer_input (shared with inference): ironbow color -> palette index,
  then (x - panel p50) / frame median(p99 - p50).
- Split: official train_groups.csv; Val groups G01+G03 (hotspots) and G05+G10 (hotspot-free).
- Synthetic hotspots (train only): an official normal panel, from any Train group, becomes a positive
  with probability SYNTH_P, before any other augmentation. Two modes (--synth):
  parametric: a pattern (spot / cell / multi-cell / strip / edge, sized in cell units) with amplitude a * C
              (C = frame panel contrast);
  transplant: the excess-heat residual of a real Train hotspot (hot panel minus the median of the normal
              panels of its frame, on the panel's own short/long-side grid, in units of its frame C) is
              resampled onto the normal panel, randomly flipped, times C of the target frame x a scale.
  The 126 reviewed short-edge normal panels are never synthesised and can be sampled as hard negatives.
- Whole-frame augmentation: 50% color-like like a thermal camera (per-frame auto-range of the panel pixels
  onto the ironbow palette, gamma, JPEG, then palette inversion), otherwise mild level/contrast jitter;
  flips/rot90.
- Validation (four sets): real Val; the same rendered like Test color IR (COLOR_VAL settings); synthetic Val (fixed-seed
  hotspots on 5% of G05+G10 panels); and its color rendering. Best epoch: mean AP of the four.
  Threshold: the one maximising the mean F1 of the four sets.
- The previous recipe without synthesis (run ir_hotspot_peer_20261129_004425_local) is in commit ae942bf.
"""
import argparse, csv, glob, hashlib, json, math, os, random, time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from inference.detectors import peer_input as P
from training.hotspot_peer import bright_halo

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / 'aicup_data/9_16_train_set/train/IR'
GROUPS = ROOT / 'aicup_data/SolarDefectDataset_supplement/train_groups.csv'
WEIGHTS = ROOT / 'weights/base_models/yolo26l-cls.pt'
SHORT_EDGE_REVIEW = ROOT / 'outputs/training/ir_hotspot_cls_short_edge_20261126_171839_local/short_edge_review.json'
# Manual review: panels marked hotspot that the official labels keep normal (visible but weak: peer median 1.44 vs
# official hotspots 3.28). Used only as hard negatives (--v3-hard); the official labels stay the training target.
V3_CORRECTIONS = ROOT / 'review_tool/ir_hotspot_corrections_v3.json'
VAL_GROUPS = ('G01', 'G03', 'G05', 'G10')
SYNTH_VAL_GROUPS = ('G05', 'G10')
PEER_CENTER = 2.81  # kept in best_threshold.json for the detector; classifier weight is fixed to 1
REAL_POS_SHARE = .15
SYNTH_P = .2
SHORT_EDGE_WEIGHT = 5.
SYNTH_VAL_RATE = .05
CELLS = (6, 10)  # cells along the short and long panel side
SYNTH_TYPES = (('spot', .35), ('cell', .25), ('multi', .15), ('strip', .15), ('edge', .10))
SYNTH_AMPLITUDE = (3., 9.)  # in units of frame contrast C, log-uniform (1.5-9 was tried 2026-11-29: real Val regressed, see the Hotspot record)
GRAY_EXPERT_SPLIT = {'real_positive': .15, 'official_positive_view': .15, 'normal': .60,
                     'short_edge_normal': .03, 'other_hard_normal': .07}
OFFICIAL_VARIANT = {'panel_contrast_gain': ((.88, .95), (1.05, 1.14)), 'minimum_core_gain_x_C': .65,
                    'minimum_color_core_gain': 12., 'minimum_bright_region_iou': .65,
                    'normalized_core_contrast_ratio': (.8, 1.22), 'position_shift_probability': .70,
                    'position_shift_axis_fraction': (.025, .065), 'bright_region_area_ratio': (.75, 1.30),
                    'attempts': 3, 'color_source_attempts': 5}
SYNTH_GUARD = {'ironbow_delta': 16., 'halo_drop': 8., 'minimum_halo_to_core_area': .30, 'minimum_halo_sectors': 5,
               'peak_fraction': .55, 'minimum_panel_fraction': .006,
               'small_patch_fraction': .055, 'short_edge_depth': .16, 'short_edge_center': (.25, .75),
               'short_edge_heat_fraction': .75, 'local_contrast_radius_fraction': .12, 'attempts': 3}
# Weighted draw shares of the frozen 0.52475 final model, reconstructed from its training manifest.
REPLACEMENT = {'external_share': .2063190047, 'external_positive_share': .0580586728,
               'real_negative_mix': {'normal': .50, 'short_edge_normal': .20, 'other_hard_normal': .30},
               'background_median': (145., 201.), 'background_ceiling': 222,
               'background_texture_gain': (.55, 1.), 'edge_width': (.18, .32), 'edge_lift': (8., 22.),
               'pale_edge_median_min': 185., 'pale_edge_chance': .7, 'pale_edge_lift': (44., 54.),
               'pale_edge_width': (.23, .40), 'pale_edge_ceiling': 236,
               'dark_halo': {'share_of_replacement_positives': .35, 'radius_short_side': (.075, .165),
                             'min_radius_px': 4.7, 'aspect': (.72, 1.38), 'ring_width_radius': (.16, .28),
                             'ring_darkening': (22., 38.), 'core_peak': (251., 255.)}}
GRID = (36, 60)  # transplant residual grid along the short and long panel side (6 px per cell)
TRANSPLANT_SCALE = (1.5, 3.)  # log-uniform; transplant peer feature median 3.4 vs real Train hotspots 3.2
TRANSPLANT_MIN_PEAK = 1.5  # residuals whose hotspot peak is below 1.5 C are not used
SYNTH = {'p_normal_to_positive': SYNTH_P, 'real_positive_share': REAL_POS_SHARE, 'cells': CELLS,
         'types': dict(SYNTH_TYPES), 'amplitude_x_C': SYNTH_AMPLITUDE, 'edge_softness_cells': .15,
         'texture': 'x(0.85 + 0.3 * smoothed noise)', 'short_edge_hard_negative_weight': SHORT_EDGE_WEIGHT,
         'val_rate': SYNTH_VAL_RATE, 'val_groups': SYNTH_VAL_GROUPS}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frames():
    groups = {r['frame_id']: r['group'] for r in csv.DictReader(open(GROUPS, encoding='utf-8'))}
    review = json.loads(SHORT_EDGE_REVIEW.read_text(encoding='utf-8'))
    hard = {}
    for ref in review['train'] + review['val']:
        fid, index = ref.split(':')
        hard.setdefault(fid, set()).add(int(index))
    v3 = json.loads(V3_CORRECTIONS.read_text(encoding='utf-8'))['corrections']
    frames = []
    for f in sorted(glob.glob(str(TRAIN / 'label/*.json'))):
        j = json.load(open(f, encoding='utf-8'))
        shapes = [s for s in j['shapes'] if s['label'] in ('solar_panel', 'hotspot')]
        if len(shapes) != len(j['shapes']):
            raise ValueError(f'Unexpected IR label in {f}; short-edge indices would shift')
        stem = Path(f).stem
        gray = P.to_gray(Image.open(f.replace('label', 'image').replace('.json', '.jpg')))
        labels = np.array([s['label'] == 'hotspot' for s in shapes])
        is_hard = np.array([i in hard.get(stem, ()) for i in range(len(shapes))])
        if (labels & is_hard).any():
            raise ValueError(f'Short-edge review references a hotspot in {stem}')
        frames.append({'id': stem, 'path': f.replace('label', 'image').replace('.json', '.jpg'),
                       'group': groups[stem], 'gray': gray, 'polys': [s['points'] for s in shapes],
                       'labels': labels, 'hard': is_hard,
                       'v3': np.array([v3.get(stem, {}).get(str(i)) == 'hotspot' and not labels[i] for i in range(len(shapes))])})
    return frames


def external_gray(image):
    """Palette index for the external DJI frames: low-saturation gray is the camera's over-range (hotter than the
    palette's white end), so it becomes the hottest level instead of a nearest-color guess."""
    gray = P.to_gray(image)
    rgb = np.asarray(image.convert('RGB')).astype(np.int16)
    gray[(rgb.max(2) - rgb.min(2) < 25) & (rgb.max(2) > 60)] = 255
    return gray


def load_external(path):
    """External real color frames (training/hotspot_peer/external.py output): palette index gray, panels, module
    labels and an ignore mask; groups EXT (train) / EXT_VAL (validation)."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    frames = []
    for k, f in enumerate(data['frames']):
        n = len(f['polys'])
        frames.append({'id': f'ext{k}', 'path': str(ROOT / f['path']), 'group': 'EXT_VAL' if f['split'] == 'val' else 'EXT',
                       'gray': external_gray(Image.open(ROOT / f['path'])), 'polys': f['polys'],
                       'labels': np.array(f['labels'], bool), 'ignore': np.array(f['ignore'], bool),
                       'hard': np.zeros(n, bool), 'v3': np.zeros(n, bool), 'external': True})
    return frames


def _panel_frame(points):
    """minAreaRect corner and side vectors: e1 = short side (u), e2 = long side (v)."""
    box = cv2.boxPoints(cv2.minAreaRect(np.asarray(points, np.float32))).astype(np.float64)
    p0, e1, e2 = box[0], box[1] - box[0], box[3] - box[0]
    if np.linalg.norm(e1) > np.linalg.norm(e2):
        e1, e2 = e2, e1
    return p0, e1, e2


def _to_grid(gray, points):
    """Panel pixels resampled onto the GRID (u = short side, v = long side)."""
    p0, e1, e2 = _panel_frame(points)
    u = (np.arange(GRID[0]) + .5) / GRID[0]
    v = (np.arange(GRID[1]) + .5) / GRID[1]
    uu, vv = np.meshgrid(u, v, indexing='ij')
    xy = p0 + uu[..., None] * e1 + vv[..., None] * e2
    return cv2.remap(gray.astype(np.float32), xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def residual_bank(frames):
    """Excess-heat residuals of the real hotspots in `frames`, in units of each frame's panel contrast C."""
    bank = []
    for fr in frames:
        hot = np.flatnonzero(fr['labels'])
        if not len(hot):
            continue
        normal = [j for j in range(len(fr['labels'])) if not fr['labels'][j] and not fr['hard'][j]]
        c = P.FramePanels(fr['gray'], fr['polys']).stats()[2]
        if len(normal) < 3 or not c > 0:
            continue
        reference = np.median([_to_grid(fr['gray'], fr['polys'][j]) for j in normal], axis=0)
        for j in hot:
            res = cv2.GaussianBlur(_to_grid(fr['gray'], fr['polys'][j]) - reference, (0, 0), .7)
            res = hotspot_body(np.clip(res - np.median(res), 0, None) / c)
            if res is not None:
                bank.append({'group': fr['group'], 'residual': res.astype(np.float32)})
    return bank


def hotspot_body(res):
    """Keep only the hotspot itself: blobs >= 1 C that hold the peak or come close to it (>= 0.6 x peak),
    without thin lines along the panel (frame misalignment); everything else, i.e. panel texture, is zeroed."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((res >= 1.).astype(np.uint8), connectivity=8)
    blobs = []
    for k in range(1, n):
        w, h = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
        line = min(w, h) <= 2 and (h >= .5 * GRID[0] or w >= .5 * GRID[1])
        if not line:
            blobs.append((float(res[lab == k].max()), k))
    if not blobs or max(blobs)[0] < TRANSPLANT_MIN_PEAK:
        return None
    peak = max(blobs)[0]
    keep = np.isin(lab, [k for v, k in blobs if v >= .6 * peak]).astype(np.uint8)
    soft = cv2.GaussianBlur(cv2.dilate(keep, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.)
    return res * soft


def inject_transplant(gray, points, c, rng, bank):
    """Add one real hotspot residual (group-balanced draw) to the panel polygon of a uint8 gray frame."""
    xy = np.asarray(points, np.float64)
    p0, e1, e2 = _panel_frame(points)
    h, w = gray.shape
    x0, y0 = np.maximum(0, np.floor(xy.min(0)).astype(int))
    x1, y1 = np.minimum([w, h], np.ceil(xy.max(0)).astype(int) + 1)
    if np.linalg.norm(e1) < 4 or x1 <= x0 or y1 <= y0:
        return gray
    group = rng.choice(sorted({b['group'] for b in bank}))
    res = rng.choice([b['residual'] for b in bank if b['group'] == group])
    if rng.random() < .5:
        res = res[::-1]
    if rng.random() < .5:
        res = res[:, ::-1]
    ys, xs = np.mgrid[y0:y1, x0:x1]
    uv = np.stack([xs - p0[0], ys - p0[1]], -1) @ np.linalg.inv(np.stack([e1, e2], 1)).T
    amp = cv2.remap(np.ascontiguousarray(res), (uv[..., 1] * GRID[1] - .5).astype(np.float32),
                    (uv[..., 0] * GRID[0] - .5).astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0.)
    mask = np.zeros(amp.shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(xy - [x0, y0]).astype(np.int32)], 1)
    scale = math.exp(rng.uniform(*map(math.log, TRANSPLANT_SCALE)))
    out = gray.copy()
    region = out[y0:y1, x0:x1].astype(np.float32) + scale * c * amp * mask
    out[y0:y1, x0:x1] = np.clip(np.rint(region), 0, 255).astype(np.uint8)
    return out


def _soft_box(u, v, u0, u1, v0, v1, su, sv):
    def edge(x, a, b, s):
        return 1 / (1 + np.exp(-(x - a) / s)) / (1 + np.exp((x - b) / s))
    return edge(u, u0, u1, su) * edge(v, v0, v1, sv)


def inject_hotspot(gray, points, c, rng, types=SYNTH_TYPES, amplitude_range=SYNTH_AMPLITUDE):
    """Add one synthetic hotspot inside the panel polygon of a uint8 gray frame (returns a copy)."""
    xy = np.asarray(points, np.float64)
    box = cv2.boxPoints(cv2.minAreaRect(xy.astype(np.float32))).astype(np.float64)
    p0, e1, e2 = box[0], box[1] - box[0], box[3] - box[0]
    if np.linalg.norm(e1) > np.linalg.norm(e2):
        e1, e2 = e2, e1  # e1: short side (u), e2: long side (v)
    short, long = np.linalg.norm(e1), np.linalg.norm(e2)
    h, w = gray.shape
    x0, y0 = np.maximum(0, np.floor(xy.min(0)).astype(int))
    x1, y1 = np.minimum([w, h], np.ceil(xy.max(0)).astype(int) + 1)
    if short < 4 or x1 <= x0 or y1 <= y0:
        return gray
    ys, xs = np.mgrid[y0:y1, x0:x1]
    uv = np.stack([xs - p0[0], ys - p0[1]], -1) @ np.linalg.inv(np.stack([e1, e2], 1)).T
    u, v = uv[..., 0], uv[..., 1]
    cu, cv = 1 / CELLS[0], 1 / CELLS[1]
    su, sv = .15 * cu, .15 * cv
    cell_px = short / CELLS[0]
    kind = rng.choices([k for k, _ in types], [p for _, p in types])[0]

    def gaussian(u0, v0, radius):
        return np.exp(-(((u - u0) * short) ** 2 + ((v - v0) * long) ** 2) / (2 * radius ** 2))

    def cell(i, j):
        return _soft_box(u, v, i * cu, (i + 1) * cu, j * cv, (j + 1) * cv, su, sv)

    if kind == 'spot':
        amp_map = gaussian(rng.uniform(.1, .9), rng.uniform(.1, .9), rng.uniform(.3, .8) * cell_px)
    elif kind == 'cell':
        amp_map = cell(rng.randrange(CELLS[0]), rng.randrange(CELLS[1]))
    elif kind == 'multi':
        i, j = rng.randrange(CELLS[0]), rng.randrange(CELLS[1])
        chosen = {(i, j)}
        for _ in range(rng.randint(1, 3)):
            di, dj = rng.choice(((1, 0), (-1, 0), (0, 1), (0, -1)))
            i, j = min(max(i + di, 0), CELLS[0] - 1), min(max(j + dj, 0), CELLS[1] - 1)
            chosen.add((i, j))
        amp_map = np.max([cell(a, b) for a, b in chosen], axis=0)
    elif kind == 'strip':
        k = rng.randrange(3)
        amp_map = _soft_box(u, v, k / 3, (k + 1) / 3, 0., 1., su, sv)
    elif kind == 'inner_band':
        center, half_width = rng.uniform(.28, .72), rng.uniform(.07, .12)
        amp_map = _soft_box(u, v, center - half_width, center + half_width,
                            rng.uniform(.08, .18), 1. - rng.uniform(.08, .18), su, sv)
    else:  # edge / corner
        near = lambda: rng.choice((rng.uniform(.02, .08), rng.uniform(.92, .98)))
        u0, v0 = (near(), near()) if rng.random() < .5 else \
            ((near(), rng.uniform(.1, .9)) if rng.random() < .5 else (rng.uniform(.1, .9), near()))
        amp_map = gaussian(u0, v0, rng.uniform(.5, 1.2) * cell_px)
    noise = cv2.GaussianBlur(np.random.default_rng(rng.randrange(2**31)).random(amp_map.shape).astype(np.float32),
                             (0, 0), max(cell_px / 3, .5))
    noise = (noise - noise.min()) / max(float(noise.max() - noise.min()), 1e-6)
    amp_map = amp_map * (.85 + .3 * noise)
    mask = np.zeros(amp_map.shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(xy - [x0, y0]).astype(np.int32)], 1)
    amplitude = math.exp(rng.uniform(math.log(amplitude_range[0]), math.log(amplitude_range[1]))) * c
    out = gray.copy()
    region = out[y0:y1, x0:x1].astype(np.float32) + amplitude * amp_map * mask
    out[y0:y1, x0:x1] = np.clip(np.rint(region), 0, 255).astype(np.uint8)
    return out


# Color IR like a thermal camera: each frame's own panel-pixel range [p(lo), p(hi)] is mapped onto the palette.
# Checked 2026-11-29 against the Test color panels (palette index, panel interior): per-panel texture
# fine/mid/coarse 6.7/11.7/14.2 vs Test 6.5/11.5/14.8, and the hotspot signal survives (frame-relative heat AP on
# Val 0.745 vs 0.734 gray). The earlier fixed multi-scale gains (4.82, 4.81, 2.68, 1.64; center 160) gave 2.4x
# texture and saturated every Val hotspot panel (heat AP 0.013). Gamma darkens toward the Test color panel median
# (168 vs 196 at gamma 1).
COLOR_VAL = {'q_lo': 1., 'q_hi': 99.9, 'gamma': 1.5, 'jpeg': 85}


MODULE_AMPLITUDE = (.6, 3.)  # x C; Train normals' neighbour-relative warmth p90 is 0.73


def inject_module(gray, points, c, rng):
    """Uniform heating of the whole module or of one substring (a third across the short side): open circuit /
    bypass-diode failure. Amplitude log-uniform MODULE_AMPLITUDE x C, mild texture; returns a copy."""
    xy = np.asarray(points, np.float64)
    p0, e1, e2 = _panel_frame(points)
    h, w = gray.shape
    x0, y0 = np.maximum(0, np.floor(xy.min(0)).astype(int))
    x1, y1 = np.minimum([w, h], np.ceil(xy.max(0)).astype(int) + 1)
    if np.linalg.norm(e1) < 4 or x1 <= x0 or y1 <= y0:
        return gray
    ys, xs = np.mgrid[y0:y1, x0:x1]
    u = (np.stack([xs - p0[0], ys - p0[1]], -1) @ np.linalg.inv(np.stack([e1, e2], 1)).T)[..., 0]
    s = .15 / CELLS[0]
    if rng.random() < .5:
        area = np.ones(u.shape, np.float32)
    else:
        k = rng.randrange(3)
        area = 1 / (1 + np.exp(-(u - k / 3) / s)) / (1 + np.exp((u - (k + 1) / 3) / s))
    noise = cv2.GaussianBlur(np.random.default_rng(rng.randrange(2**31)).random(u.shape).astype(np.float32),
                             (0, 0), max(np.linalg.norm(e1) / CELLS[0] / 3, .5))
    noise = (noise - noise.min()) / max(float(noise.max() - noise.min()), 1e-6)
    mask = np.zeros(u.shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(xy - [x0, y0]).astype(np.int32)], 1)
    amplitude = math.exp(rng.uniform(math.log(MODULE_AMPLITUDE[0]), math.log(MODULE_AMPLITUDE[1]))) * c
    out = gray.copy()
    region = out[y0:y1, x0:x1].astype(np.float32) + amplitude * area * (.9 + .2 * noise) * mask
    out[y0:y1, x0:x1] = np.clip(np.rint(region), 0, 255).astype(np.uint8)
    return out


def panel_mask(shape, polys):
    mask = np.zeros(shape, np.uint8)
    for p in polys:
        cv2.fillPoly(mask, [np.rint(p).astype(np.int32)], 1)
    return mask


def render(gray, polys, gains, palette=True, jpeg=85, center=None):
    """Whole-frame multi-scale gain about the panel median (moved to `center`), optional ironbow + JPEG,
    then the inference-side gray conversion."""
    g = gray.astype(np.float32)
    mask = panel_mask(gray.shape, polys)
    m = float(np.median(g[mask > 0])) if mask.any() else 128.
    b1, b3, b8 = (cv2.GaussianBlur(g, (0, 0), s) for s in (1, 3, 8))
    fine, mid, coarse, level = gains
    v = (m if center is None else center) + level * (b8 - m) + coarse * (b3 - b8) + mid * (b1 - b3) + fine * (g - b1)
    v = np.rint(np.clip(v, 0, 255)).astype(np.uint8)
    v[gray < 3] = 0
    if palette:
        rgb = P.ironbow_lut()[v].astype(np.uint8)
        rgb[gray < 3] = 0
        if jpeg:
            rgb = cv2.imdecode(cv2.imencode('.jpg', rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1],
                               cv2.IMREAD_COLOR)[..., ::-1]
        return P.to_gray(Image.fromarray(np.ascontiguousarray(rgb)))
    if jpeg:
        v = cv2.imdecode(cv2.imencode('.jpg', v, [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1], cv2.IMREAD_GRAYSCALE)
    return v


def color_render(gray, polys, q_lo, q_hi, gamma, jpeg):
    """Auto-range the frame's panel pixels onto the ironbow palette (+ JPEG), then the inference gray conversion."""
    return ironbow_render(color_index(gray, polys, q_lo, q_hi, gamma), gray < 3, jpeg)


def color_index(gray, polys, q_lo, q_hi, gamma):
    g = gray.astype(np.float32)
    mask = panel_mask(gray.shape, polys) > 0
    lo, hi = np.percentile(g[mask], [q_lo, q_hi]) if mask.any() else (0., 255.)
    v = np.clip((g - lo) / max(hi - lo, 1.), 0, 1) ** gamma
    return np.rint(v * 255).astype(np.uint8)


def ironbow_rgb(index, background, jpeg):
    rgb = P.ironbow_lut()[index].astype(np.uint8)
    rgb[background] = 0
    if jpeg:
        rgb = cv2.imdecode(cv2.imencode('.jpg', rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1],
                           cv2.IMREAD_COLOR)[..., ::-1]
    return np.ascontiguousarray(rgb)


def ironbow_render(index, background, jpeg):
    return P.to_gray(Image.fromarray(ironbow_rgb(index, background, jpeg)))


def inject_dark_halo(region, mask, short_side, rng):
    """Draw a near-white core with a cooler halo on a valid interior of the Ironbow-index crop."""
    spec = REPLACEMENT['dark_halo']
    radius = max(spec['min_radius_px'], short_side * rng.uniform(*spec['radius_short_side']))
    aspect = rng.uniform(*spec['aspect'])
    ring_width = rng.uniform(*spec['ring_width_radius'])
    boundary = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    margin = radius * max(aspect, 1.) * (1.16 + ring_width)
    candidates = np.argwhere(boundary > margin)
    if not len(candidates):
        return False  # Small or clipped boards still get one of the established positive shapes.
    cy, cx = rng.choice(candidates)
    x_offset, y_offset = rng.uniform(-.3, .3), rng.uniform(-.3, .3)
    angle = rng.uniform(0., math.tau)
    cosine, sine = math.cos(angle), math.sin(angle)
    y, x = np.nonzero(mask)
    dx, dy = x - cx - x_offset, y - cy - y_offset
    u = (cosine * dx + sine * dy) / radius
    v = (cosine * dy - sine * dx) / (radius * aspect)
    distance, theta = np.hypot(u, v), np.arctan2(v, u)

    ring_center = 1. + rng.uniform(.03, .14) * np.cos(3. * theta + rng.uniform(0., math.tau))
    halo = np.exp(-.5 * ((distance - ring_center) / ring_width) ** 2)
    darkening = rng.uniform(*spec['ring_darkening']) * (1. + rng.uniform(.08, .38) *
                                                        np.cos(theta + rng.uniform(0., math.tau)))
    core = np.exp(-.5 * (np.maximum(distance - rng.uniform(.20, .30), 0.) / rng.uniform(.26, .36)) ** 3)
    values = region[mask].astype(np.float32)
    peak = rng.uniform(*spec['core_peak'])
    region[mask] = np.clip(np.rint(values + (peak - values) * core - darkening * halo), 0, 255).astype(np.uint8)
    return True


def dark_halo_view(gray, polys, panel, rng):
    """Render the user-reviewed dark-halo shape, with a visibility check after JPEG."""
    index = color_index(gray, polys, rng.uniform(.5, 2.), rng.uniform(99., 99.95), rng.uniform(1., 1.8))
    jpeg = rng.choice((0, 75, 85, 95))
    points = np.asarray(polys[panel], np.float64)
    x0, y0 = np.maximum(0, np.floor(points.min(0)).astype(int))
    x1, y1 = np.minimum(gray.shape[::-1], np.ceil(points.max(0)).astype(int) + 1)
    region = index[y0:y1, x0:x1]
    mask = panel_mask(region.shape, [points - [x0, y0]]).astype(bool)
    values = region[mask].astype(np.float32)
    median = rng.uniform(*REPLACEMENT['background_median'])
    warm = median + (values - np.median(values)) * rng.uniform(*REPLACEMENT['background_texture_gain'])
    ceiling = REPLACEMENT['background_ceiling']
    if rng.random() < .5:
        # A single smooth rise out to one edge, shared by both labels, never a local peak by itself.
        origin, short, long = _panel_frame(points)
        axis = rng.choice((short, long))
        y, x = np.nonzero(mask)
        t = ((x + x0 - origin[0]) * axis[0] + (y + y0 - origin[1]) * axis[1]) / (axis @ axis)
        if rng.random() < .5:
            t = 1. - t
        pale = median >= REPLACEMENT['pale_edge_median_min'] and rng.random() < REPLACEMENT['pale_edge_chance']
        width = rng.uniform(*REPLACEMENT['pale_edge_width' if pale else 'edge_width'])
        lift = rng.uniform(*REPLACEMENT['pale_edge_lift' if pale else 'edge_lift'])
        ceiling = REPLACEMENT['pale_edge_ceiling'] if pale else ceiling
        t = np.clip((t - (1. - width)) / width, 0., 1.)
        warm += lift * t ** 2 * (3. - 2. * t)
    region[mask] = np.clip(np.rint(warm), 0, ceiling).astype(np.uint8)
    reference = ironbow_render(index, gray < 3, jpeg)
    short_side = np.linalg.norm(_panel_frame(points)[1])
    for _ in range(SYNTH_GUARD['attempts']):
        candidate = index.copy()
        if not inject_dark_halo(candidate[y0:y1, x0:x1], mask & (gray[y0:y1, x0:x1] >= 3), short_side, rng):
            return None
        cooked = ironbow_render(candidate, gray < 3, jpeg)
        if visible_dark_halo(reference, cooked, points):
            return cooked
    return None


def augment(gray, polys, rng, color=True):
    if color == 'only' or (color and rng.random() < .5):
        return color_render(gray, polys, rng.uniform(.5, 2.), rng.uniform(99., 99.95), rng.uniform(1., 1.8),
                            rng.choice((0, 75, 85, 95)))
    if rng.random() < .5:
        return gray
    k = rng.uniform(.8, 1.25)
    return render(gray, polys, (k, k, k, rng.uniform(.8, 1.25)), palette=False, jpeg=0)


def visible_dark_halo(normal, positive, points):
    """Check the bright core and its darker ring on the decoded training view."""
    minimum_signal = SYNTH_GUARD['ironbow_delta']
    points = np.asarray(points, np.float64)
    x0, y0 = np.maximum(0, np.floor(points.min(0)).astype(int))
    x1, y1 = np.minimum(normal.shape[::-1], np.ceil(points.max(0)).astype(int) + 1)
    crop = positive[y0:y1, x0:x1].astype(np.int16)
    mask = panel_mask(crop.shape, [points - [x0, y0]]).astype(bool)
    if not mask.any():
        return False
    delta = crop - normal[y0:y1, x0:x1]
    peak = delta[mask].max()
    active = mask & (delta >= max(minimum_signal, SYNTH_GUARD['peak_fraction'] * peak))
    active_count = int(active.sum())
    if active_count < max(3, math.ceil(SYNTH_GUARD['minimum_panel_fraction'] * mask.sum())):
        return False
    core = np.median(crop[active])
    if core - np.median(crop[mask]) < minimum_signal:
        return False
    p0, short, long = _panel_frame(points)
    radius = max(3, min(12, round(SYNTH_GUARD['local_contrast_radius_fraction'] * np.linalg.norm(short))))
    active_u8 = active.astype(np.uint8)
    surrounding = (cv2.dilate(active_u8, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)) > 0) & mask & ~active
    dark_ring = surrounding & (delta <= -SYNTH_GUARD['halo_drop'])
    dark_count = np.count_nonzero(dark_ring)
    if (dark_count < max(3, math.ceil(SYNTH_GUARD['minimum_halo_to_core_area'] * active_count)) or
            core - np.median(crop[surrounding]) < minimum_signal):
        return False
    dy, dx = (np.argwhere(dark_ring) - np.argwhere(active).mean(axis=0)).T
    sectors = (np.floor(8 * np.arctan2(dy, dx) / math.tau).astype(int) % 8)
    if np.count_nonzero(np.bincount(sectors, minlength=8)) < SYNTH_GUARD['minimum_halo_sectors']:
        return False
    if active_count / mask.sum() >= SYNTH_GUARD['small_patch_fraction']:
        return True
    ys, xs = np.nonzero(active)
    uv = (np.stack((xs + x0, ys + y0), axis=1) - p0) @ np.linalg.inv(np.stack((short, long), axis=1)).T
    lo, hi = SYNTH_GUARD['short_edge_center']
    near_short_center = ((uv[:, 0] >= lo) & (uv[:, 0] <= hi) &
                         (np.minimum(uv[:, 1], 1. - uv[:, 1]) <= SYNTH_GUARD['short_edge_depth']))
    return bool(near_short_center.mean() < SYNTH_GUARD['short_edge_heat_fraction'])


def shift_official_panel(source, mask, points, rng, enabled=True):
    """Move heat inside a panel with a smooth warp that fixes all panel edges."""
    if not enabled:
        return source
    origin, short, long = _panel_frame(points)
    axes = np.stack((short, long), axis=1)
    if abs(np.linalg.det(axes)) < 1.:
        return source
    ys, xs = np.mgrid[:source.shape[0], :source.shape[1]]
    xy = np.stack((xs, ys), axis=-1)
    uv = (xy - origin) @ np.linalg.inv(axes).T
    offsets = np.array([rng.choice((-1., 1.)) * rng.uniform(*OFFICIAL_VARIANT['position_shift_axis_fraction'])
                        for _ in range(2)])
    inside = np.clip(uv, 0., 1.)
    mapped = xy - (4 * inside * (1 - inside) * offsets) @ axes.T
    mx, my = (mapped[..., i].astype(np.float32) for i in (0, 1))
    valid = cv2.remap(mask.astype(np.float32), mx, my, cv2.INTER_LINEAR) >= .999
    shifted = cv2.remap(source, mx, my, cv2.INTER_LINEAR)
    return np.where(valid & mask, shifted, source)


def official_positive_view(gray, polys, panel, rng, color):
    """Vary a labeled hotspot without changing its original morphology or thermal class."""
    points = np.asarray(polys[panel], np.float64)
    x0, y0 = np.maximum(0, np.floor(points.min(0)).astype(int))
    x1, y1 = np.minimum(gray.shape[::-1], np.ceil(points.max(0)).astype(int) + 1)
    source = gray[y0:y1, x0:x1].astype(np.float32)
    mask = panel_mask(source.shape, [points - [x0, y0]]).astype(bool)
    if not mask.any():
        return gray
    median, upper = np.percentile(source[mask], [50, 99])
    c = P.FramePanels(gray, polys).stats()[2]
    cutoff = median + .65 * (upper - median)
    original_high = mask & (source >= cutoff)
    original_contrast = (np.median(source[original_high]) - median) / c
    if original_contrast <= 0.:
        return gray
    use_color = color == 'only' or (color and rng.random() < .5)
    limit = OFFICIAL_VARIANT['minimum_color_core_gain'] if use_color else max(2., OFFICIAL_VARIANT['minimum_core_gain_x_C'] * c)
    low, high_ratio = OFFICIAL_VARIANT['normalized_core_contrast_ratio']
    min_area, max_area = OFFICIAL_VARIANT['bright_region_area_ratio']
    want_shift = rng.random() < OFFICIAL_VARIANT['position_shift_probability']
    for attempt in range(OFFICIAL_VARIANT['attempts']):
        final_attempt = attempt + 1 == OFFICIAL_VARIANT['attempts']
        shifted = shift_official_panel(source, mask, points - [x0, y0], rng, enabled=want_shift and not final_attempt)
        high = mask & (shifted >= cutoff)
        if not min_area <= np.count_nonzero(high) / np.count_nonzero(original_high) <= max_area:
            continue
        image = gray.copy()
        gain = rng.uniform(*rng.choice(OFFICIAL_VARIANT['panel_contrast_gain']))
        adjusted = np.clip(np.rint(median + gain * (shifted - median)), 0, 255).astype(np.uint8)
        image[y0:y1, x0:x1][mask] = adjusted[mask]
        if use_color:
            augmented = (color_render(image, polys, .75, 99.95, 1.2, rng.choice((0, 95))) if attempt
                         else augment(image, polys, rng, color='only'))
        else:
            augmented = image
        panel = augmented[y0:y1, x0:x1]
        new_median, new_upper = np.percentile(panel[mask], [50, 99])
        new_high = mask & (panel >= new_median + .65 * (new_upper - new_median))
        overlap = np.count_nonzero(high & new_high) / np.count_nonzero(high | new_high)
        contrast = np.median(panel[high]) - new_median
        if overlap < OFFICIAL_VARIANT['minimum_bright_region_iou'] or contrast < limit or np.array_equal(panel, source):
            continue
        view_c = P.FramePanels(augmented, polys).stats()[2]
        if low <= contrast / (view_c * original_contrast) <= high_ratio:
            return augmented
    return gray


class TrainSet(torch.utils.data.Dataset):
    """Reads the frame, optionally synthesises a hotspot on the sampled normal panel, augments the
    whole frame, then builds the peer input for that panel."""

    def __init__(self, frames, seed, bank=None, synth=True, color=True, replace_external=False, gray_expert=False,
                 replace_with_bright_halos=False):
        self.frames = [{**{k: f[k] for k in ('path', 'polys', 'labels', 'hard', 'v3', 'group')},
                        **({'external': True} if f.get('external') else {})} for f in frames]
        self.bank = bank  # transplant mode when set
        self.synth = synth
        self.synth_p = SYNTH_P
        self.color = color  # False: gray expert, no color rendering
        self.gray_expert = gray_expert
        self.replace_external = replace_external
        self.replace_with_bright_halos = replace_with_bright_halos
        self.module_p = 0.  # share of synthetic positives that are module / substring heating
        self.neighbour = False  # v3 input: neighbour-relative second channel
        self.index = [(fi, pj) for fi, f in enumerate(frames) for pj, it in enumerate(f['panels'].items)
                      if it is not None and not (f.get('ignore') is not None and f['ignore'][pj])]
        self.official_positive_indices = [i for i, (fi, pj) in enumerate(self.index) if frames[fi]['labels'][pj]] \
            if replace_external or gray_expert else []
        self.replacements = [i for i, (fi, pj) in enumerate(self.index)
                             if not any(frames[fi][key][pj] for key in ('labels', 'hard', 'v3'))
                             and np.linalg.norm(_panel_frame(frames[fi]['polys'][pj])[1]) >=
                             (bright_halo.SPEC['minimum_panel_short'] if replace_with_bright_halos else 4.)
                             and frames[fi]['panels'].items[pj]['pixels'].size >= P.MIN_PIXELS] \
            if replace_external else self.official_positive_indices
        if replace_external:
            self.official_positive_groups = {}
            for i in self.official_positive_indices:
                group = frames[self.index[i][0]]['group']
                self.official_positive_groups.setdefault(group, []).append(i)
            self.official_positive_weights = [math.sqrt(len(items)) for items in self.official_positive_groups.values()]
        self.official_color_normals = [i for i, (fi, pj) in enumerate(self.index) if not frames[fi]['labels'][pj]] \
            if replace_external else []
        self.seed = seed

    def __len__(self):
        return len(self.index) + len(self.replacements) + len(self.official_color_normals)

    def _draw_official_positive_view(self, rng, color):
        members = rng.choices(list(self.official_positive_groups.values()), weights=self.official_positive_weights)[0]
        if self.replace_with_bright_halos:
            fi, panel = self.index[rng.choice(members)]
            fr = self.frames[fi]
            gray = cv2.imread(fr['path'], cv2.IMREAD_GRAYSCALE)
            return gray, augment(gray, fr['polys'], rng, color='only'), fr['polys'], panel, 1
        use_color = color == 'only' or (color and rng.random() < .5)
        attempts = OFFICIAL_VARIANT['color_source_attempts'] if use_color else 1
        for _ in range(attempts):
            fi, panel = self.index[rng.choice(members)]
            fr = self.frames[fi]
            gray = cv2.imread(fr['path'], cv2.IMREAD_GRAYSCALE)
            view = official_positive_view(gray, fr['polys'], panel, rng, color='only' if use_color else False)
            if view is not gray:
                break
        return gray, view, fr['polys'], panel, 1

    def sample(self, i, rng):
        extra = i - len(self.index)
        official_color = extra >= len(self.replacements)
        if official_color:
            i = self.official_color_normals[extra - len(self.replacements)]
        elif extra >= 0:
            i = self.replacements[extra]
        fi, pj = self.index[i]
        fr = self.frames[fi]
        label = int(fr['labels'][pj])
        if fr.get('external'):  # real color frame: already the Test-like input, no synthesis or color rendering
            gray = external_gray(Image.open(fr['path']))  # re-read: workers do not carry the frames
            return gray, gray, fr['polys'], pj, int(fr['labels'][pj])
        gray = cv2.imread(fr['path'], cv2.IMREAD_GRAYSCALE)
        if official_color:
            if (self.replace_with_bright_halos and not (fr['hard'][pj] or fr['v3'][pj])
                    and rng.random() < bright_halo.PALE_NORMAL_RATE):
                view = bright_halo.render(gray, fr['polys'], pj, rng, normal_only=True, panel_frame=_panel_frame,
                                          panel_mask=panel_mask, color_index=color_index, ironbow_rgb=ironbow_rgb)
                if view is not None:
                    return gray, view, fr['polys'], pj, 0
            return gray, augment(gray, fr['polys'], rng, color='only'), fr['polys'], pj, 0
        if extra >= 0 and self.gray_expert:
            view = official_positive_view(gray, fr['polys'], pj, rng, color=False)
            return gray, view, fr['polys'], pj, 1
        if extra >= 0:
            if self.replace_with_bright_halos:
                if rng.random() < bright_halo.DRAW_SHARE / REPLACEMENT['external_positive_share']:
                    for attempt in range(bright_halo.ATTEMPTS):
                        if attempt:
                            fi, pj = self.index[rng.choice(self.replacements)]
                            fr = self.frames[fi]
                            gray = cv2.imread(fr['path'], cv2.IMREAD_GRAYSCALE)
                        view = bright_halo.render(gray, fr['polys'], pj, rng, normal_only=False, panel_frame=_panel_frame,
                                                  panel_mask=panel_mask, color_index=color_index, ironbow_rgb=ironbow_rgb)
                        if view is not None:
                            return gray, view, fr['polys'], pj, 1
                return self._draw_official_positive_view(rng, color='only')
            if rng.random() < REPLACEMENT['dark_halo']['share_of_replacement_positives']:
                view = dark_halo_view(gray, fr['polys'], pj, rng)
                if view is not None:
                    return gray, view, fr['polys'], pj, 1
            return self._draw_official_positive_view(rng, color='only')
        eligible = self.synth and not label and not fr['hard'][pj] and not fr['v3'][pj]
        if eligible and rng.random() < self.synth_p:
            if self.replace_external and not self.replace_with_bright_halos:
                return self._draw_official_positive_view(rng, color=True)
            c = P.FramePanels(gray, fr['polys']).stats()[2]
            gray = (inject_transplant(gray, fr['polys'][pj], c, rng, self.bank) if self.bank
                    else inject_module(gray, fr['polys'][pj], c, rng) if rng.random() < self.module_p
                    else inject_hotspot(gray, fr['polys'][pj], c, rng))
            label = 1
        augmented = augment(gray, fr['polys'], rng, color=self.color)
        return gray, augmented, fr['polys'], pj, label

    def __getitem__(self, i):
        rng = random.Random(hash((self.seed, i, time.perf_counter_ns(), os.getpid())))
        gray, augmented, polys, pj, label = self.sample(i, rng)
        panels = P.FramePanels(augmented, polys)
        if panels.items[pj] is None:
            panels = P.FramePanels(gray, polys)
        p50, _, c = panels.stats()
        t = panels.tensor(pj, p50, c, ref=panels.neighbour_ref(p50) if self.neighbour else None)
        if rng.random() < .5:
            t = t[:, :, ::-1]
        if rng.random() < .5:
            t = t[:, ::-1, :]
        t = np.rot90(t, rng.randrange(4), axes=(1, 2))
        return torch.from_numpy(np.ascontiguousarray(t)), label


def sample_weights(frames, index, short_edge_weight=SHORT_EDGE_WEIGHT, pos_share=REAL_POS_SHARE, v3_weight=1., external_weight=1.):
    """Real positives pos_share of draws; within each class 1/sqrt(group count); short-edge panels x weight."""
    pos_g, all_g = {}, {}
    for fi, pj in index:
        g = frames[fi]['group']
        all_g[g] = all_g.get(g, 0) + 1
        if frames[fi]['labels'][pj]:
            pos_g[g] = pos_g.get(g, 0) + 1
    pos = np.array([bool(frames[fi]['labels'][pj]) for fi, pj in index])
    w = np.array([1 / math.sqrt(pos_g[frames[fi]['group']]) if pos[k] else
                  (short_edge_weight if frames[fi]['hard'][pj] else v3_weight if frames[fi]['v3'][pj] else 1.)
                  / math.sqrt(all_g[frames[fi]['group']])
                  for k, (fi, pj) in enumerate(index)])
    w[np.array([frames[fi].get('external', False) for fi, _ in index])] *= external_weight
    w[pos] *= pos_share / w[pos].sum()
    w[~pos] *= (1 - pos_share) / w[~pos].sum()
    return w


def normal_partitions(frames, index):
    labels = np.array([frames[fi]['labels'][pj] for fi, pj in index], bool)
    short = np.array([frames[fi]['hard'][pj] for fi, pj in index], bool) & ~labels
    v3 = np.array([frames[fi]['v3'][pj] for fi, pj in index], bool) & ~(labels | short)
    return {'normal': ~(labels | short | v3), 'short_edge_normal': short, 'other_hard_normal': v3}


def allocate_normals(weights, partitions, shares):
    for name, fraction in shares.items():
        subset = partitions[name]
        total = weights[subset].sum()
        if total <= 0:
            raise ValueError(f'No eligible {name} panels')
        weights[subset] *= fraction / total


def replace_external_weights(frames, ds, args):
    share = REPLACEMENT['external_share']
    remaining = 1. - share
    real_positive = REAL_POS_SHARE - REPLACEMENT['external_positive_share']
    base = remaining * sample_weights(frames, ds.index, args.short_edge_weight, real_positive / remaining, args.v3_hard)
    added = base[ds.replacements]
    if not len(added) or added.sum() <= 0:
        raise ValueError('No eligible official normal panels for external replacement')
    positive_share = REPLACEMENT['external_positive_share']
    normal_indices = ds.official_color_normals
    original_negatives = base[normal_indices]
    if ds.replace_with_bright_halos:
        original_negatives /= original_negatives.sum()
    else:
        partitions = normal_partitions(frames, [ds.index[i] for i in normal_indices])
        allocate_normals(original_negatives, partitions, REPLACEMENT['real_negative_mix'])
    return np.concatenate((base, positive_share * added / added.sum(), (share - positive_share) * original_negatives))


def gray_expert_weights(frames, ds):
    base = sample_weights(frames, ds.index, 1., GRAY_EXPERT_SPLIT['real_positive'])
    additional = base[ds.replacements]
    partitions = normal_partitions(frames, ds.index)
    allocate_normals(base, partitions, {name: GRAY_EXPERT_SPLIT[name] for name in partitions})
    if not additional.size:
        raise ValueError('No official gray hotspots for positive variants')
    additional *= GRAY_EXPERT_SPLIT['official_positive_view'] / additional.sum()
    return np.concatenate((base, additional))


def synthetic_val(frames, seed):
    """Fixed-seed synthetic positives on hotspot-free Val groups (gray frames and labels copied)."""
    rng = random.Random(seed)
    out = []
    for fr in frames:
        if fr['group'] not in SYNTH_VAL_GROUPS:
            continue
        gray, labels = fr['gray'], fr['labels'].copy()
        c = P.FramePanels(gray, fr['polys']).stats()[2]
        for j in range(len(labels)):
            if not labels[j] and not fr['hard'][j] and rng.random() < SYNTH_VAL_RATE:
                gray, labels[j] = inject_hotspot(gray, fr['polys'][j], c, rng), True
        out.append({**fr, 'gray': gray, 'labels': labels})
    return out


def prepare(frames, color=False, color_val=None):
    for fr in frames:
        gray = color_render(fr['gray'], fr['polys'], **(color_val or COLOR_VAL)) if color else fr['gray']
        fr['panels'] = P.FramePanels(gray, fr['polys'])
    return frames


@torch.inference_mode()
def score_frames(model, frames, device, batch=256, tta=False, neighbour=False):
    """Return per-panel (prob, peer, label, group) arrays for valid panels."""
    model.eval()
    xs, peers, ys, gs = [], [], [], []
    for fr in frames:
        p50, spread, c = fr['panels'].stats()
        f = P.peer_feature(spread, c)
        ref = fr['panels'].neighbour_ref(p50) if neighbour else None
        for j, it in enumerate(fr['panels'].items):
            if it is None or (fr.get('ignore') is not None and fr['ignore'][j]):
                continue
            xs.append(fr['panels'].tensor(j, p50, c, ref=ref)); peers.append(f[j])
            ys.append(bool(fr['labels'][j])); gs.append(fr['group'])
    probs = []
    for i in range(0, len(xs), batch):
        x = torch.from_numpy(np.stack(xs[i:i + batch])).to(device)
        probs.append(P.hotspot_probability(model, x, tta).cpu().numpy())
    return np.concatenate(probs), np.array(peers), np.array(ys), np.array(gs)


def curve(score, y):
    order = np.argsort(-score, kind='stable')
    tp = np.cumsum(y[order]); k = np.arange(1, len(y) + 1)
    prec = tp / k
    ap = float((prec * y[order]).sum() / max(y.sum(), 1))
    f1 = 2 * tp / (k + y.sum())
    i = int(f1.argmax())
    return ap, float(f1[i]), float(score[order][i])


def at(score, y, thr):
    pred = score >= thr
    tp = int((pred & y).sum()); fp = int((pred & ~y).sum()); fn = int((~pred & y).sum())
    return {'tp': tp, 'fp': fp, 'fn': fn, 'f1': 2 * tp / max(2 * tp + fp + fn, 1),
            'pred_rate': float(pred.mean())}


def build_model(device):
    from ultralytics import YOLO
    from ultralytics.nn.tasks import ClassificationModel
    model = YOLO(str(WEIGHTS)).model
    ClassificationModel.reshape_outputs(model, 2)
    for p in model.parameters():
        p.requires_grad_(True)
    return model.float().to(device)


def threshold_at_fp(prob, labels, budget):
    negatives = np.sort(prob[~labels.astype(bool)])
    return float(np.nextafter(negatives[-budget - 1], negatives.dtype.type(np.inf))) if len(negatives) > budget else 0.


def train(args):
    gray_expert = args.gray_expert
    bright_replacement = args.replace_external_with_bright_halos
    replacement = args.replace_external_with_synth or bright_replacement
    if args.replace_external_with_synth and bright_replacement:
        raise ValueError('Choose one external replacement recipe')
    if gray_expert:
        if (args.external or args.color_only or replacement or args.neighbour_channel
                or args.synth != 'parametric' or args.real_pos_share is not None or args.synth_p is not None):
            raise ValueError('--gray-expert requires the native gray expert recipe and official labels')
        args.gray_only = True
    if args.keep_holdout_schedule and not args.final_from:
        raise ValueError('--keep-holdout-schedule requires --final-from')
    if args.select_real_color and (args.final_from or args.gray_only):
        raise ValueError('--select-real-color requires a color validation split')
    if replacement and (args.external or args.gray_only or args.color_only or args.synth != 'parametric'
                        or args.real_pos_share is not None or args.synth_p is not None):
        raise ValueError('--replace-external-with-synth requires the official-only candidate recipe and default class and color settings')
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    prefix = {'none': '', 'parametric': 'synth_', 'transplant': 'transplant_'}[args.synth]
    prefix = 'gray_' + prefix if args.gray_only else 'color_' + prefix if args.color_only else prefix
    if bright_replacement:
        prefix = 'bright_halo_'
    elif replacement:
        prefix = 'replace_external_' + prefix
    if gray_expert:
        prefix = 'gray_expert_'
    run = args.run_dir or ROOT / f"outputs/training/ir_hotspot_peer_{prefix}{'final_' if args.final_from else ''}" \
        f"{datetime.now():%Y%m%d_%H%M%S}_local"
    (run / 'weights').mkdir(parents=True, exist_ok=False)
    status = lambda **kw: (run / 'status.json').write_text(json.dumps({'updated': datetime.now().isoformat(), **kw},
                                                                         indent=2), encoding='utf-8')
    status(phase='loading')
    frames = load_frames()
    holdout = None
    schedule_epochs = args.epochs
    if args.final_from:
        origin = Path(args.final_from)
        holdout = json.loads((origin / 'best_threshold.json').read_text(encoding='utf-8'))
        train_frames, val_frames = frames, []
        epochs = holdout['best_epoch']
        schedule_epochs = (json.loads((origin / 'train_manifest.json').read_text(encoding='utf-8'))['epochs']
                           if args.keep_holdout_schedule else epochs)
    else:
        split = json.loads(Path(args.holdout_ids).read_text(encoding='utf-8')) if args.holdout_ids else {}
        extra_val, drop = set(split.get('val', ())), set(split.get('drop', ()))
        train_frames = [f for f in frames if f['group'] not in VAL_GROUPS and f['id'] not in extra_val | drop]
        val_frames = [f for f in frames if f['group'] in VAL_GROUPS or f['id'] in extra_val]
        epochs = args.epochs
    external = load_external(args.external) if args.external else []
    train_frames += [f for f in external if f['group'] == 'EXT' or args.final_from]  # final: all external frames too
    prepare(train_frames)
    synth = synthetic_val(val_frames, args.seed) if not (args.gray_only or replacement) else []
    val_sets = {'real': prepare([dict(f) for f in val_frames])} if args.gray_only and val_frames else \
               {'real_color': prepare([dict(f) for f in val_frames], color=True),
                'synthetic_color': prepare([dict(f) for f in synth], color=True)} if args.color_only and val_frames else \
               {'real': prepare([dict(f) for f in val_frames]),
                'real_color': prepare([dict(f) for f in val_frames], color=True),
                'synthetic': prepare([dict(f) for f in synth]),
                'synthetic_color': prepare([dict(f) for f in synth], color=True)} if val_frames else {}
    if replacement and val_frames:
        val_sets = {'real_color': val_sets['real_color']}
    if external and not args.final_from:
        val_sets['external_real_color'] = prepare([f for f in external if f['group'] == 'EXT_VAL'])
    bank = residual_bank(train_frames) if args.synth == 'transplant' else None
    ds = TrainSet(train_frames, args.seed, bank, synth=args.synth != 'none' and not gray_expert,
                  color='only' if args.color_only else not args.gray_only, replace_external=replacement,
                  gray_expert=gray_expert, replace_with_bright_halos=bright_replacement)
    if args.synth_p is not None:
        ds.synth_p = args.synth_p
    ds.module_p, ds.neighbour = args.module_heat, args.neighbour_channel
    policy = P.POLICY_NEIGHBOUR if args.neighbour_channel else P.POLICY
    nb = args.neighbour_channel
    pos_share = args.real_pos_share or (.25 if args.synth == 'none' else REAL_POS_SHARE)
    weights = (gray_expert_weights(train_frames, ds) if gray_expert else
               replace_external_weights(train_frames, ds, args) if replacement else
               sample_weights(train_frames, ds.index, args.short_edge_weight, pos_share, args.v3_hard, args.external_weight))
    manifest = {'args': {k: str(v) for k, v in vars(args).items()}, 'policy': policy, 'val_groups': VAL_GROUPS,
                'color_augmentation': {'render': 'per-frame auto-range onto ironbow', 'q_lo': [.5, 2.], 'q_hi': [99., 99.95],
                                       'gamma': [1., 1.8], 'jpeg': [0, 75, 85, 95],
                                       'val': COLOR_VAL},
                'synthesis': {**SYNTH, 'mode': args.synth, 'short_edge_hard_negative_weight': args.short_edge_weight,
                              **({'transplant': {'grid': GRID, 'scale': TRANSPLANT_SCALE, 'min_peak_x_C': TRANSPLANT_MIN_PEAK,
                                                 'bank': {g: sum(b['group'] == g for b in bank) for g in sorted({b['group'] for b in bank})},
                                                 'draw': 'group uniform, then residual uniform; random u/v flips'}} if bank else {})},
                'epochs': epochs, 'schedule_epochs': schedule_epochs, 'peer_center': PEER_CENTER,
                'checkpoint_selection': ('official native gray TP at 10 FP, then G01 and AP, with 8-view TTA' if gray_expert else
                                         'official rendered color AP with 8-view TTA' if replacement else
                                         'official rendered color AP' if args.select_real_color else 'mean validation AP'),
                'holdout_run': str(args.final_from or ''),
                'holdout_ids': json.loads(Path(args.holdout_ids).read_text(encoding='utf-8')) if args.holdout_ids else None, 'train_panels': len(ds.index),
                'train_pos': int(sum(train_frames[fi]['labels'][pj] for fi, pj in ds.index)),
                'train_short_edge_hard': int(sum(train_frames[fi]['hard'][pj] for fi, pj in ds.index)),
                'val': {k: {'panels': int(sum(len(f['labels']) for f in v)), 'pos': int(sum(f['labels'].sum() for f in v))}
                        for k, v in val_sets.items()},
                'sources_sha256': {str(p.relative_to(ROOT)): sha(p) for p in
                                   (Path(__file__), ROOT / 'inference/detectors/peer_input.py', WEIGHTS, GROUPS,
                                    SHORT_EDGE_REVIEW, V3_CORRECTIONS, *([Path(args.external).resolve()] if args.external else []))}}
    if replacement:
        base_synth = ds.synth_p * sum(weights[i] for i, (fi, pj) in enumerate(ds.index)
                                      if not any(train_frames[fi][key][pj] for key in ('labels', 'hard', 'v3')))
        share = REPLACEMENT['external_share']
        added_positive = REPLACEMENT['external_positive_share']
        manifest['synthesis'] = {'mode': 'official positive views and dark halo', 'official_positive_view': OFFICIAL_VARIANT,
                                 'real_positive_share': REAL_POS_SHARE - added_positive}
        manifest['external_replacement'] = {
            **REPLACEMENT, 'eligible_halo_backgrounds': len(ds.replacements),
            'available_real_color_negatives': len(ds.official_color_normals),
            'official_hotspot_donors': len(ds.official_positive_indices), 'dark_halo_guard': SYNTH_GUARD,
            'expected_draws': {'official': 1 - share - base_synth, 'base_official_positive_views': base_synth,
                               'replacement_official_or_halo_positive': added_positive,
                               'replacement_rendered_official_negative': share - added_positive,
                               'all_positive': REAL_POS_SHARE + base_synth,
                               'ironbow_before_weak_contrast_fallback': .5 * (1 - share) + share}}
        if bright_replacement:
            manifest['synthesis'] = {**SYNTH, 'mode': args.synth, 'base_synthetic_draw_share': base_synth,
                                     'bright_halo': bright_halo.SPEC}
            manifest['external_replacement'] = {
                'external_share': share, 'eligible_halo_backgrounds': len(ds.replacements),
                'official_hotspot_donors': len(ds.official_positive_indices),
                'expected_draws': {'official': 1 - share - base_synth, 'base_parametric_positive': base_synth,
                                   'bright_halo_target': bright_halo.DRAW_SHARE,
                                   'extra_official_ironbow_positive_before_halo_fallback': added_positive - bright_halo.DRAW_SHARE,
                                   'extra_official_ironbow_normal': share - added_positive,
                                   'all_positive': REAL_POS_SHARE + base_synth, 'ironbow': .5 * (1 - share) + share}}
            manifest['sources_sha256']['training/hotspot_peer/bright_halo.py'] = sha(Path(bright_halo.__file__))
    if gray_expert:
        manifest['synthesis'] = {'mode': 'official native gray hotspot views', 'official_positive_view': OFFICIAL_VARIANT,
                                 'expected_draws': GRAY_EXPERT_SPLIT, 'official_hotspot_donors': len(ds.replacements)}
        manifest['color_augmentation'] = None
    (run / 'train_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in ('epochs', 'train_panels', 'train_pos', 'train_short_edge_hard', 'val')}))

    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() and args.device != 'cpu' else 'cpu')
    model = build_model(device)
    sampler = torch.utils.data.WeightedRandomSampler(weights, args.samples, replacement=True)
    loader = torch.utils.data.DataLoader(ds, args.batch, sampler=sampler, num_workers=args.workers,
                                         persistent_workers=args.workers > 0, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    steps = schedule_epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=.1)
    scaler = torch.amp.GradScaler(enabled=device.type == 'cuda')
    lossf = torch.nn.CrossEntropyLoss(label_smoothing=.05)
    best, best_epoch, rows = -1, 0, []
    for epoch in range(1, epochs + 1):
        model.train(); total, n, t0 = 0., 0, time.time()
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device)
            with torch.autocast('cuda', enabled=device.type == 'cuda'):
                loss = lossf(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            total += loss.item() * len(y); n += len(y)
        row = {'epoch': epoch, 'loss': total / n, 'sec': round(time.time() - t0, 1)}
        if val_sets:
            for name, vf in val_sets.items():
                prob, _, y, group = score_frames(model, vf, device, tta=gray_expert or replacement, neighbour=nb)
                row[f'{name}_ap'], row[f'{name}_f1'], _ = curve(prob, y)
            row['select'] = (row['real_color_ap'] if args.select_real_color else
                             float(np.mean([row[f'{name}_ap'] for name in val_sets])))
            if gray_expert:
                selected = (prob >= threshold_at_fp(prob, y, 10)) & y.astype(bool)
                row['real_tp_at_10_fp'] = int(selected.sum())
                row['g01_tp_at_10_fp'] = int(np.count_nonzero(selected & (group == 'G01')))
                row['select'] = row['real_tp_at_10_fp'] + .25 * bool(row['g01_tp_at_10_fp']) + .125 * row['real_ap']
            if row['select'] > best:
                best, best_epoch = row['select'], epoch
                torch.save(model, run / 'weights/best.pt'); row['best'] = True
        rows.append(row); print(row, flush=True)
        status(phase='training', epoch=epoch, epochs=epochs, last=row)
        with open(run / 'results.csv', 'w', newline='', encoding='utf-8') as fh:
            wr = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r})); wr.writeheader(); wr.writerows(rows)
        if val_sets and args.patience and epoch - best_epoch >= args.patience:
            break
    torch.save(model, run / 'weights/last.pt')

    if args.final_from:
        torch.save(model, run / 'weights/best.pt')
        result = {**{k: holdout[k] for k in ('weight', 'threshold', 'peer_center')}, 'best_epoch': epochs,
                  'source': 'holdout run ' + str(args.final_from), 'holdout_metrics': holdout['metrics']}
    else:
        model = torch.load(run / 'weights/best.pt', weights_only=False)
        best_epoch = max(rows, key=lambda r: r.get('select', -1))['epoch']
        scored = {name: score_frames(model, vf, device, tta=gray_expert or replacement, neighbour=nb)
                  for name, vf in val_sets.items()}
        cand = np.unique(np.concatenate([s[0] for s in scored.values()]))
        cand = cand[::max(1, len(cand) // 4000)]
        score, thr = max((float(np.mean([at(s[0], s[2], t)['f1'] for s in scored.values()])), float(t)) for t in cand)
        metrics = {}
        for name, s in scored.items():
            metrics[name] = {'at_threshold': at(s[0], s[2], thr), 'classifier_ap_bestf1': curve(s[0], s[2])[:2],
                             'peer_feature_ap_bestf1': curve(s[1], s[2])[:2],
                             'per_group': {g: at(s[0][s[3] == g], s[2][s[3] == g], thr) for g in sorted(set(s[3]))}}
            np.savez(run / f'val_scores_{name}.npz', prob=s[0], peer=s[1], y=s[2], g=s[3])
        threshold_method = 'max F1 on official holdout with 8-view TTA' if gray_expert or replacement else 'max mean F1 over validation sets'
        result = {'weight': 1.0, 'threshold': thr, 'peer_center': PEER_CENTER, 'best_epoch': best_epoch,
                  'threshold_method': threshold_method, 'mean_f1': score, 'metrics': metrics}
    result['policy'] = policy
    result['weights_sha256'] = sha(run / 'weights/best.pt')
    (run / 'best_threshold.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    status(phase='complete', epochs=len(rows), planned_epochs=epochs)
    print(json.dumps({k: v for k, v in result.items() if k != 'policy'}, indent=1, default=str))
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', type=Path)
    ap.add_argument('--final-from', type=Path, help='holdout run whose best epoch / threshold to reuse')
    ap.add_argument('--keep-holdout-schedule', action='store_true', help='final run uses the original holdout LR schedule before selected epoch')
    ap.add_argument('--select-real-color', action='store_true', help='select checkpoint by official real-hotspot color validation AP')
    ap.add_argument('--external', type=Path, help='external real color frames json (training/hotspot_peer/external.py)')
    ap.add_argument('--replace-external-with-synth', action='store_true',
                    help='replace PV-HSD with official-hotspot views, checked dark halos and rendered official normals')
    ap.add_argument('--replace-external-with-bright-halos', action='store_true',
                    help='replace PV-HSD with bright halos and official Ironbow renders; keep base parametric synthesis')
    ap.add_argument('--neighbour-channel', action='store_true', help='v3 input: second channel relative to the 6 nearest panels')
    ap.add_argument('--module-heat', type=float, default=0., help='share of synthetic positives that are module / substring heating')
    ap.add_argument('--external-weight', type=float, default=1., help='sampling weight factor of the external frames')
    ap.add_argument('--synth-p', type=float, help='override the probability that a normal panel becomes a synthetic positive')
    ap.add_argument('--real-pos-share', type=float, help='override the share of real positives among draws')
    ap.add_argument('--color-only', action='store_true',
                    help='color expert: every sample color-rendered, validation on the color sets only')
    ap.add_argument('--v3-hard', type=float, default=1.,
                    help='sampling weight of the V3 manual-review panels the official labels keep normal (never synthesised)')
    ap.add_argument('--gray-only', action='store_true',
                    help='gray expert: no color rendering in training, validation on real gray Val only')
    ap.add_argument('--gray-expert', action='store_true', help='native gray expert with visibility-checked views of official hotspots')
    ap.add_argument('--holdout-ids', type=Path,
                    help='json {"val": [frame ids], "drop": [frame ids]}: extra frames moved from training to validation / left out')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--patience', type=int, default=0, help='holdout epochs without improvement before stopping (0 disables)')
    ap.add_argument('--samples', type=int, default=6400, help='weighted samples per epoch')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--device', default='0')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--synth', choices=('none', 'parametric', 'transplant'), default='parametric',
                    help='none = the peer v2 recipe (real hotspots only)')
    ap.add_argument('--short-edge-weight', type=float, default=SHORT_EDGE_WEIGHT,
                    help='sampling weight of the reviewed short-edge normal panels (never synthesised)')
    train(ap.parse_args())


if __name__ == '__main__':
    main()
