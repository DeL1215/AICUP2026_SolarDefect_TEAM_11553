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
              resampled onto the normal panel, randomly flipped, times C of the target frame x a scale. The 126 reviewed short-edge normal panels are never synthesised and are
  sampled SHORT_EDGE_WEIGHT times more often as hard negatives.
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

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / 'aicup_data/9_16_train_set/train/IR'
GROUPS = ROOT / 'aicup_data/SolarDefectDataset_supplement/train_groups.csv'
WEIGHTS = ROOT / 'weights/base_models/yolo26l-cls.pt'
SHORT_EDGE_REVIEW = ROOT / 'outputs/training/ir_hotspot_cls_short_edge_20261126_171839_local/short_edge_review.json'
VAL_GROUPS = ('G01', 'G03', 'G05', 'G10')
SYNTH_VAL_GROUPS = ('G05', 'G10')
PEER_CENTER = 2.81  # kept in best_threshold.json for the detector; classifier weight is fixed to 1
REAL_POS_SHARE = .15
SYNTH_P = .2
SHORT_EDGE_WEIGHT = 5.
SYNTH_VAL_RATE = .05
CELLS = (6, 10)  # cells along the short and long panel side
SYNTH_TYPES = (('spot', .35), ('cell', .25), ('multi', .15), ('strip', .15), ('edge', .10))
SYNTH_AMPLITUDE = (3., 9.)  # in units of frame contrast C, log-uniform; matches the real-hotspot peer-feature range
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
                       'labels': labels, 'hard': is_hard})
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


def inject_hotspot(gray, points, c, rng):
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
    kind = rng.choices([k for k, _ in SYNTH_TYPES], [p for _, p in SYNTH_TYPES])[0]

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
    amplitude = math.exp(rng.uniform(math.log(SYNTH_AMPLITUDE[0]), math.log(SYNTH_AMPLITUDE[1]))) * c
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
    g = gray.astype(np.float32)
    mask = panel_mask(gray.shape, polys) > 0
    lo, hi = np.percentile(g[mask], [q_lo, q_hi]) if mask.any() else (0., 255.)
    v = np.clip((g - lo) / max(hi - lo, 1.), 0, 1) ** gamma
    v = np.rint(v * 255).astype(np.uint8)
    rgb = P.ironbow_lut()[v].astype(np.uint8)
    rgb[gray < 3] = 0
    if jpeg:
        rgb = cv2.imdecode(cv2.imencode('.jpg', rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1],
                           cv2.IMREAD_COLOR)[..., ::-1]
    return P.to_gray(Image.fromarray(np.ascontiguousarray(rgb)))


def augment(gray, polys, rng):
    if rng.random() < .5:
        return color_render(gray, polys, rng.uniform(.5, 2.), rng.uniform(99., 99.95), rng.uniform(1., 1.8),
                            rng.choice((0, 75, 85, 95)))
    if rng.random() < .5:
        return gray
    k = rng.uniform(.8, 1.25)
    return render(gray, polys, (k, k, k, rng.uniform(.8, 1.25)), palette=False, jpeg=0)


class TrainSet(torch.utils.data.Dataset):
    """Reads the frame, optionally synthesises a hotspot on the sampled normal panel, augments the
    whole frame, then builds the peer input for that panel."""

    def __init__(self, frames, seed, bank=None, synth=True):
        self.frames = [{k: f[k] for k in ('path', 'polys', 'labels', 'hard', 'group')} for f in frames]
        self.bank = bank  # transplant mode when set
        self.synth = synth
        self.index = [(fi, pj) for fi, f in enumerate(frames) for pj, it in enumerate(f['panels'].items)
                      if it is not None]
        self.seed = seed

    def __len__(self):
        return len(self.index)

    def sample(self, i, rng):
        fi, pj = self.index[i]
        fr = self.frames[fi]
        gray = cv2.imread(fr['path'], cv2.IMREAD_GRAYSCALE)
        label = int(fr['labels'][pj])
        if self.synth and not label and not fr['hard'][pj] and rng.random() < SYNTH_P:
            c = P.FramePanels(gray, fr['polys']).stats()[2]
            gray = (inject_transplant(gray, fr['polys'][pj], c, rng, self.bank) if self.bank
                    else inject_hotspot(gray, fr['polys'][pj], c, rng))
            label = 1
        return gray, augment(gray, fr['polys'], rng), fr['polys'], pj, label

    def __getitem__(self, i):
        rng = random.Random(hash((self.seed, i, time.perf_counter_ns(), os.getpid())))
        gray, augmented, polys, pj, label = self.sample(i, rng)
        panels = P.FramePanels(augmented, polys)
        if panels.items[pj] is None:
            panels = P.FramePanels(gray, polys)
        p50, _, c = panels.stats()
        t = panels.tensor(pj, p50, c)
        if rng.random() < .5:
            t = t[:, :, ::-1]
        if rng.random() < .5:
            t = t[:, ::-1, :]
        t = np.rot90(t, rng.randrange(4), axes=(1, 2))
        return torch.from_numpy(np.ascontiguousarray(t)), label


def sample_weights(frames, index, short_edge_weight=SHORT_EDGE_WEIGHT, pos_share=REAL_POS_SHARE):
    """Real positives pos_share of draws; within each class 1/sqrt(group count); short-edge panels x weight."""
    pos_g, all_g = {}, {}
    for fi, pj in index:
        g = frames[fi]['group']
        all_g[g] = all_g.get(g, 0) + 1
        if frames[fi]['labels'][pj]:
            pos_g[g] = pos_g.get(g, 0) + 1
    pos = np.array([bool(frames[fi]['labels'][pj]) for fi, pj in index])
    w = np.array([1 / math.sqrt(pos_g[frames[fi]['group']]) if pos[k] else
                  (short_edge_weight if frames[fi]['hard'][pj] else 1.) / math.sqrt(all_g[frames[fi]['group']])
                  for k, (fi, pj) in enumerate(index)])
    w[pos] *= pos_share / w[pos].sum()
    w[~pos] *= (1 - pos_share) / w[~pos].sum()
    return w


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


def prepare(frames, color=False):
    for fr in frames:
        gray = color_render(fr['gray'], fr['polys'], **COLOR_VAL) if color else fr['gray']
        fr['panels'] = P.FramePanels(gray, fr['polys'])
    return frames


@torch.inference_mode()
def score_frames(model, frames, device, batch=256, tta=False):
    """Return per-panel (prob, peer, label, group) arrays for valid panels."""
    model.eval()
    xs, peers, ys, gs = [], [], [], []
    for fr in frames:
        p50, spread, c = fr['panels'].stats()
        f = P.peer_feature(spread, c)
        for j, it in enumerate(fr['panels'].items):
            if it is None:
                continue
            xs.append(fr['panels'].tensor(j, p50, c)); peers.append(f[j])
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


def train(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    prefix = {'none': '', 'parametric': 'synth_', 'transplant': 'transplant_'}[args.synth]
    run = args.run_dir or ROOT / f"outputs/training/ir_hotspot_peer_{prefix}{'final_' if args.final_from else ''}" \
        f"{datetime.now():%Y%m%d_%H%M%S}_local"
    (run / 'weights').mkdir(parents=True, exist_ok=False)
    status = lambda **kw: (run / 'status.json').write_text(json.dumps({'updated': datetime.now().isoformat(), **kw},
                                                                         indent=2), encoding='utf-8')
    status(phase='loading')
    frames = load_frames()
    holdout = None
    if args.final_from:
        holdout = json.loads((Path(args.final_from) / 'best_threshold.json').read_text(encoding='utf-8'))
        train_frames, val_frames = frames, []
        epochs = holdout['best_epoch']
    else:
        train_frames = [f for f in frames if f['group'] not in VAL_GROUPS]
        val_frames = [f for f in frames if f['group'] in VAL_GROUPS]
        epochs = args.epochs
    prepare(train_frames)
    synth = synthetic_val(val_frames, args.seed)
    val_sets = {'real': prepare([dict(f) for f in val_frames]),
                'real_color': prepare([dict(f) for f in val_frames], color=True),
                'synthetic': prepare([dict(f) for f in synth]),
                'synthetic_color': prepare([dict(f) for f in synth], color=True)} if val_frames else {}
    bank = residual_bank(train_frames) if args.synth == 'transplant' else None
    ds = TrainSet(train_frames, args.seed, bank, synth=args.synth != 'none')
    pos_share = .25 if args.synth == 'none' else REAL_POS_SHARE  # peer v2 used .25 (no synthetic positives)
    weights = sample_weights(train_frames, ds.index, args.short_edge_weight, pos_share)
    manifest = {'args': {k: str(v) for k, v in vars(args).items()}, 'policy': P.POLICY, 'val_groups': VAL_GROUPS,
                'color_augmentation': {'render': 'per-frame auto-range onto ironbow', 'q_lo': [.5, 2.], 'q_hi': [99., 99.95],
                                       'gamma': [1., 1.8], 'jpeg': [0, 75, 85, 95], 'val': COLOR_VAL},
                'synthesis': {**SYNTH, 'mode': args.synth, 'short_edge_hard_negative_weight': args.short_edge_weight,
                              **({'transplant': {'grid': GRID, 'scale': TRANSPLANT_SCALE, 'min_peak_x_C': TRANSPLANT_MIN_PEAK,
                                                 'bank': {g: sum(b['group'] == g for b in bank) for g in sorted({b['group'] for b in bank})},
                                                 'draw': 'group uniform, then residual uniform; random u/v flips'}} if bank else {})},
                'epochs': epochs, 'peer_center': PEER_CENTER,
                'holdout_run': str(args.final_from or ''), 'train_panels': len(ds),
                'train_pos': int(sum(train_frames[fi]['labels'][pj] for fi, pj in ds.index)),
                'train_short_edge_hard': int(sum(train_frames[fi]['hard'][pj] for fi, pj in ds.index)),
                'val': {k: {'panels': int(sum(len(f['labels']) for f in v)), 'pos': int(sum(f['labels'].sum() for f in v))}
                        for k, v in val_sets.items()},
                'sources_sha256': {str(p.relative_to(ROOT)): sha(p) for p in
                                   (Path(__file__), ROOT / 'inference/detectors/peer_input.py', WEIGHTS, GROUPS,
                                    SHORT_EDGE_REVIEW)}}
    (run / 'train_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in ('epochs', 'train_panels', 'train_pos', 'train_short_edge_hard', 'val')}))

    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() and args.device != 'cpu' else 'cpu')
    model = build_model(device)
    sampler = torch.utils.data.WeightedRandomSampler(weights, args.samples, replacement=True)
    loader = torch.utils.data.DataLoader(ds, args.batch, sampler=sampler, num_workers=args.workers,
                                         persistent_workers=args.workers > 0, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    steps = epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=.1)
    scaler = torch.amp.GradScaler(enabled=device.type == 'cuda')
    lossf = torch.nn.CrossEntropyLoss(label_smoothing=.05)
    best, rows = -1, []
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
                prob, _, y, _ = score_frames(model, vf, device)
                row[f'{name}_ap'], row[f'{name}_f1'], _ = curve(prob, y)
            row['select'] = float(np.mean([row[f'{name}_ap'] for name in val_sets]))
            if row['select'] > best:
                best = row['select']; torch.save(model, run / 'weights/best.pt'); row['best'] = True
        rows.append(row); print(row, flush=True)
        status(phase='training', epoch=epoch, epochs=epochs, last=row)
        with open(run / 'results.csv', 'w', newline='', encoding='utf-8') as fh:
            wr = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r})); wr.writeheader(); wr.writerows(rows)
    torch.save(model, run / 'weights/last.pt')

    if args.final_from:
        torch.save(model, run / 'weights/best.pt')
        result = {**{k: holdout[k] for k in ('weight', 'threshold', 'peer_center')}, 'best_epoch': epochs,
                  'source': 'holdout run ' + str(args.final_from), 'holdout_metrics': holdout['metrics']}
    else:
        model = torch.load(run / 'weights/best.pt', weights_only=False)
        best_epoch = max(rows, key=lambda r: r.get('select', -1))['epoch']
        scored = {name: score_frames(model, vf, device) for name, vf in val_sets.items()}
        cand = np.unique(np.concatenate([s[0] for s in scored.values()]))
        cand = cand[::max(1, len(cand) // 4000)]
        score, thr = max((float(np.mean([at(s[0], s[2], t)['f1'] for s in scored.values()])), float(t)) for t in cand)
        metrics = {}
        for name, s in scored.items():
            metrics[name] = {'at_threshold': at(s[0], s[2], thr), 'classifier_ap_bestf1': curve(s[0], s[2])[:2],
                             'peer_feature_ap_bestf1': curve(s[1], s[2])[:2],
                             'per_group': {g: at(s[0][s[3] == g], s[2][s[3] == g], thr) for g in sorted(set(s[3]))}}
            np.savez(run / f'val_scores_{name}.npz', prob=s[0], peer=s[1], y=s[2], g=s[3])
        result = {'weight': 1.0, 'threshold': thr, 'peer_center': PEER_CENTER, 'best_epoch': best_epoch,
                  'threshold_method': 'max mean F1 over the four validation sets', 'mean_f1': score, 'metrics': metrics}
    result['policy'] = P.POLICY
    result['weights_sha256'] = sha(run / 'weights/best.pt')
    (run / 'best_threshold.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    status(phase='complete', epochs=epochs)
    print(json.dumps({k: v for k, v in result.items() if k != 'policy'}, indent=1, default=str))
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', type=Path)
    ap.add_argument('--final-from', type=Path, help='holdout run whose best epoch / threshold to reuse')
    ap.add_argument('--epochs', type=int, default=30)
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
