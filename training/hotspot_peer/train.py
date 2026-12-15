"""Train the 0.60745 Hotspot color specialist.

Holdout: python -m training.hotspot_peer.train
Full data: python -m training.hotspot_peer.train --final-from outputs/training/<holdout run>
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
SHORT_EDGE_REVIEW = ROOT / 'training/hotspot_peer/labels/short_edge_review.json'
# Manual review: panels marked hotspot that the official labels keep normal (visible but weak: peer median 1.44 vs
# official hotspots 3.28). Kept as hard negatives; the official labels stay the training target.
V3_CORRECTIONS = ROOT / 'training/hotspot_peer/labels/ir_hotspot_corrections_v3.json'
VAL_GROUPS = ('G01', 'G03', 'G05', 'G10')
SYNTH_VAL_GROUPS = ('G05', 'G10')
PEER_CENTER = 2.81  # kept in best_threshold.json for the detector; classifier weight is fixed to 1
REAL_POS_SHARE = .15
SYNTH_P = .2
SHORT_EDGE_WEIGHT = 1.
V3_WEIGHT = 1.
SEED = 42
SAMPLES = 6400
BATCH = 64
LEARNING_RATE = 5e-4
SYNTH_VAL_RATE = .05
CELLS = (6, 10)  # cells along the short and long panel side
SYNTH_TYPES = (('spot', .35), ('cell', .25), ('multi', .15), ('strip', .15), ('edge', .10))
SYNTH_AMPLITUDE = (3., 9.)  # in units of frame contrast C, log-uniform (1.5-9 was tried 2026-11-29: real Val regressed, see the Hotspot record)
# Shares of the former PV-HSD slot, reconstructed from the 0.52475 color recipe.
REPLACEMENT = {'external_share': .2063190047, 'external_positive_share': .0580586728}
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


def _panel_frame(points):
    """minAreaRect corner and side vectors: e1 = short side (u), e2 = long side (v)."""
    box = cv2.boxPoints(cv2.minAreaRect(np.asarray(points, np.float32))).astype(np.float64)
    p0, e1, e2 = box[0], box[1] - box[0], box[3] - box[0]
    if np.linalg.norm(e1) > np.linalg.norm(e2):
        e1, e2 = e2, e1
    return p0, e1, e2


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


def panel_mask(shape, polys):
    mask = np.zeros(shape, np.uint8)
    for p in polys:
        cv2.fillPoly(mask, [np.rint(p).astype(np.int32)], 1)
    return mask


def gray_jitter(gray, polys, contrast_gain, level_gain):
    """Apply the verified gray augmentation around the whole-frame panel median."""
    g = gray.astype(np.float32)
    mask = panel_mask(gray.shape, polys)
    m = float(np.median(g[mask > 0])) if mask.any() else 128.
    b1, b3, b8 = (cv2.GaussianBlur(g, (0, 0), s) for s in (1, 3, 8))
    v = m + level_gain * (b8 - m) + contrast_gain * (b3 - b8) + contrast_gain * (b1 - b3) + contrast_gain * (g - b1)
    v = np.rint(np.clip(v, 0, 255)).astype(np.uint8)
    v[gray < 3] = 0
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


def augment(gray, polys, rng, *, ironbow_only=False):
    if ironbow_only or rng.random() < .5:
        return color_render(gray, polys, rng.uniform(.5, 2.), rng.uniform(99., 99.95), rng.uniform(1., 1.8),
                            rng.choice((0, 75, 85, 95)))
    if rng.random() < .5:
        return gray
    k = rng.uniform(.8, 1.25)
    return gray_jitter(gray, polys, k, rng.uniform(.8, 1.25))


class TrainSet(torch.utils.data.Dataset):
    """Reads the frame, optionally synthesises a hotspot on the sampled normal panel, augments the
    whole frame, then builds the peer input for that panel."""

    def __init__(self, frames, seed):
        self.frames = [{k: f[k] for k in ('path', 'polys', 'labels', 'hard', 'v3', 'group')} for f in frames]
        self.index = [(fi, pj) for fi, f in enumerate(frames) for pj, it in enumerate(f['panels'].items)
                      if it is not None]
        self.official_positive_indices = [i for i, (fi, pj) in enumerate(self.index) if frames[fi]['labels'][pj]]
        self.replacements = [i for i, (fi, pj) in enumerate(self.index)
                             if not any(frames[fi][key][pj] for key in ('labels', 'hard', 'v3'))
                             and np.linalg.norm(_panel_frame(frames[fi]['polys'][pj])[1]) >=
                             bright_halo.SPEC['minimum_panel_short']
                             and frames[fi]['panels'].items[pj]['pixels'].size >= P.MIN_PIXELS]
        self.official_positive_groups = {}
        for i in self.official_positive_indices:
            group = frames[self.index[i][0]]['group']
            self.official_positive_groups.setdefault(group, []).append(i)
        self.official_positive_weights = [math.sqrt(len(items)) for items in self.official_positive_groups.values()]
        self.official_color_normals = [i for i, (fi, pj) in enumerate(self.index) if not frames[fi]['labels'][pj]]
        self.seed = seed

    def __len__(self):
        return len(self.index) + len(self.replacements) + len(self.official_color_normals)

    def _draw_official_color_positive(self, rng):
        members = rng.choices(list(self.official_positive_groups.values()), weights=self.official_positive_weights)[0]
        fi, panel = self.index[rng.choice(members)]
        frame = self.frames[fi]
        gray = cv2.imread(frame['path'], cv2.IMREAD_GRAYSCALE)
        return gray, augment(gray, frame['polys'], rng, ironbow_only=True), frame['polys'], panel, 1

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
        gray = cv2.imread(fr['path'], cv2.IMREAD_GRAYSCALE)
        if official_color:
            if (not (fr['hard'][pj] or fr['v3'][pj])
                    and rng.random() < bright_halo.PALE_NORMAL_RATE):
                view = bright_halo.render(gray, fr['polys'], pj, rng, normal_only=True, panel_frame=_panel_frame,
                                          panel_mask=panel_mask, color_index=color_index, ironbow_rgb=ironbow_rgb)
                if view is not None:
                    return gray, view, fr['polys'], pj, 0
            return gray, augment(gray, fr['polys'], rng, ironbow_only=True), fr['polys'], pj, 0
        if extra >= 0:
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
            return self._draw_official_color_positive(rng)
        eligible = not label and not fr['hard'][pj] and not fr['v3'][pj]
        if eligible and rng.random() < SYNTH_P:
            c = P.FramePanels(gray, fr['polys']).stats()[2]
            rng.random()  # Preserve the verified recipe's draw order for parametric synthesis.
            gray = inject_hotspot(gray, fr['polys'][pj], c, rng)
            label = 1
        augmented = augment(gray, fr['polys'], rng)
        return gray, augmented, fr['polys'], pj, label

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


def sample_weights(frames, index, pos_share):
    """Real positives pos_share of draws; within each class 1/sqrt(group count); short-edge panels x weight."""
    pos_g, all_g = {}, {}
    for fi, pj in index:
        g = frames[fi]['group']
        all_g[g] = all_g.get(g, 0) + 1
        if frames[fi]['labels'][pj]:
            pos_g[g] = pos_g.get(g, 0) + 1
    pos = np.array([bool(frames[fi]['labels'][pj]) for fi, pj in index])
    w = np.array([1 / math.sqrt(pos_g[frames[fi]['group']]) if pos[k] else
                  (SHORT_EDGE_WEIGHT if frames[fi]['hard'][pj] else V3_WEIGHT if frames[fi]['v3'][pj] else 1.)
                  / math.sqrt(all_g[frames[fi]['group']])
                  for k, (fi, pj) in enumerate(index)])
    w[pos] *= pos_share / w[pos].sum()
    w[~pos] *= (1 - pos_share) / w[~pos].sum()
    return w


def training_weights(frames, ds):
    share = REPLACEMENT['external_share']
    remaining = 1. - share
    real_positive = REAL_POS_SHARE - REPLACEMENT['external_positive_share']
    base = remaining * sample_weights(frames, ds.index, real_positive / remaining)
    added = base[ds.replacements]
    if not len(added) or added.sum() <= 0:
        raise ValueError('No eligible official normal panels for external replacement')
    positive_share = REPLACEMENT['external_positive_share']
    normal_indices = ds.official_color_normals
    original_negatives = base[normal_indices]
    original_negatives /= original_negatives.sum()
    return np.concatenate((base, positive_share * added / added.sum(), (share - positive_share) * original_negatives))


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
def score_frames(model, frames, device, batch=256, tta=False):
    """Return per-panel (prob, peer, label, group) arrays for valid panels."""
    model.eval()
    xs, peers, ys, gs = [], [], [], []
    for fr in frames:
        p50, spread, c = fr['panels'].stats()
        f = P.peer_feature(spread, c)
        for j, it in enumerate(fr['panels'].items):
            if it is None or (fr.get('ignore') is not None and fr['ignore'][j]):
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


def threshold_at_fp(prob, labels, budget):
    negatives = np.sort(prob[~labels.astype(bool)])
    return float(np.nextafter(negatives[-budget - 1], negatives.dtype.type(np.inf))) if len(negatives) > budget else 0.


def train(args):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    stage = 'final_' if args.final_from else ''
    run = args.run_dir or ROOT / f"outputs/training/ir_hotspot_peer_bright_halo_{stage}{datetime.now():%Y%m%d_%H%M%S}_local"
    (run / 'weights').mkdir(parents=True, exist_ok=False)
    status = lambda **kw: (run / 'status.json').write_text(json.dumps({'updated': datetime.now().isoformat(), **kw},
                                                                         indent=2), encoding='utf-8')
    status(phase='loading')
    frames = load_frames()
    holdout = None
    if args.final_from:
        holdout = json.loads((args.final_from / 'best_threshold.json').read_text(encoding='utf-8'))
        if holdout['policy'] != json.loads(json.dumps(P.POLICY)) or 'holdout_metrics' in holdout:
            raise ValueError('--final-from requires a holdout run with the verified input policy')
        recipe = json.loads((args.final_from / 'train_manifest.json').read_text(encoding='utf-8'))
        synth_keys = SYNTH.keys() | {'mode', 'base_synthetic_draw_share', 'bright_halo'}
        if (recipe['synthesis'].keys() != synth_keys
                or recipe['synthesis']['bright_halo'] != json.loads(json.dumps(bright_halo.SPEC))
                or recipe['synthesis']['mode'] != 'parametric'
                or recipe.get('holdout_ids') is not None
                or recipe['args'].get('short_edge_weight') != str(SHORT_EDGE_WEIGHT)
                or recipe['args'].get('v3_hard') != str(V3_WEIGHT)):
            raise ValueError('--final-from requires a holdout run from the verified color recipe')
        train_frames, val_frames = frames, []
        epochs = holdout['best_epoch']
    else:
        train_frames = [f for f in frames if f['group'] not in VAL_GROUPS]
        val_frames = [f for f in frames if f['group'] in VAL_GROUPS]
        epochs = args.epochs
    prepare(train_frames)
    val_sets = {'real_color': prepare(val_frames, color=True)} if val_frames else {}
    ds = TrainSet(train_frames, SEED)
    weights = training_weights(train_frames, ds)
    base_synth = SYNTH_P * sum(weights[i] for i, (fi, pj) in enumerate(ds.index)
                               if not any(train_frames[fi][key][pj] for key in ('labels', 'hard', 'v3')))
    share = REPLACEMENT['external_share']
    added_positive = REPLACEMENT['external_positive_share']
    settings = {**vars(args), 'seed': SEED, 'samples': SAMPLES, 'batch': BATCH, 'lr': LEARNING_RATE,
                'short_edge_weight': SHORT_EDGE_WEIGHT, 'v3_hard': V3_WEIGHT}
    manifest = {
        'args': {k: str(v) for k, v in settings.items()}, 'policy': P.POLICY, 'val_groups': VAL_GROUPS,
        'color_augmentation': {'render': 'per-frame auto-range onto ironbow', 'q_lo': [.5, 2.],
                               'q_hi': [99., 99.95], 'gamma': [1., 1.8], 'jpeg': [0, 75, 85, 95], 'val': COLOR_VAL},
        'synthesis': {**SYNTH, 'mode': 'parametric', 'base_synthetic_draw_share': base_synth, 'bright_halo': bright_halo.SPEC},
        'epochs': epochs, 'schedule_epochs': epochs, 'peer_center': PEER_CENTER,
        'checkpoint_selection': 'official rendered color AP with 8-view TTA',
        'holdout_run': str(args.final_from or ''), 'holdout_ids': None, 'train_panels': len(ds.index),
        'train_pos': int(sum(train_frames[fi]['labels'][pj] for fi, pj in ds.index)),
        'train_short_edge_hard': int(sum(train_frames[fi]['hard'][pj] for fi, pj in ds.index)),
        'val': {k: {'panels': sum(len(f['labels']) for f in v), 'pos': int(sum(f['labels'].sum() for f in v))}
                for k, v in val_sets.items()},
        'sources_sha256': {str(path.relative_to(ROOT)): sha(path) for path in
                           (Path(__file__), ROOT / 'inference/detectors/peer_input.py', WEIGHTS, GROUPS,
                            SHORT_EDGE_REVIEW, V3_CORRECTIONS, Path(bright_halo.__file__))},
        'external_replacement': {
            'external_share': share, 'eligible_halo_backgrounds': len(ds.replacements),
            'official_hotspot_donors': len(ds.official_positive_indices),
            'expected_draws': {'official': 1 - share - base_synth, 'base_parametric_positive': base_synth,
                               'bright_halo_target': bright_halo.DRAW_SHARE,
                               'extra_official_ironbow_positive_before_halo_fallback': added_positive - bright_halo.DRAW_SHARE,
                               'extra_official_ironbow_normal': share - added_positive,
                               'all_positive': REAL_POS_SHARE + base_synth, 'ironbow': .5 * (1 - share) + share}},
    }
    (run / 'train_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in ('epochs', 'train_panels', 'train_pos', 'train_short_edge_hard', 'val')}))

    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() and args.device != 'cpu' else 'cpu')
    model = build_model(device)
    sampler = torch.utils.data.WeightedRandomSampler(weights, SAMPLES, replacement=True)
    loader = torch.utils.data.DataLoader(ds, BATCH, sampler=sampler, num_workers=args.workers,
                                         persistent_workers=args.workers > 0, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=.01)
    steps = epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LEARNING_RATE, total_steps=steps, pct_start=.1)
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
                prob, _, y, _ = score_frames(model, vf, device, tta=True)
                row[f'{name}_ap'], row[f'{name}_f1'], _ = curve(prob, y)
            row['select'] = row['real_color_ap']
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
        scored = {name: score_frames(model, vf, device, tta=True)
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
        threshold_method = 'max F1 on official holdout with 8-view TTA'
        result = {'weight': 1.0, 'threshold': thr, 'peer_center': PEER_CENTER, 'best_epoch': best_epoch,
                  'threshold_method': threshold_method, 'mean_f1': score, 'metrics': metrics}
    result['policy'] = P.POLICY
    result['weights_sha256'] = sha(run / 'weights/best.pt')
    (run / 'best_threshold.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    status(phase='complete', epochs=len(rows), planned_epochs=epochs)
    print(json.dumps({k: v for k, v in result.items() if k != 'policy'}, indent=1, default=str))
    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir', type=Path)
    ap.add_argument('--final-from', type=Path, help='holdout run whose best epoch and threshold to use')
    ap.add_argument('--epochs', type=int, default=30, help='maximum holdout epochs')
    ap.add_argument('--patience', type=int, default=6, help='holdout epochs without improvement before stopping (0 disables)')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default='0')
    train(ap.parse_args())


if __name__ == '__main__':
    main()
