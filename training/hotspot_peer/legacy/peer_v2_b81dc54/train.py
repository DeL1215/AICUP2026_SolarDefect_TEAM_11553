"""IR Hotspot panel classifier on frame-relative ("peer") input.

Holdout run:  python -m training.train_ir_hotspot_peer
Final run:    python -m training.train_ir_hotspot_peer --final-from outputs/training/<holdout run>

- Input: inference.detectors.peer_input (shared with inference).
- Split: official train_groups.csv; Val groups G01+G03 (hotspots) and G05+G10 (hotspot-free).
- Second Val: the same Val frames rendered like Test color IR: multi-scale detail gain measured on Test
  (std ratios vs Train: fine 2.5x, mid 2.4x, coarse 1.75x, level 1.36x), ironbow palette, JPEG q85, then the same palette inversion as inference.
- Train-only whole-frame augmentation: 50% color-like (random multi-scale gains, ironbow, JPEG),
  otherwise mild level/contrast jitter; flips/rot90.
- Sampling: ~25% positives; weights 1/sqrt(group count) so near-duplicate bursts do not dominate.
- Score: w * classifier + (1-w) * sigmoid(2 * (peer - 2.81)); w and threshold chosen on both Vals.
"""
import argparse, csv, glob, hashlib, json, math, os, random, time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from inference.detectors import peer_input as P

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'aicup_data/9_16_train_set/train/IR'
GROUPS = ROOT / 'aicup_data/SolarDefectDataset_supplement/train_groups.csv'
WEIGHTS = ROOT / 'weights/base_models/yolo26l-cls.pt'
VAL_GROUPS = ('G01', 'G03', 'G05', 'G10')
PEER_CENTER = 2.81
WEIGHT_GRID = (0., .25, .5, .75, 1.)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frames():
    groups = {r['frame_id']: r['group'] for r in csv.DictReader(open(GROUPS, encoding='utf-8'))}
    frames = []
    for f in sorted(glob.glob(str(TRAIN / 'label/*.json'))):
        j = json.load(open(f, encoding='utf-8'))
        shapes = [s for s in j['shapes'] if s['label'] in ('solar_panel', 'hotspot')]
        gray = P.to_gray(Image.open(f.replace('label', 'image').replace('.json', '.jpg')))
        frames.append({'id': Path(f).stem, 'path': f.replace('label', 'image').replace('.json', '.jpg'),
                       'group': groups[Path(f).stem], 'gray': gray,
                       'polys': [s['points'] for s in shapes],
                       'labels': np.array([s['label'] == 'hotspot' for s in shapes])})
    return frames


# fine, mid, coarse, level gains (sigma 1, 3, 8). Calibrated so the rendered Val reproduces the Test color
# (palette-index) / Train std ratios 2.52, 2.42, 1.75, 1.36 at center 160, after clipping, palette and JPEG.
MEASURED_GAINS = (4.82, 4.81, 2.68, 1.64)
COLOR_CENTER = 160.  # Test color panel median in palette-index space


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


def augment(gray, polys, rng):
    if rng.random() < .5:
        gains = (rng.uniform(1.5, 6.), rng.uniform(1.5, 5.5), rng.uniform(1., 3.), rng.uniform(1., 1.8))
        return render(gray, polys, gains, palette=rng.random() < .8, jpeg=rng.choice((0, 75, 90)),
                      center=rng.uniform(130., 185.))
    if rng.random() < .5:
        return gray
    k = rng.uniform(.8, 1.25)
    return render(gray, polys, (k, k, k, rng.uniform(.8, 1.25)), palette=False, jpeg=0)


class TrainSet(torch.utils.data.Dataset):
    """Reads the frame per sample, augments the whole frame, then builds peer input for one panel."""

    def __init__(self, frames, seed):
        self.frames = [{'path': f['path'], 'polys': f['polys'], 'labels': f['labels'], 'group': f['group']}
                       for f in frames]
        self.index = [(fi, pj) for fi, f in enumerate(frames) for pj, it in enumerate(f['panels'].items)
                      if it is not None]
        self.seed = seed

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        rng = random.Random(hash((self.seed, i, time.perf_counter_ns(), os.getpid())))
        fi, pj = self.index[i]
        fr = self.frames[fi]
        gray = cv2.imread(fr['path'], cv2.IMREAD_GRAYSCALE)
        panels = P.FramePanels(augment(gray, fr['polys'], rng), fr['polys'])
        if panels.items[pj] is None:
            panels = P.FramePanels(gray, fr['polys'])
        p50, _, c = panels.stats()
        t = panels.tensor(pj, p50, c)
        if rng.random() < .5:
            t = t[:, :, ::-1]
        if rng.random() < .5:
            t = t[:, ::-1, :]
        t = np.rot90(t, rng.randrange(4), axes=(1, 2))
        return torch.from_numpy(np.ascontiguousarray(t)), int(fr['labels'][pj])


def sample_weights(frames, index, pos_share=.25):
    pos_g, all_g = {}, {}
    for fi, pj in index:
        g = frames[fi]['group']
        all_g[g] = all_g.get(g, 0) + 1
        if frames[fi]['labels'][pj]:
            pos_g[g] = pos_g.get(g, 0) + 1
    w = np.array([1 / math.sqrt(pos_g[frames[fi]['group']]) if frames[fi]['labels'][pj]
                  else 1 / math.sqrt(all_g[frames[fi]['group']]) for fi, pj in index])
    pos = np.array([bool(frames[fi]['labels'][pj]) for fi, pj in index])
    w[pos] *= pos_share / w[pos].sum()
    w[~pos] *= (1 - pos_share) / w[~pos].sum()
    return w


def prepare(frames, color=False):
    for fr in frames:
        gray = render(fr['gray'], fr['polys'], MEASURED_GAINS, center=COLOR_CENTER) if color else fr['gray']
        fr['panels'] = P.FramePanels(gray, fr['polys'])
    return frames


@torch.inference_mode()
def score_frames(model, frames, device, batch=256):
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
        with torch.autocast('cuda', enabled=device.type == 'cuda'):
            out = model(x)
        probs.append((out[0] if isinstance(out, tuple) else out.softmax(1))[:, 1].float().cpu().numpy())
    return np.concatenate(probs), np.array(peers), np.array(ys), np.array(gs)


def fuse(prob, peer, w):
    return w * prob + (1 - w) / (1 + np.exp(-2 * (peer - PEER_CENTER)))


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
    run = args.run_dir or ROOT / f"outputs/training/ir_hotspot_peer_{'final_' if args.final_from else ''}" \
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
    val_real = prepare([dict(f) for f in val_frames])
    val_fake = prepare([dict(f) for f in val_frames], color=True)
    ds = TrainSet(train_frames, args.seed)
    weights = sample_weights(train_frames, ds.index)
    manifest = {'args': {k: str(v) for k, v in vars(args).items()}, 'policy': P.POLICY, 'val_groups': VAL_GROUPS,
                'epochs': epochs, 'peer_center': PEER_CENTER, 'holdout_run': str(args.final_from or ''),
                'train_panels': len(ds), 'train_pos': int(sum(train_frames[fi]['labels'][pj] for fi, pj in ds.index)),
                'val_pos': int(sum(f['labels'].sum() for f in val_frames)),
                'val_panels': int(sum(len(f['labels']) for f in val_frames)),
                'sources_sha256': {str(p.relative_to(ROOT)): sha(p) for p in
                                   (Path(__file__), ROOT / 'inference/detectors/peer_input.py', WEIGHTS, GROUPS)}}
    (run / 'train_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in ('epochs', 'train_panels', 'train_pos', 'val_panels', 'val_pos')}))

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
        if val_frames:
            for name, vf in (('real', val_real), ('fake', val_fake)):
                prob, peer, y, _ = score_frames(model, vf, device)
                row[f'{name}_ap'], row[f'{name}_f1'], _ = curve(prob, y)
            row['select'] = (row['real_ap'] + row['fake_ap']) / 2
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
        sets = {name: score_frames(model, vf, device) for name, vf in (('real', val_real), ('fake', val_fake))}
        options = []
        for w in WEIGHT_GRID:
            cand = np.unique(np.concatenate([fuse(s[0], s[1], w) for s in sets.values()]))
            cand = cand[::max(1, len(cand) // 4000)]
            for thr in cand:
                f1s = [at(fuse(s[0], s[1], w), s[2], thr)['f1'] for s in sets.values()]
                options.append((float(np.mean(f1s)), w, float(thr)))
        score, w, thr = max(options)
        metrics = {}
        for name, s in sets.items():
            fused = fuse(s[0], s[1], w)
            metrics[name] = {'fused_at_threshold': at(fused, s[2], thr),
                             'classifier_ap_bestf1': curve(s[0], s[2])[:2], 'peer_ap_bestf1': curve(s[1], s[2])[:2],
                             'fused_ap_bestf1': curve(fused, s[2])[:2],
                             'per_group': {g: at(fused[s[3] == g], s[2][s[3] == g], thr) for g in sorted(set(s[3]))}}
            np.savez(run / f'val_scores_{name}.npz', prob=s[0], peer=s[1], y=s[2], g=s[3])
        result = {'weight': w, 'threshold': thr, 'peer_center': PEER_CENTER, 'best_epoch': best_epoch,
                  'mean_f1': score, 'metrics': metrics}
    result['policy'] = P.POLICY
    result['weights_sha256'] = sha(run / 'weights/best.pt')
    (run / 'best_threshold.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    status(phase='complete', epochs=epochs)
    print(json.dumps({k: v for k, v in result.items() if k != 'policy'}, indent=1, default=str))
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', type=Path)
    ap.add_argument('--final-from', type=Path, help='holdout run whose best epoch / weight / threshold to reuse')
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--samples', type=int, default=6400, help='weighted samples per epoch')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--device', default='0')
    ap.add_argument('--seed', type=int, default=42)
    train(ap.parse_args())


if __name__ == '__main__':
    main()
