"""Report figures (green = official hotspot label, red = predicted hotspot): Hotspot success/failure cases on the official holdout (G01/G03/G05/G10).

Scores are the stored holdout scores of the holdout runs (labels never used for the deployed
thresholds). Gray route = mean of v2 and synth holdout probabilities at the deployed gray threshold;
color route = bright-halo holdout on official frames rendered to ironbow at its holdout threshold.
Run from the project root: python docs/report/make_case_figures.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.hotspot_peer import train as T  # noqa: E402
OUT = ROOT / 'docs/report/figures'
RUNS = ROOT / 'outputs/training'
GRAY_THR = 0.24249351024627686
COLOR_THR = 0.9445338249206543


def scores():
    v2 = np.load(RUNS / 'ir_hotspot_peer_20261129_004425_local/val_scores_real.npz')
    sy = np.load(RUNS / 'ir_hotspot_peer_synth_20261129_183537_local/val_scores_real.npz')
    co = np.load(RUNS / 'ir_hotspot_peer_bright_halo_holdout_20261203_deep_rim_local/val_scores_real_color.npz')
    assert (v2['y'] == sy['y']).all() and (v2['y'] == co['y']).all()
    return (v2['prob'] + sy['prob']) / 2, co['prob'], v2['y'], v2['g']


def index(frames):
    rows = []
    for fr in frames:
        for i in range(len(fr['polys'])):
            rows.append((fr, i))
    return rows


def crop(fr, i, img, pred, label, title):
    xy = np.asarray(fr['polys'][i], float)
    h, w = img.shape[:2]
    cx, cy = xy.mean(0)
    half = max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1])) * 1.6 + 20
    x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
    x1, y1 = int(min(w, cx + half)), int(min(h, cy + half))
    im = Image.fromarray(img).convert('RGB')
    d = ImageDraw.Draw(im)
    pts = [tuple(p) for p in xy]
    px = max(2, round(1.2 * max(x1 - x0, y1 - y0) / 300))  # about 3-4 px after resizing to 300
    if label:  # official hotspot: thick green
        d.line(pts + [pts[0]], fill=(0, 255, 0), width=2 * px, joint='curve')
    if pred:  # predicted hotspot: red, drawn on top
        d.line(pts + [pts[0]], fill=(255, 0, 0), width=px, joint='curve')
    im = im.crop((x0, y0, x1, y1))
    scale = 300 / max(im.size)
    im = im.resize((round(im.size[0] * scale), round(im.size[1] * scale)), Image.LANCZOS)
    canvas = Image.new('RGB', (320, 360), 'white')
    canvas.paste(im, ((320 - im.size[0]) // 2, 8))
    font = ImageFont.truetype('C:/Windows/Fonts/times.ttf', 15)
    for k, line in enumerate(title.split('\n')):
        ImageDraw.Draw(canvas).text((8, 315 + 18 * k), line, fill='black', font=font)
    return canvas


def main():
    frames = [f for f in T.load_frames() if f['group'] in T.VAL_GROUPS]
    rows = index(frames)
    gray_p, color_p, y, g = scores()
    assert len(rows) == len(y) and all(fr['labels'][i] == y[k] for k, (fr, i) in enumerate(rows))
    color_cache = {}

    def color_img(fr):
        if fr['id'] not in color_cache:
            color_cache[fr['id']] = T.ironbow_rgb(T.color_index(fr['gray'], fr['polys'], 1., 99.9, 1.5), fr['gray'] < 3, 85)
        return color_cache[fr['id']]

    picks = []
    rng = np.random.default_rng(0)

    def take(mask, route, n, kind):
        idx = np.flatnonzero(mask)
        # prefer different frames and groups
        seen, out = set(), []
        for k in rng.permutation(idx):
            fid = rows[k][0]['id']
            if fid in seen:
                continue
            seen.add(fid)
            out.append(k)
            if len(out) == n:
                break
        picks.extend((k, route, kind) for k in out)

    gp, cp = gray_p >= GRAY_THR, color_p >= COLOR_THR
    for grp in ('G01', 'G03'):
        take(y & gp & (g == grp), 'gray', 1, 'TP')
    take(y & cp & (g == 'G03'), 'color', 1, 'TP')
    take(~y & gp, 'gray', 2, 'FP')
    take(y & ~cp & (g == 'G01'), 'color', 1, 'FN')
    take(~y & cp, 'color', 1, 'FP')

    summary = {'gray': {'tp': int((y & gp).sum()), 'fp': int((~y & gp).sum()), 'fn': int((y & ~gp).sum())},
               'color': {'tp': int((y & cp).sum()), 'fp': int((~y & cp).sum()), 'fn': int((y & ~cp).sum())},
               'cases': []}
    tiles = {'success': [], 'failure': []}
    for n, (k, route, kind) in enumerate(picks):
        fr, i = rows[k]
        p = float(gray_p[k] if route == 'gray' else color_p[k])
        img = fr['gray'] if route == 'gray' else color_img(fr)
        title = f"{kind} | {fr['id']} panel {i} | {fr['group']}\n{route} route  p={p:.3f}"
        tile = crop(fr, i, img, p >= (GRAY_THR if route == 'gray' else COLOR_THR), bool(y[k]), title)
        tiles['success' if kind == 'TP' else 'failure'].append(tile)
        summary['cases'].append({'kind': kind, 'frame': fr['id'], 'panel': i, 'group': fr['group'],
                                 'route': route, 'prob': round(p, 4), 'label': bool(y[k])})
    for name, ts in tiles.items():
        sheet = Image.new('RGB', (320 * len(ts), 360), 'white')
        for j, t in enumerate(ts):
            sheet.paste(t, (320 * j, 0))
        sheet.save(OUT / f'hotspot_{name}_cases.png')
    (OUT / 'hotspot_cases.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
