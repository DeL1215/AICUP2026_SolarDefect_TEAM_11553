"""Bind several peer Hotspot classifiers into one ensemble run (mean of softmax probabilities).

python -m training.hotspot_peer.ensemble --holdout <run> <run> ... --final <run> <run> ...

With --tta every member averages the 8 flips/rot90 views (best_threshold.json "tta": inference does the same).
The threshold is chosen on the holdout members (same order as --final) with the four validation sets
of hotspot_peer.train (max mean F1); the ensemble used for inference consists of the final members.
Output: outputs/training/ir_hotspot_peer_ensemble_<timestamp>_local/{ensemble.json, best_threshold.json,
train_manifest.json, val_scores.json}.
"""
import argparse, json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from inference.detectors import peer_input as P
from training.hotspot_peer import train as T

ROOT = T.ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--holdout', nargs='+', type=Path, required=True)
    ap.add_argument('--final', nargs='+', type=Path, required=True)
    ap.add_argument('--device', default='0')
    ap.add_argument('--tta', action='store_true', help='average the 8 flips/rot90 views (inference does the same)')
    args = ap.parse_args()
    if len(args.holdout) != len(args.final):
        raise ValueError('--holdout and --final need the same members in the same order')
    for run in [*args.holdout, *args.final]:
        meta = json.loads((run / 'best_threshold.json').read_text(encoding='utf-8'))
        if meta['policy'] != json.loads(json.dumps(P.POLICY)) or meta['weights_sha256'] != T.sha(run / 'weights/best.pt'):
            raise ValueError(f'Member does not match the current input policy or its weights: {run}')

    frames = T.load_frames()
    val = [f for f in frames if f['group'] in T.VAL_GROUPS]
    synth = T.synthetic_val(val, 42)
    sets = {'real': T.prepare([dict(f) for f in val]), 'real_color': T.prepare([dict(f) for f in val], color=True),
            'synthetic': T.prepare([dict(f) for f in synth]), 'synthetic_color': T.prepare([dict(f) for f in synth], color=True)}
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() and args.device != 'cpu' else 'cpu')
    probs, labels, groups = {s: [] for s in sets}, {}, {}
    for run in args.holdout:
        model = torch.load(run / 'weights/best.pt', weights_only=False).to(device)
        for name, vf in sets.items():
            p, _, y, g = T.score_frames(model, vf, device, tta=args.tta)
            probs[name].append(p); labels[name], groups[name] = y, g
        del model
    mean = {s: np.mean(probs[s], 0) for s in sets}
    cand = np.unique(np.concatenate(list(mean.values())))
    cand = cand[::max(1, len(cand) // 4000)]
    score, thr = max((float(np.mean([T.at(mean[s], labels[s], t)['f1'] for s in sets])), float(t)) for t in cand)
    metrics = {s: {'at_threshold': T.at(mean[s], labels[s], thr), 'ap_bestf1': T.curve(mean[s], labels[s])[:2],
                   'members_ap': [T.curve(p, labels[s])[0] for p in probs[s]],
                   'per_group': {g: T.at(mean[s][groups[s] == g], labels[s][groups[s] == g], thr)
                                 for g in sorted(set(groups[s]))}} for s in sets}

    out = ROOT / f'outputs/training/ir_hotspot_peer_ensemble_{datetime.now():%Y%m%d_%H%M%S}_local'
    out.mkdir(parents=True)
    members = [{'run': str(run.resolve()), 'weights': str((run / 'weights/best.pt').resolve()),
                'weights_sha256': T.sha(run / 'weights/best.pt')} for run in args.final]
    (out / 'ensemble.json').write_text(json.dumps({'combine': 'mean softmax probability', 'members': members},
                                                  indent=2), encoding='utf-8')
    manifest = {'policy': P.POLICY, 'scheme': 'peer ensemble', 'tta': args.tta, 'holdout_members': [str(r.resolve()) for r in args.holdout],
                'final_members': members, 'threshold_method': 'holdout members, max mean F1 over the four validation sets',
                'sources_sha256': {str(p.relative_to(ROOT)): T.sha(p) for p in
                                   (Path(__file__), Path(T.__file__), ROOT / 'inference/detectors/peer_input.py')}}
    (out / 'train_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    result = {'weight': 1.0, 'threshold': thr, 'tta': args.tta, 'peer_center': T.PEER_CENTER, 'mean_f1': score, 'metrics': metrics,
              'policy': P.POLICY, 'weights_sha256': T.sha(out / 'ensemble.json')}
    (out / 'best_threshold.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(out)
    print(json.dumps({'threshold': thr, 'mean_f1': score,
                      **{s: {k: metrics[s]['at_threshold'][k] for k in ('tp', 'fp', 'fn', 'f1')} for s in sets}}, indent=1))


if __name__ == '__main__':
    main()
