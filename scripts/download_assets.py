"""Download the model weights and the final submission from the GitHub release, place them at the
paths the pipeline expects, and verify every SHA-256.

Run from the repository root:  python scripts/download_assets.py [--include-holdout]
"""
import argparse
import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# AICUP_ASSET_BASE overrides the source (e.g. a file:/// URL of a local mirror ending in /)
RELEASE = os.environ.get('AICUP_ASSET_BASE', 'https://github.com/DeL1215/AICUP2026_SolarDefect_TEAM_11553/releases/download/v1.0-final/')

# asset name -> (destination, sha256, needed for the final inference)
ASSETS = {
    'eo_panel_20261116_035130_local.pt': ('outputs/training/eo_panel_20261116_035130_local/weights/best.pt',
                                          'c6dcc6b06f225abc3fdc54db8b759bdc6276ceb07ab0bcebd13eac67687e70d4', True),
    'ir_panel_20261121_110507_local.pt': ('outputs/training/ir_panel_20261121_110507_local/weights/best.pt',
                                          '731f5a7e49079cab0671dc13b8bf0577c731ed1295d0934820d670648a160e56', True),
    'eo_crack_20261013_01.pt': ('outputs/training/eo_crack_20261013_01/weights/best.pt',
                                '74d03b2b1fd7314dd83cf995a6f5b1bb546e221f2eb99c74b4ac962b81dd4455', True),
    'ir_hotspot_peer_final_20261129_010305_local.pt': (
        'outputs/training/ir_hotspot_peer_final_20261129_010305_local/weights/best.pt',
        '573fb7bfe850f856c168e2ddc2bdbc1d1072630857c37c5977288398eafe2e43', True),
    'ir_hotspot_peer_synth_final_20261129_201337_local.pt': (
        'outputs/training/ir_hotspot_peer_synth_final_20261129_201337_local/weights/best.pt',
        'f5cf10c927a127e24c439dcdeab866ab85f6e26a106409021eea01762394313f', True),
    'ir_hotspot_peer_bright_halo_final_20261203_deep_rim_local.pt': (
        'outputs/training/ir_hotspot_peer_bright_halo_final_20261203_deep_rim_local/weights/best.pt',
        'd9f757261474d709cda81edaaf495cf653dbbe28e0dedf0b0bf7e91bc11cbe3b', True),
    'submission_20261203_bright_halo_deep_rim.json': (
        'outputs/predictions/submission_20261203_bright_halo_deep_rim/submission.json',
        '1c2c6bac651052f74b69db0ac2bf6d8d156750e1308941291244f515ad6533fb', True),
    # training base models (ImageNet / COCO pretrained, from Ultralytics)
    'yolo26l-seg.pt': ('weights/base_models/yolo26l-seg.pt',
                       '636024306410afa1732692322fba57d22ea2b1c2f07613fcee131a93d7dd380c', False),
    'yolo26l-cls.pt': ('weights/base_models/yolo26l-cls.pt',
                       '7a3aebb7de6f5d79f0153da627a5f68bd3d7df30e648c0fdb7f9217986ee129e', False),
    # holdout checkpoints: only for re-checking holdout metrics and epoch selection
    'ir_hotspot_peer_20261129_004425_local.pt': (
        'outputs/training/ir_hotspot_peer_20261129_004425_local/weights/best.pt',
        '9a47e9c188595fdb5d8d29b9ad36e2061605dca0c54704f37c5f6b75efc4a62b', None),
    'ir_hotspot_peer_synth_20261129_183537_local.pt': (
        'outputs/training/ir_hotspot_peer_synth_20261129_183537_local/weights/best.pt',
        '87fbc443ad0a1f16629395a6dea50ebe2cd29a528b713fee5ff64103d68033b8', None),
    'ir_hotspot_peer_bright_halo_holdout_20261203_deep_rim_local.pt': (
        'outputs/training/ir_hotspot_peer_bright_halo_holdout_20261203_deep_rim_local/weights/best.pt',
        'ddd226c937cf77fae434735c620c9e415cf84912ac595ce7169d2c68dc101312', None),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--include-holdout', action='store_true', help='also fetch the three holdout checkpoints')
    args = ap.parse_args()
    for name, (dest, digest, needed) in ASSETS.items():
        if needed is None and not args.include_holdout:
            continue
        path = ROOT / dest
        if path.exists() and sha256(path) == digest:
            print(f'ok      {dest}')
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.part')
        with urllib.request.urlopen(RELEASE + name) as r, open(tmp, 'wb') as f:
            shutil.copyfileobj(r, f)
        if sha256(tmp) != digest:
            tmp.unlink()
            raise SystemExit(f'SHA-256 mismatch for {name}')
        tmp.replace(path)
        print(f'fetched {dest}')


if __name__ == '__main__':
    main()
