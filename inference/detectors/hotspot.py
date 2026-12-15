"""IR Hotspot detector: classifies each detected IR panel and outputs the panel polygon.

PeerHotspotDetector is the frame-relative classifier (training/hotspot_peer/train.py).
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..run_state import file_digest
from ..submission import Detection
from .ir_input import grayscale_hotspot_source
from .yolo import YoloSegmentationDetector

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def bound_path(value):
    """Weights path recorded in a deployment JSON. Paths written on the training machine (absolute,
    Windows separators) are remapped to this checkout from their outputs/ segment; the SHA-256 next
    to each path still binds the exact file."""
    path = Path(str(value).replace('\\', '/'))
    if path.exists():
        return path
    parts = path.parts
    if 'outputs' in parts:
        return PROJECT_ROOT.joinpath(*parts[parts.index('outputs'):])
    return PROJECT_ROOT / path


class PeerEnsemble(torch.nn.Module):
    """Mean of the members' softmax probabilities; returns (probabilities, None) like a YOLO classifier."""

    def __init__(self, members):
        super().__init__()
        self.members = torch.nn.ModuleList(members)

    def forward(self, x):
        probs = [(out[0] if isinstance(out, tuple) else out.softmax(1)) for out in (m(x) for m in self.members)]
        return torch.stack(probs).mean(0), None


def hotspot_run_dir(weights):
    """Run directory of a bound Hotspot model: weights/best.pt, or ensemble.json of a peer ensemble."""
    weights = Path(weights).resolve()
    return weights.parent if weights.name == 'ensemble.json' else weights.parent.parent


def _device(value):
    return torch.device('cpu' if value == 'cpu' else 'cuda:' + str(value).removeprefix('cuda:'))


class PeerHotspotDetector(YoloSegmentationDetector):
    """Frame-relative classifier; threshold, fusion weight and policy from best_threshold.json.

    Panels: gray80 IR input. Hotspot input: native gray, or ironbow color inverted to its palette
    index, then (x - panel p50) / frame median(p99 - p50) via peer_input (shared with training).
    Optional best_threshold.json "color": {weights, weights_sha256, threshold}: color IR frames use that
    single model and threshold instead (gray frames keep the bound model and threshold).
    """

    def __init__(self, settings):
        from . import peer_input
        run = hotspot_run_dir(settings.yolo_ir_hotspot_weights)
        self.peer_meta = json.loads((run / 'best_threshold.json').read_text(encoding='utf-8'))
        policy = json.loads(json.dumps(peer_input.POLICY))
        if self.peer_meta['policy'] != policy or \
                self.peer_meta['threshold'] != settings.yolo_ir_hotspot_conf:
            raise ValueError('Peer Hotspot detector requires the bound policy and exact threshold')
        self.color_meta = self.peer_meta.get('color')
        if self.color_meta and (self.color_meta.get('policy', policy) != policy or self.color_meta.get('warmth_beta')):
            raise ValueError('Retired color Hotspot policy. Use the source snapshot for that experiment.')
        self._color_model = None
        super().__init__(settings)

    def _color_route(self):
        """Model for color IR frames, bound by its SHA-256 in best_threshold.json (the bound ensemble itself when
        the color route names the same weights)."""
        if self._color_model is None:
            path = bound_path(self.color_meta['weights'])
            if path.resolve() == Path(self.settings.yolo_ir_hotspot_weights).resolve():
                self._color_model = self._models[path.resolve()]
                return self._color_model
            if file_digest(path) != self.color_meta['weights_sha256']:
                raise ValueError(f'Peer color-route weights changed: {path}')
            device = _device(self.settings.yolo_device)
            self._color_model = torch.load(path, weights_only=False, map_location=device).float().eval()
        return self._color_model

    def _load_model(self, path):
        resolved = Path(path).resolve()
        if resolved != Path(self.settings.yolo_ir_hotspot_weights).resolve():
            return super()._load_model(path)
        if resolved not in self._models:
            if file_digest(resolved) != self.peer_meta['weights_sha256']:
                raise ValueError('Peer Hotspot weights differ from best_threshold.json')
            device = _device(self.settings.yolo_device)
            if resolved.suffix == '.json':  # ensemble: every member is bound by its own SHA-256
                members = []
                for member in json.loads(resolved.read_text(encoding='utf-8'))['members']:
                    path = bound_path(member['weights'])
                    if file_digest(path) != member['weights_sha256']:
                        raise ValueError(f'Peer ensemble member changed: {path}')
                    members.append(torch.load(path, weights_only=False, map_location=device).float())
                self._models[resolved] = PeerEnsemble(members).to(device).eval()
            else:
                self._models[resolved] = torch.load(resolved, weights_only=False, map_location=device).float().eval()
        return self._models[resolved]

    @staticmethod
    def _require_single_class(model, name):
        if name == 'ir_hotspot':
            return  # torch module bound by SHA-256 in _load_model
        YoloSegmentationDetector._require_single_class(model, name)

    @torch.inference_mode()
    def peer_scores(self, gray, polygons, color=False):  # noqa: C901
        from . import peer_input
        frame = peer_input.FramePanels(gray, polygons)
        p50, spread, c = frame.stats()
        peer = peer_input.peer_feature(spread, c)
        valid = [j for j, item in enumerate(frame.items) if item is not None]
        prob = np.zeros(len(polygons))
        model = self._color_route() if color and self.color_meta else \
            self._models[Path(self.settings.yolo_ir_hotspot_weights).resolve()]
        device = next(model.parameters()).device
        for start in range(0, len(valid), 256):
            chunk = valid[start:start + 256]
            x = torch.from_numpy(np.stack([frame.tensor(j, p50, c) for j in chunk])).to(device)
            prob[chunk] = peer_input.hotspot_probability(model, x, self.peer_meta.get('tta', False)).cpu().numpy()
        w, center = self.peer_meta['weight'], self.peer_meta['peer_center']
        fused = w * prob + (1 - w) / (1 + np.exp(-2 * (peer - center)))
        self._debug_frame = (frame, p50, c, [tuple(map(tuple, p)) for p in polygons])
        return [float(fused[j]) if j in valid else None for j in range(len(polygons))]

    def anomaly_debug_crop(self, source, detection):
        """The exact peer-normalized model input of this hotspot (last detected frame)."""
        frame, p50, c, keys = self._debug_frame
        j = keys.index(tuple(map(tuple, detection.points)))
        value = frame.tensor(j, p50, c)[0] * 4  # back to (x - p50) / C, clipped to [-3, 10]
        return Image.fromarray(np.rint(np.clip((value + 3) / 13, 0, 1) * 255).astype(np.uint8)).convert('RGB')

    def _ir_view(self, image_path):
        """Panels, palette-index frame, color flag and single-frame scores of one IR image."""
        from . import peer_input
        spec = next(s for s in self.specs if s.modality == 'IR')
        with Image.open(image_path) as original:
            panel_input = grayscale_hotspot_source(original, .8)
            gray = peer_input.to_gray(original)
            is_color = peer_input.is_color(np.asarray(original.convert('RGB')))
        color = bool(self.color_meta) and is_color
        panels = self._detect_panels(panel_input, spec)
        scores = self.peer_scores(gray, [p.points for p in panels], color) if panels else []
        return {'panels': panels, 'gray': gray, 'color': is_color, 'route_color': color,
                'polys': [p.points for p in panels], 'probs': scores}

    def detect(self, image_path, modality):
        if modality != 'IR':
            return super().detect(image_path, modality)
        spec = next(s for s in self.specs if s.modality == 'IR')
        view = self._ir_view(image_path)
        panels, scores = view['panels'], view['probs']
        threshold = self.color_meta['threshold'] if view['route_color'] else spec.anomaly_conf
        anomalies = [Detection(label='hotspot', points=p.points) for p, s in zip(panels, scores, strict=True)
                     if s is not None and s >= threshold]
        return [*panels, *anomalies]
