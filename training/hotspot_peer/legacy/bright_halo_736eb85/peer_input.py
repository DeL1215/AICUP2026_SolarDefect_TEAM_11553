"""Frame-relative ("peer") IR panel input shared by Hotspot training and inference.

Each panel crop is expressed relative to its own frame:
    value = (pixel - panel p50) / C,  C = median over the frame's panels of (p99 - p50)
so a camera's contrast span (gray ~1x, ironbow color ~3x) cancels out. Color images are
inverted from the ironbow palette back to a thermal level (see to_gray).
"""
import cv2
import numpy as np
from PIL import Image

SIZE = 128
MARGIN = .15
CLIP = (-3., 10.)
C_FLOOR = 3.
MIN_PIXELS = 30
POLICY = {'scheme': 'ir_hotspot_peer_relative_v2', 'size': SIZE, 'margin': MARGIN, 'clip': CLIP,
          'c_floor': C_FLOOR, 'gray': 'native gray unchanged; ironbow color -> palette index (64^3 nearest table)',
          'value': '(x - panel p50) / median_frame(p99 - p50); outside polygon 0',
          'channels': '[value/4, value/4, polygon mask]', 'stats_pixels': 'polygon eroded 3x3'}
# v3 (2026-12-01): the duplicated second channel carries the panel's heat relative to its NEIGHBOURS nearest panels,
# so a uniformly hotter module (open circuit / bypass diode) is visible; a row warmed by the scene cancels out.
NEIGHBOURS = 6
POLICY_NEIGHBOUR = {**POLICY, 'scheme': 'ir_hotspot_peer_relative_v3_neighbour', 'neighbours': NEIGHBOURS,
                    'channels': '[value/4, (x - median p50 of the 6 nearest panels) / C / 4, polygon mask]'}

# Ironbow keypoints sampled from the 200 colored Test IR frames (cold -> hot).
IRONBOW_KEYS = np.array([[6, 0, 12], [36, 1, 85], [61, 1, 120], [86, 1, 136], [110, 2, 139], [133, 3, 138],
                         [152, 10, 147], [169, 18, 147], [185, 27, 137], [199, 38, 123], [212, 51, 106],
                         [223, 65, 87], [233, 80, 69], [242, 97, 50], [249, 115, 31], [252, 137, 13],
                         [252, 161, 4], [252, 186, 5], [252, 211, 28], [252, 235, 80], [250, 245, 150],
                         [248, 248, 200], [248, 248, 248]], np.float64)


def ironbow_lut():
    """256 x 3 RGB palette by arc length along the keypoints."""
    seg = np.linalg.norm(np.diff(IRONBOW_KEYS, axis=0), axis=1)
    pos = np.concatenate([[0], np.cumsum(seg)]) / seg.sum() * 255
    return np.stack([np.interp(np.arange(256), pos, IRONBOW_KEYS[:, c]) for c in range(3)], 1)


def luminance(rgb):
    return rgb @ np.array([.299, .587, .114])


_INVERSE = None


def _inverse_table():
    """64^3 RGB bins -> nearest ironbow index (built once, ~0.3 s)."""
    global _INVERSE
    if _INVERSE is None:
        lut = ironbow_lut().astype(np.float32)
        centers = (np.stack(np.meshgrid(*[np.arange(64)] * 3, indexing='ij'), -1).reshape(-1, 3) * 4 + 2.).astype(np.float32)
        table = np.empty(len(centers), np.uint8)
        for i in range(0, len(centers), 32768):
            c = centers[i:i + 32768]
            d = (c * c).sum(1, keepdims=True) - 2 * c @ lut.T + (lut * lut).sum(1)
            table[i:i + 32768] = d.argmin(1)
        _INVERSE = table.reshape(64, 64, 64)
    return _INVERSE


def is_color(rgb):
    a = rgb.astype(np.int16)
    m = a.max(2) > 10
    return bool(m.any() and (np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2]))[m].mean() > 5)


def rgb_to_index(rgb):
    """Ironbow color -> palette index (thermal level); near-black background stays 0."""
    q = rgb >> 2
    out = _inverse_table()[q[..., 0], q[..., 1], q[..., 2]]
    out[rgb.max(2) < 10] = 0
    return out


def to_gray(image: Image.Image) -> np.ndarray:
    """uint8 thermal-level frame: native gray kept; ironbow color inverted to its palette index.

    Luminance is not used for color: stretched color frames put hotspots in the white end of the
    palette where luminance is compressed, which reverses the hotspot ranking (Val ablation AP .72 -> .04).
    """
    rgb = np.asarray(image.convert('RGB'))
    return rgb_to_index(rgb) if is_color(rgb) else rgb[..., 0].copy()


class FramePanels:
    """Per-frame cache: uint8 crops, polygon masks and eroded stats pixels for every panel."""

    def __init__(self, gray, polygons):
        h, w = gray.shape
        self.items = []
        self.centers = np.array([np.mean(np.asarray(p, np.float64), 0) for p in polygons]).reshape(-1, 2)
        for points in polygons:
            xy = np.asarray(points, np.float64)
            x0, y0 = xy.min(0)
            x1, y1 = xy.max(0)
            mx, my = (x1 - x0) * MARGIN + 2, (y1 - y0) * MARGIN + 2
            left, top = int(max(0, np.floor(x0 - mx))), int(max(0, np.floor(y0 - my)))
            right, bottom = int(min(w, np.ceil(x1 + mx) + 1)), int(min(h, np.ceil(y1 + my) + 1))
            if right - left < 2 or bottom - top < 2:
                self.items.append(None)
                continue
            mask = np.zeros((bottom - top, right - left), np.uint8)
            cv2.fillPoly(mask, [np.rint(xy - [left, top]).astype(np.int32)], 1)
            inner = cv2.erode(mask, np.ones((3, 3), np.uint8))
            crop = gray[top:bottom, left:right]
            pixels = crop[inner > 0] if inner.sum() >= MIN_PIXELS else crop[mask > 0]
            if pixels.size == 0:
                self.items.append(None)
                continue
            self.items.append({'crop': crop.copy(), 'mask': mask, 'pixels': pixels.copy()})

    def stats(self, lut=None):
        """Per-panel p50 / p99-p50 after an optional pointwise LUT, plus the frame scale C."""
        p50, spread = [], []
        for it in self.items:
            if it is None:
                p50.append(np.nan); spread.append(np.nan)
                continue
            v = it['pixels'] if lut is None else lut[it['pixels']]
            a, b = np.percentile(v, [50, 99])
            p50.append(a); spread.append(b - a)
        spread = np.asarray(spread, np.float64)
        valid = spread[np.isfinite(spread)]
        c = max(float(np.median(valid)) if valid.size else C_FLOOR, C_FLOOR)
        return np.asarray(p50), spread, c

    def neighbour_ref(self, p50):
        """Per panel: median p50 of its NEIGHBOURS nearest valid panels (its own p50 when it has none)."""
        valid = np.where(np.isfinite(p50))[0]
        ref = np.array(p50, np.float64)
        for j in range(len(p50)):
            others = valid[valid != j]
            if len(others):
                near = others[np.argsort(np.linalg.norm(self.centers[others] - self.centers[j], axis=1))[:NEIGHBOURS]]
                ref[j] = np.median(p50[near])
        return ref

    def tensor(self, index, p50, c, lut=None, ref=None):
        """float32 (3, SIZE, SIZE) input for one panel; ref (neighbour_ref) selects the v3 second channel."""
        it = self.items[index]
        crop = it['crop'].astype(np.float32) if lut is None else lut[it['crop']].astype(np.float32)
        value = np.clip((crop - p50[index]) / c, *CLIP)
        value[it['mask'] == 0] = 0.
        second = value
        if ref is not None:
            second = np.clip((crop - ref[index]) / c, *CLIP)
            second[it['mask'] == 0] = 0.
        return letterbox(np.stack([value / 4, second / 4, it['mask'].astype(np.float32)], -1))


def letterbox(arr):
    h, w = arr.shape[:2]
    s = SIZE / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((SIZE, SIZE, 3), np.float32)
    top, left = (SIZE - nh) // 2, (SIZE - nw) // 2
    out[top:top + nh, left:left + nw] = arr
    return out.transpose(2, 0, 1)


def peer_feature(spread, c):
    """Label-free score: panel (p99-p50) relative to the frame median."""
    return np.nan_to_num(spread / c, nan=0.)


def hotspot_probability(model, x, tta=False):
    """P(hotspot) for a batch of peer tensors (N, 3, SIZE, SIZE); tta averages the 8 flips / 90-degree
    rotations the classifier was trained with. Shared by inference and threshold selection."""
    import torch
    views = [torch.rot90(v, k, (2, 3)) for v in (x, x.flip(3)) for k in range(4)] if tta else [x]
    probs = []
    for v in views:
        with torch.autocast('cuda', enabled=v.device.type == 'cuda'):
            out = model(v)
        probs.append((out[0] if isinstance(out, tuple) else out.softmax(1))[:, 1].float())
    return torch.stack(probs).mean(0)
