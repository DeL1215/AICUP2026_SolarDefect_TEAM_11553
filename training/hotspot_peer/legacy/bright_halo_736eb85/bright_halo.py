"""Bright Ironbow hotspot augmentation shared by the approved preview and training."""

import cv2
import numpy as np
from PIL import Image

from inference.detectors import peer_input as P

DRAW_SHARE = .02
PALE_NORMAL_RATE = .20
ATTEMPTS = 5
SPEC = {'draw_share': DRAW_SHARE, 'double_rate': .10, 'single_strip_rate': .34,
        'strip_half_length': (.075, .22), 'rail_fraction_of_strip': (.43, .82),
        'deep_rim_patch_rate': .16, 'deep_rim_palette_index': (4., 29.),
        'minimum_panel_short': 25., 'maximum_attempts': ATTEMPTS,
        'pale_rate_among_replacement_normals': PALE_NORMAL_RATE, 'jpeg': 95}


def source_texture(raw, mask, edge_bands=False):
    weights = mask.astype(np.float32)
    raw = raw.astype(np.float32)

    def blur(sigma):
        total = cv2.GaussianBlur(weights, (0, 0), sigma)
        return cv2.GaussianBlur(raw * weights, (0, 0), sigma) / np.maximum(total, .01)

    middle = blur(1.05)
    coarse = blur(3.6)
    detail = .8 * (raw - middle) + .88 * (middle - coarse)
    if edge_bands:
        detail += .60 * (coarse - blur(8.))
    scale = max(1., float(np.percentile(np.abs(detail[mask]), 90)))
    strength, lo, hi = (19., -27., 23.) if edge_bands else (12.5, -18., 16.)
    return np.clip(detail * min(4.6, strength / scale), lo, hi)


def board_edge_falloff(u, v, short, long, texture, rng):
    # Cooler strips extend inward from panel edges, with differing widths and colors.
    width = max(2.1 / long, rng.uniform(.060, .105))
    roughness = .12 * np.sin(u * np.pi * rng.uniform(1.5, 3.)) + .11 * texture / 20.
    near = np.exp(-np.maximum(v, 0.) / (width * (.92 + roughness)))
    far = np.exp(-np.maximum(1. - v, 0.) / (width * rng.uniform(.65, 1.1) * (1. + roughness)))
    warm_side = u if rng.random() < .5 else 1. - u
    long_edge = np.exp(-np.maximum(warm_side, 0.) / max(1.8 / short, rng.uniform(.030, .067)))
    strength = np.maximum.reduce((near * rng.uniform(.85, 1.), far * rng.uniform(.62, 1.),
                                  long_edge * rng.uniform(.47, .86)))
    return strength, rng.uniform(82., 115.) + .60 * texture


def ring_fields(u, v, cells, opening, short, long, jx, jy, rng):
    cores, rims = [], []
    for index, (x, y, width, height, strength) in enumerate(cells):
        dx, dy = (u - x - jx) / (width * .5), (v - y - jy) / (height * .5)
        dx = dx + rng.uniform(-.13, .13) * dy + .06 * np.sin(dy * 2)
        power = rng.uniform(3.2, 4.65)
        distance = (np.abs(dx) ** power + np.abs(dy) ** power) ** (1. / power)
        angle = np.arctan2(dy, dx)
        angle_to_opening = (angle - opening[1] - index * .31 + np.pi) % (2 * np.pi) - np.pi
        arc = np.clip((np.abs(angle_to_opening) - opening[0] / 2) / .41, 0., 1.) if opening[0] else 1.
        width_in_radius = max(.19, 2.3 / (short * width), 2.15 / (long * height))
        width_in_radius *= 1. + .12 * np.cos(angle * 3 + .7)
        ring = np.exp(-.5 * ((distance - .97) / width_in_radius) ** 2)
        rims.append(strength * arc * ring)
        inner = np.clip((.93 - distance) / .49, 0., 1.)
        cores.append(strength * inner * inner * (3. - 2. * inner))
    core = np.maximum.reduce(cores)
    rim = np.maximum.reduce(rims) * (1. - .87 * core)
    return core, rim


def external_white_glow(u, v, cells, jx, jy, rng):
    """Uneven patches of highlight outside the cool rim."""
    glow = np.zeros_like(u)
    for x, y, width, height, strength in cells:
        dx = 2. * (u - x - jx) / width
        dy = 2. * (v - y - jy) / height
        outside = np.clip(((np.abs(dx)**3.7 + np.abs(dy)**3.7)**(1/3.7) - .99) / .33, 0., 1.)
        inward = np.pi if x > .65 else 0.
        main_angle = inward + rng.uniform(-1.02, 1.02)
        for i in range(2):
            angle = main_angle + i * rng.choice((-1., 1.)) * rng.uniform(.62, 1.26)
            reach = rng.uniform(1.32, 1.72)
            x0, y0 = reach * np.cos(angle), reach * np.sin(angle)
            plume = np.exp(-.5 * ((dx - x0) / rng.uniform(.49, .87))**2
                           - .5 * ((dy - y0) / rng.uniform(.55, .94))**2)
            amount = rng.uniform(.62, .93) if i == 0 else rng.uniform(.25, .63)
            glow = np.maximum(glow, strength * outside * amount * plume)
    return glow


def open_strip_fields(u, v, x, y, short, rng, half_length=.143, rail_half_length=.094, width=.064):
    dy = v - y
    center = x + rng.uniform(-.115, .115) * dy + .007 * np.sin(dy * 15)
    core = np.exp(-.5 * ((u - center) / width)**4 - .5 * (dy / half_length)**4)
    # There is no dark return at the ends or a second edge opposite the rail.
    rail = np.exp(-.5 * ((u - center + .084) / max(.024, .88 / short))**2
                  - .5 * ((dy + .012) / rail_half_length)**4)
    ends = []
    for shift, extent, strength in ((-half_length * (.142 / .143), .078, .81), (half_length * (.139 / .143), .090, .87)):
        end_x = center + rng.uniform(-.035, .016)
        ends.append(strength * np.exp(-.5 * ((u - end_x) / .12)**2
                                      - .5 * ((dy - shift) / extent)**2))
    return core, rail, np.maximum.reduce(ends)


def shape_fields(u, v, short, long, rng):
    x = rng.uniform(.71, .91) if rng.random() < .76 else rng.uniform(.25, .70)
    y = rng.uniform(.23, .77)
    double = rng.random() < SPEC['double_rate']
    if not double and rng.random() < SPEC['single_strip_rate']:
        half_length = rng.uniform(*SPEC['strip_half_length'])
        y = float(np.clip(y, half_length + .12, .88 - half_length))
        rail_half_length = half_length * rng.uniform(*SPEC['rail_fraction_of_strip'])
        return open_strip_fields(u, v, x, y, short, rng, half_length, rail_half_length, rng.uniform(.045, .079))
    cells = [(x, y, rng.uniform(.188, .273), rng.uniform(.119, .172), 1.)]
    if double:
        other_y = y + (-1 if y > .50 else 1) * rng.uniform(.13, .28)
        cells.append((float(np.clip(x + rng.uniform(-.10, .07), .18, .94)), other_y,
                      rng.uniform(.152, .224), rng.uniform(.099, .153), rng.uniform(.86, 1.)))
    opening = (0. if rng.random() < .46 else rng.uniform(.55, 1.70), rng.uniform(-np.pi, np.pi))
    core, rim = ring_fields(u, v, cells, opening, short, long, 0., 0., rng)
    glow = external_white_glow(u, v, cells, 0., 0., rng) if rng.random() < .82 else np.zeros_like(u)
    return core, rim, glow


def render(gray, polys, panel, rng, normal_only, *, panel_frame, panel_mask, color_index, ironbow_rgb):
    """Render a textured Ironbow panel and keep only visible positive transformations."""
    points = np.asarray(polys[panel], float)
    origin, a, b = panel_frame(points)
    short, long = np.linalg.norm(a), np.linalg.norm(b)
    if short < SPEC['minimum_panel_short']:
        return None
    x0, y0 = np.maximum(0, np.floor(points.min(0)).astype(int))
    x1, y1 = np.minimum(gray.shape[::-1], np.ceil(points.max(0)).astype(int) + 1)
    roi = np.s_[y0:y1, x0:x1]
    raw = gray[roi]
    mask = panel_mask(raw.shape, [points - [x0, y0]]).astype(bool) & (raw >= 3)
    if mask.sum() < 100:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    u, v = np.moveaxis((np.stack((xx, yy), -1) - origin) @ np.linalg.inv(np.stack((a, b), 1)).T, -1, 0)
    if rng.random() < .5:
        u = 1. - u
    if rng.random() < .5:
        v = 1. - v
    us = u + rng.uniform(-.11, .11) * (v - .5) + rng.uniform(-.017, .017) * np.sin(v * np.pi * 2)
    vs = v + rng.uniform(-.065, .065) * (u - .5)
    texture = source_texture(raw, mask, edge_bands=True)
    center = rng.uniform(.22, .42)
    if rng.random() < .22:
        center = 1. - center
    width, length = rng.uniform(.39, .57), rng.uniform(.40, .68)
    across = (us - center - rng.uniform(-.26, .32) * (vs - .5)) / (width + .07 * np.sin(vs * np.pi))
    along = (vs - rng.uniform(.37, .61)) / length
    broad = np.exp(-.55 * np.abs(across)**2.2 - .40 * np.abs(along)**2.3)
    cool_end = rng.uniform(9., 29.) * np.maximum(0., (vs - rng.uniform(.57, .76)) / .38)**1.6
    ambient = rng.uniform(158., 177.) - cool_end
    background = np.minimum(ambient + rng.uniform(77., 99.) * broad, 242.) + 1.10 * texture
    edge_strength, edge_level = board_edge_falloff(u, v, short, long, texture, rng)
    if normal_only:
        board = background - edge_strength * np.maximum(background - edge_level, 0.)
    else:
        core, rim, glow = shape_fields(us, vs, short, long, rng)
        pale_core = np.clip(rng.uniform(253., 255.) + .51 * texture, 0., 255.)
        board = background + np.minimum(1., core * 1.22) * np.maximum(pale_core - background, 0.)
        board += glow * np.maximum(252. + .53 * texture - board, 0.)
        rim_weight = np.clip((rim - .15) / .78, 0., 1.)**.72
        board -= .93 * rim_weight * np.maximum(board - (rng.uniform(162., 181.) + .69 * texture), 0.)
        strong_rim = np.argwhere((rim > .64) & (core < .45) & mask)
        if len(strong_rim) and rng.random() < SPEC['deep_rim_patch_rate']:
            iy, ix = rng.choice(strong_rim)
            radius = rng.uniform(1.2, 2.4)
            patch = np.exp(-.5 * (((xx - xx[iy, ix]) / radius)**2 + ((yy - yy[iy, ix]) / (1.30 * radius))**2))
            strength = .98 * patch * np.clip((rim - .32) / .36, 0., 1.)
            low_index = rng.uniform(*SPEC['deep_rim_palette_index']) + .28 * texture
            board -= strength * np.maximum(board - low_index, 0.)
        board -= edge_strength * (1. - .25 * core) * np.maximum(board - edge_level, 0.)
    index = color_index(gray, polys, 1., 99.75, rng.uniform(.92, 1.18))
    index[roi][mask] = np.uint8(np.rint(np.clip(board[mask], 0., 255.)))
    rgb = ironbow_rgb(index, gray < 3, SPEC['jpeg'])
    if not normal_only:
        interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        high = (core > .49) & (rim < .18) & interior
        low = (rim > .34) & (core < .63) & interior
        channel = rgb[roi][:, :, 2]
        if min(high.sum(), low.sum()) < 4:
            return None
        white, dark = np.median(channel[high]), np.median(channel[low])
        if white < 186. or white - dark < 30. or (channel[mask] >= 175).mean() < .10:
            return None
    return P.to_gray(Image.fromarray(rgb))


