"""rot_offset must be a rigid rotation on the sphere: python test_rotation.py (no display needed)."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

from bowl_display_engine import BowlProjection, SuperBowl

ROTATIONS = [(30, 0, 0), (0, 30, 0), (0, 0, 30), (60, 10, 0), (-45, 15, 0), (20, 30, 40)]
BOWLS = [(180, 150, False), (180, 120, False), (360, 180, True), (360, 140, True)]


def rotation(roll, pitch, yaw):
    (cr, cp, cy), (sr, sp, sy) = np.cos(np.deg2rad([roll, pitch, yaw])), np.sin(np.deg2rad([roll, pitch, yaw]))
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def directions(lon_deg, lat_deg):
    lon, lat = np.deg2rad(lon_deg), np.deg2rad(lat_deg)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def test_rotation_is_rigid():
    for width, height, full in BOWLS:
        i, j = np.mgrid[:width * 2, :height * 2]
        shown = directions(i / 2 - width / 2, j / 2 - 90)
        for rot in ROTATIONS:
            b = BowlProjection(width, height, 2, 2, 15, full, rot, [0, 0], (1280, 720))
            ix, iy = (np.asarray(c) for c in b.rotation_coord)
            source = directions(ix / 2 - 180, iy / 2 - 90)
            error = np.rad2deg(np.arccos(np.clip((shown @ rotation(*rot).T * source).sum(-1), -1, 1)))
            assert error.max() < 0.6, (width, height, rot, error.max())     # one texture pixel is 0.5 deg


def test_small_rotation_joins_the_unrotated_image():
    def dot(rot):
        sb = SuperBowl(screen_type="HalfBowl", xfov=180, yfov=150, fov_ele=15, rot_offset=rot)
        x, y = sb.xdim // 2 + 60, 160                                       # 30 deg to the side, 80 deg from the axis
        pic = np.zeros((sb.xdim, sb.ydim, 3), np.uint8)
        pic[x - 6:x + 7, y - 6:y + 7] = 255
        shown = np.asarray(sb.projector.flat_to_bowl(pic))[..., 0]
        sb.display_image(pic, sb.projected_image)
        pygame.quit()                                                       # the virtual screen opens only once
        return np.argwhere(shown > 0).mean(0)
    assert np.abs(dot((0, 0, 0)) - dot((0, 0, 0.01))).max() < 3


def test_unrotated_canvas_is_unchanged():
    sb = SuperBowl(screen_type="HalfBowl", xfov=180, yfov=150, fov_ele=15)
    assert (sb.xdim, sb.ydim) == (360, 300)
    bar = sb.bar_horizontal(10)
    pygame.quit()
    assert np.flatnonzero(bar[0] == 0).mean() == 179.5                      # 90 deg from the axis, as before


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
