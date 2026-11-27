"""Replaces ftgspp.data.extract for datasets that already are per-frame PNGs (Meet Room undistorted: <video_path>/camNN/<i>.png).
Symlinks every frame into extracted_path with FreeTimeGS++ naming (c<cam:03d>-f<frame:06d>.png; scan_images takes the suffix from the
files), camera index = numeric camNN order = poses_bounds row order. No re-encoding: pixels identical to the shared dataset.
  python link_png_frames.py CONFIG
"""
import re, sys
from pathlib import Path
from ftgspp.utils import Config
from ftgspp.data.utils.images import to_image_name

cfg = Config.load(Path(sys.argv[1])); src = Path(cfg.data.video_path); out = Path(cfg.data.extracted_path); out.mkdir(parents=True, exist_ok=True)
cams = sorted((p for p in src.iterdir() if p.is_dir() and re.fullmatch(r'cam\d\d', p.name)), key=lambda p: int(p.name[3:]))
assert [int(p.name[3:]) for p in cams] == list(range(len(cams))), cams
n = 0
for ci, cd in enumerate(cams):
    for f in cfg.data.frames.into_range():
        dst = out / to_image_name(frame=f, camera=ci, suffix='.png')
        if not dst.is_symlink(): dst.symlink_to((cd / f'{f}.png').resolve())
        n += 1
print(f'linked {n} frames from {len(cams)} cameras', flush=True)
