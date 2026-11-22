"""Build Google Sheet rows for FreeTimeGS++ (UFM, paper final preset) on SelfCap (read-only on run outputs).

Same columns/definitions as the N3DV rows (build_sheet_rows_ufm.py), Dataset = 'SelfCap':
Init = sfm (calibration parse) + prep + UFM flow + RoMa points + init (video decode 'extract' excluded).
Train = optimisation + final save (benchmark_train.json). VRAM = training peak. FPS = rasterization only, 20 warmup.
Size = gaussians.pt. Each scene is one 60-frame clip trained jointly -> one GoF (GoF_ID 0).
Global_Frame_ID = source video frame index; Relative_Frame_ID = 0..59.
Metrics = unified_metrics.json (eval_selfcap.py, shared GT = FreeTimeGS++ preprocessing of the test camera).
Also writes paper_compare.json (paper-protocol metrics from eval_paper.py vs paper Table S2).
  python build_sheet_rows_selfcap.py RUN_ROOT OUT_DIR
"""
import json, sys
from pathlib import Path
import numpy as np

RUN = Path(sys.argv[1]) / 'output'
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SCENES = ['dance1', 'dance2', 'corgi1', 'corgi2', 'bike1', 'bike2']
TEST_CAM = {'dance1': 15, 'dance2': 15, 'corgi1': 7, 'corgi2': 7, 'bike1': 9, 'bike2': 9}
PAPER = {'dance1': (27.41, 0.957, 0.115), 'dance2': (26.36, 0.951, 0.119), 'corgi1': (28.38, 0.949, 0.141),
         'corgi2': (27.44, 0.943, 0.151), 'bike1': (27.40, 0.948, 0.138), 'bike2': (25.73, 0.933, 0.160)}  # PSNR, SSIM2, LPIPS-VGG[0,1]
NAME = 'FreeTimeGS++ (UFM)'
INIT = ['sfm', 'prep', 'flow', 'points', 'init']
r = lambda x, n: round(float(x), n)
r2, r3, r4, agg, cmp = [], [], [], [], {}
scenes = [s for s in SCENES if (RUN / s / 'DONE.json').exists()]
for s in scenes:
    o = RUN / s
    st = json.load(open(o / 'stage_times.json')); bt = json.load(open(o / 'benchmark_train.json'))
    fp = json.load(open(o / 'render_fps.json')); um = json.load(open(o / 'unified_metrics.json'))
    pm = json.load(open(o / 'paper_metrics.json'))['mean']
    assert not um['mean']['alignment_fail'], (s, um['mean']['alignment_fail'])
    fr = um['frames']; N = len(fr); assert N == 60, s
    date = (o / 'DONE.json').read_text().strip()[:10]
    I = sum(st[k] for k in INIT); T = bt['train_recon_time']; MB = fp['size_mib']; V = bt['peak_vram_gib']; F = fp['render_fps']
    m = um['mean']; f0, f1 = fr[0]['frame'], fr[-1]['frame']
    r2.append([NAME, 'SelfCap', s, N, r(I, 2), r(T, 2), r(I + T, 2), r((I + T) / N, 3), r(m['psnr'], 3), r(m['ssim'], 4),
               r(m['lpips_alex'], 4), r(MB, 2), r(MB / N, 4), r(F, 1), r(V, 2), date, r(m['lpips_vgg'], 4)])
    r3.append([NAME, 'SelfCap', s, 0, f0, f1, N, r(I, 2), r(T, 2), r(I + T, 2), r(I / N, 3), r(T / N, 3), r((I + T) / N, 3),
               r(V, 2), r(m['psnr'], 3), r(m['ssim'], 4), r(m['lpips_alex'], 4), r(MB, 4), r(MB / N, 6), r(F, 1), r(m['lpips_vgg'], 4)])
    for i, y in enumerate(fr):
        r4.append([NAME, 'SelfCap', s, 0, y['frame'], i, f"cam{TEST_CAM[s]:02d}/{y['frame']:05d}.png", r(y['psnr'], 3),
                   r(y['ssim'], 4), r(y['lpips_alex'], 4), r(y['lpips_vgg'], 4)])
    agg.append(((I + T) / N, MB / N, V, F, m['psnr'], m['ssim'], m['lpips_alex'], m['lpips_vgg']))
    p = PAPER[s]
    cmp[s] = dict(paper_psnr=p[0], ours_paper_psnr=pm['psnr'], d_psnr=pm['psnr'] - p[0], paper_ssim2=p[1], ours_ssim2=pm['ssim-2'],
                  paper_lpips_vgg01=p[2], ours_lpips_vgg01=pm['lpips-vgg'], unified_psnr=m['psnr'])
a = np.array(agg)
lb = [NAME, r(a[:, 0].mean(), 2), r(a[:, 4].mean(), 2), r(a[:, 5].mean(), 4), r(a[:, 6].mean(), 4), r(a[:, 1].mean(), 4),
      r(a[:, 3].mean(), 1), r(a[:, 2].mean(), 2), r(a[:, 2].max(), 2), r(a[:, 7].mean(), 4)]
for n, v in (('02', r2), ('03', r3), ('04', r4), ('05', [lb])):
    json.dump(v, open(OUT / f'{n}.json', 'w'))
json.dump(cmp, open(OUT / 'paper_compare.json', 'w'), indent=2)
print('scenes', scenes); print('LB', lb)
for s, c in cmp.items():
    print(f"{s}: paper {c['paper_psnr']:.2f} / ours(paper-protocol) {c['ours_paper_psnr']:.2f} (d {c['d_psnr']:+.2f}) "
          f"SSIM2 {c['ours_ssim2']:.3f} vs {c['paper_ssim2']} LPIPS-VGG[0,1] {c['ours_lpips_vgg01']:.3f} vs {c['paper_lpips_vgg01']} | unified {c['unified_psnr']:.2f}")
