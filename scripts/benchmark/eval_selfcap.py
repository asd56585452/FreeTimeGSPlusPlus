"""Unified metrics for SelfCap test-camera renders (same definitions as unified_eval_20261108 on N3DV).

GT: <gt_dir>/<frame:05d>.png = FreeTimeGS++ preprocessing of the test camera (EasyVolcap calib, cv2 undistort alpha=0,
common valid ROI crop over all cameras, INTER_AREA x scale), shared by every method on SelfCap. Renders: <run>/test/<frame:05d>.png.
PSNR per frame (mean), SSIM 3DGS Gaussian 11x11 sigma 1.5, LPIPS v0.1 Alex/VGG on [-1,1].
Alignment check: frame k must match own GT better than GT k+-5 on sampled frames.
"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, lpips
from PIL import Image

run, gtd = Path(sys.argv[1]), Path(sys.argv[2])
names = sorted(p.name for p in gtd.glob('*.png')); N = len(names); assert N == 60, N
g = torch.exp(-(torch.arange(11) - 5.0) ** 2 / (2 * 1.5 ** 2)); g = g / g.sum()
W = (g[:, None] @ g[None]).cuda().expand(3, 1, 11, 11).contiguous()
def ssim(a, b):
    m1, m2 = F.conv2d(a, W, padding=5, groups=3), F.conv2d(b, W, padding=5, groups=3)
    s1 = F.conv2d(a * a, W, padding=5, groups=3) - m1 ** 2; s2 = F.conv2d(b * b, W, padding=5, groups=3) - m2 ** 2
    s12 = F.conv2d(a * b, W, padding=5, groups=3) - m1 * m2; C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * m1 * m2 + C1) * (2 * s12 + C2)) / ((m1 ** 2 + m2 ** 2 + C1) * (s1 + s2 + C2))).mean().item()
def load(p): return (torch.from_numpy(np.asarray(Image.open(p).convert('RGB'))).permute(2, 0, 1).float() / 255)[None].cuda()
def psnr(a, b): return (-10 * torch.log10(((a - b) ** 2).mean())).item()
alex = lpips.LPIPS(net='alex', verbose=False).cuda().eval(); vgg = lpips.LPIPS(net='vgg', verbose=False).cuda().eval()
recs, bad = [], []
with torch.no_grad():
    G = [load(gtd / n) for n in names]
    for i, n in enumerate(names):
        a = load(run / 'test' / n); b = G[i]
        if a.shape != b.shape: raise SystemExit(f'{n}: {tuple(a.shape)} vs GT {tuple(b.shape)}')
        recs.append(dict(frame=int(n[:-4]), psnr=psnr(a, b), ssim=ssim(a, b),
                         lpips_alex=alex(a * 2 - 1, b * 2 - 1).item(), lpips_vgg=vgg(a * 2 - 1, b * 2 - 1).item()))
    for i in range(5, N - 5, 7):
        a = load(run / 'test' / names[i]); own = psnr(a, G[i]); oth = max(psnr(a, G[i + d]) for d in (-5, 5))
        if own <= oth: bad.append((int(names[i][:-4]), round(own, 2), round(oth, 2)))
mean = {k: float(np.mean([x[k] for x in recs])) for k in ('psnr', 'ssim', 'lpips_alex', 'lpips_vgg')}
mean['alignment_fail'] = bad
(run / 'unified_metrics.json').write_text(json.dumps(dict(mean=mean, frames=recs, definition=__doc__), indent=2))
print('UNIFIED ' + json.dumps(mean), flush=True)
if bad: raise SystemExit('alignment check failed')
