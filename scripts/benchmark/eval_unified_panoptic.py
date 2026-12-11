"""Unified metrics for Panoptic Sports (Dynamic3DGaussians data.zip), same definitions as eval_unified.py.

GT: <scene>/ims/<cam>/<t:06d>.jpg listed in <scene>/test_meta.json (cams 0, 10, 15, 30), native 640x360, uint8 as stored.
Renders: <run>/<cam>/<t:05d>.png. All 4 test cams x all frames, mean over images.
PSNR per image (mean), SSIM 3DGS Gaussian 11x11 sigma 1.5, LPIPS v0.1 Alex/VGG on [-1,1].
Alignment check per cam: frame k must match own GT better than GT k+-5 on sampled frames.
Usage: eval_unified_panoptic.py <run_renders_dir> <scene_dir> [num_frames]
"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, lpips
from PIL import Image

run, scene = Path(sys.argv[1]), Path(sys.argv[2])
md = json.loads((scene / 'test_meta.json').read_text())
N = int(sys.argv[3]) if len(sys.argv) > 3 else len(md['fn'])
CAMS = md['cam_id'][0]
g = torch.exp(-(torch.arange(11) - 5.0) ** 2 / (2 * 1.5 ** 2)); g = g / g.sum()
W = (g[:, None] @ g[None]).cuda().expand(3, 1, 11, 11).contiguous()
def ssim(a, b):
    m1, m2 = F.conv2d(a, W, padding=5, groups=3), F.conv2d(b, W, padding=5, groups=3)
    s1 = F.conv2d(a * a, W, padding=5, groups=3) - m1 ** 2; s2 = F.conv2d(b * b, W, padding=5, groups=3) - m2 ** 2
    s12 = F.conv2d(a * b, W, padding=5, groups=3) - m1 * m2; C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * m1 * m2 + C1) * (2 * s12 + C2)) / ((m1 ** 2 + m2 ** 2 + C1) * (s1 + s2 + C2))).mean().item()
def load(p): return torch.from_numpy(np.asarray(Image.open(p).convert('RGB'))).permute(2, 0, 1)
def gt_path(t, c): return scene / 'ims' / md['fn'][t][md['cam_id'][t].index(c)]
def psnr(a, b): return (-10 * torch.log10(((a - b) ** 2).mean())).item()
alex = lpips.LPIPS(net='alex', verbose=False).cuda().eval(); vgg = lpips.LPIPS(net='vgg', verbose=False).cuda().eval()
recs, bad = [], []
with torch.no_grad():
    for c in CAMS:
        G = [load(gt_path(t, c)) for t in range(N)]
        R = [load(run / str(c) / f'{t:05d}.png') for t in range(N)]
        for t in range(N):
            if R[t].shape != G[t].shape: raise SystemExit(f'cam {c} frame {t}: {tuple(R[t].shape)} vs GT {tuple(G[t].shape)}')
            a = (R[t].float() / 255)[None].cuda(); b = (G[t].float() / 255)[None].cuda()
            recs.append(dict(cam=c, frame=t, psnr=psnr(a, b), ssim=ssim(a, b),
                             lpips_alex=alex(a * 2 - 1, b * 2 - 1).item(), lpips_vgg=vgg(a * 2 - 1, b * 2 - 1).item()))
        for t in range(5, N - 5, 23):
            a = R[t].float().cuda() / 255
            own = psnr(a, G[t].float().cuda() / 255); oth = max(psnr(a, G[t + d].float().cuda() / 255) for d in (-5, 5))
            if own <= oth: bad.append((c, t, round(own, 2), round(oth, 2)))
keys = ('psnr', 'ssim', 'lpips_alex', 'lpips_vgg')
mean = {k: float(np.mean([x[k] for x in recs])) for k in keys}
mean['per_cam'] = {str(c): {k: float(np.mean([x[k] for x in recs if x['cam'] == c])) for k in keys} for c in CAMS}
mean['num_images'] = len(recs)
mean['alignment_fail'] = bad
(run / 'unified_metrics.json').write_text(json.dumps(dict(mean=mean, frames=recs, definition=__doc__), indent=2))
print('UNIFIED ' + json.dumps({k: mean[k] for k in keys + ('num_images', 'alignment_fail')}), flush=True)
if bad: raise SystemExit('alignment check failed')
