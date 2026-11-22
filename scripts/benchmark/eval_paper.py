"""FreeTimeGS++ paper-protocol RGB metrics (upstream ftgspp.eval.eval_rgb, metric fns identical; optical-flow part skipped).

PSNR torchmetrics data_range=1; SSIM torchmetrics Gaussian 11x11 data_range=1 ('ssim-1') and =2 ('ssim-2' = paper SSIM2);
LPIPS torchmetrics normalize=False on [0,1] inputs (paper convention). GT = memmap test camera (method preprocessing).
"""
import argparse, json
from pathlib import Path
import torch
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from ftgspp.data.utils import MultiViewData
from ftgspp.eval import eval_rgb, make_lpips_metric
from ftgspp.models.gaussians import Gaussians
from ftgspp.utils import Config, camera_indexer

p = argparse.ArgumentParser(); p.add_argument('run_path', type=Path); a = p.parse_args()
with torch.no_grad():
    cfg = Config.load(a.run_path / 'config.toml')
    ev = MultiViewData.load(cfg.data.memmap_path).at(cfg.data.frames.into_slice(), camera_indexer(cfg.data.eval_cameras))
    gs = Gaussians.load(a.run_path / 'gaussians.pt').cuda().eval()
    fns = {'psnr': PeakSignalNoiseRatio(data_range=1).cuda(), 'lpips-alex': make_lpips_metric('alex'),
           'lpips-vgg': make_lpips_metric('vgg'), 'ssim-1': StructuralSimilarityIndexMeasure(data_range=1).cuda(),
           'ssim-2': StructuralSimilarityIndexMeasure(data_range=2).cuda()}
    h = eval_rgb(gs=gs, eval_set=ev, metric_fns=fns)
m = h.mean(); m['num_frames'] = len(h['psnr'])
(a.run_path / 'paper_metrics.json').write_text(json.dumps(dict(mean=m, frames=h, definition=__doc__), indent=2))
print('PAPER ' + json.dumps(m), flush=True)
