"""Run one N3DV scene through the FreeTimeGS++ pipeline with per-stage wall-clock timing.

Resumable: a stage with a recorded timing is skipped. Each stage is a separate process, as in
upstream ./run. Writes <run>/stage_times.json. cwd must be the method work dir on the SSD
(generated _extracted/_memmap/_points paths are relative to it).
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

STAGES = {
    'extract': ['-m', 'ftgspp.data.extract', '{cfg}'],
    'sfm': ['-m', 'ftgspp.data.sfm', '{cfg}'],
    'prep': ['-m', 'ftgspp.data.prep', '{cfg}'],
    # UFM flow cache (only for configs with init.temporal_motion_adapted); training cameras only.
    'flow': ['-m', 'ftgspp.data.flow', '{cfg}', '--cameras', '{train_cams}'],
    'points': ['-m', 'ftgspp.init.points', '{cfg}'],
    'init': ['-m', 'ftgspp.init', '{cfg}', '{run}'],
    'train': ['-m', 'ftgspp.train', '{cfg}', '{run}'],
    'render': ['/opt/ftgspp/scripts/benchmark/render_cam00.py', '{cfg}', '{run}', '{run}/{test_dir}'],
}

# Pre-extracted PNG datasets (Meet Room): FTGS_FRAMES_FROM_PNG=1 replaces video decode by symlinks (still excluded from Init).
if os.environ.get('FTGS_FRAMES_FROM_PNG'):
    STAGES['extract'] = ['/opt/ftgspp/scripts/benchmark/link_png_frames.py', '{cfg}']
p = argparse.ArgumentParser()
p.add_argument('config', type=Path)
p.add_argument('run', type=Path)
p.add_argument('--to', default='render', choices=list(STAGES))
p.add_argument('--test-dir', default='cam00', help='render output dir name inside run (N3DV cam00, SelfCap test)')
p.add_argument('--gt-out', help='also save the test-camera GT PNGs here (SelfCap shared GT)')
a = p.parse_args()
if a.gt_out: STAGES['render'] = STAGES['render'] + ['--gt-out', a.gt_out]
a.run.mkdir(parents=True, exist_ok=True)
tf = a.run / 'stage_times.json'
times = json.loads(tf.read_text()) if tf.exists() else {}
import tomllib
def _load(path):  # resolve one 'extends' level with a deep merge, as ftgspp Config.load
    c = tomllib.loads(path.read_text())
    if 'extends' in c:
        base = tomllib.loads((path.parent / c.pop('extends')).read_text())
        def merge(b, o):
            for k, v in o.items():
                b[k] = merge(b[k], v) if isinstance(v, dict) and isinstance(b.get(k), dict) else v
            return b
        c = merge(base, c)
    return c
_c = _load(a.config)
def _cams(sel):  # CameraSelection: {start, stop} interval (N3DV configs) or explicit list (SelfCap configs)
    return list(range(sel['start'], sel['stop'])) if isinstance(sel, dict) else [int(c) for c in sel]
USE_UFM = bool(_c.get('init', {}).get('temporal_motion_adapted', False))
TRAIN_CAMS = ','.join(str(i) for i in _cams(_c['data']['train_cameras']))
EVAL_CAMS = _cams(_c['data']['eval_cameras'])
if len(EVAL_CAMS) > 1: STAGES['render'] = STAGES['render'] + ['--per-cam']
assert not set(EVAL_CAMS) & set(_cams(_c['data']['train_cameras'])), 'eval camera in training set'
env = dict(os.environ, FTGS_BENCH='1', FTGS_EXCLUDE_CAMS=','.join(str(i) for i in EVAL_CAMS))
for name, argv in STAGES.items():
    if name == 'flow' and not USE_UFM:
        continue
    if name in times:
        print(f'SKIP {name} ({times[name]:.1f}s)', flush=True)
    else:
        # A stage without a recorded time never finished: discard its partial output (timer restarts).
        import shutil
        c = _c
        partial = {'extract': c['data']['extracted_path'], 'sfm': c['data']['colmap_path'],
                   'prep': c['data']['memmap_path'], 'points': c['init']['points_path'],
                   'flow': c['init'].get('temporal_flow_path')}.get(name)
        if partial and Path(partial).exists():
            shutil.rmtree(partial)
        if name == 'render' and (a.run / a.test_dir).exists():
            shutil.rmtree(a.run / a.test_dir)
        cmd = [sys.executable] + [x.format(cfg=a.config, run=a.run, train_cams=TRAIN_CAMS, test_dir=a.test_dir) for x in argv]
        print('RUN ' + ' '.join(cmd), flush=True)
        t0 = time.perf_counter()
        with (a.run / f'{name}.log').open('a') as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        times[name] = time.perf_counter() - t0
        tf.write_text(json.dumps(times, indent=2))
        print(f'DONE {name} {times[name]:.1f}s', flush=True)
    if name == a.to:
        break
