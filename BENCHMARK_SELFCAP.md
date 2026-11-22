# FreeTimeGS++ SelfCap benchmark (UFM, paper final preset)

Run: `/media/tsaichenghan/2TBSSD/FreeTimeGSPlusPlus/benchmark_selfcap_20261122` (`scripts/benchmark/run_selfcap.sh`,
image `asdggg/freetimegspp:ufm`). Configs `configs/benchmark_selfcap/ftgspp/<scene>.toml` = upstream
`configs/selfcap/ftgspp/<scene>.toml` with only data/output paths changed (verified field by field after `Config.load`).
Resumable: `docker stop ftgspp-selfcap`, rerun the script; finished stages are skipped.

## Protocol
FreeTimeGS protocol (SelfCap README / upstream configs): 60 frames at 60 fps per scene, one held-out test camera.

| Scene | Source | Frames | Test cam | Scale | Resolution |
|---|---|---|---|---|---|
| dance1 | hair | [4120, 4180) | 15 | 0.5 | 1919x1079 |
| dance2 | hair | [5530, 5590) | 15 | 0.5 | 1919x1079 |
| corgi1 | corgi | [200, 260) | 7 | 0.5 | 1919x1079 |
| corgi2 | corgi | [2950, 3010) | 7 | 0.5 | 1919x1079 |
| bike1 | bike | [8900, 8960) | 9 | 1.0 | 1079x1079 |
| bike2 | bike | [30020, 30080) | 9 | 1.0 | 1079x1079 |

- Preprocessing (upstream): EasyVolcap `optimized/{intri,extri}.yml`, cv2 undistort (alpha 0), common valid ROI crop
  over all cameras, `INTER_AREA` x scale. hair calibration comes from the separate `hair-calib.tar.gz`. `sync.json` is
  not used (as upstream).
- Test camera excluded from UFM flow (`--cameras`), RoMa points (`FTGS_BENCH`) and UFM velocity init
  (`FTGS_EXCLUDE_CAMS`); upstream defaults would include it.
- Two evaluations per scene:
  - `eval_paper.py`: upstream `ftgspp.eval.eval_rgb` metric fns (torchmetrics PSNR, SSIM data_range 1/2, LPIPS on
    [0,1]) on the method's memmap GT. For comparison with the paper only.
  - `eval_selfcap.py`: unified definitions as N3DV (PSNR per-frame mean, 3DGS Gaussian SSIM, LPIPS v0.1 on [-1,1]),
    run in `asdggg/3dgstream`. GT = test-camera PNGs written by the render stage (`gt/<scene>`), shared by every
    method on SelfCap. These numbers go to the sheet.
- Init = sfm (calibration parse) + prep + UFM flow + RoMa points + init; video decode (`extract`) excluded.
  Train = optimisation + final save. FPS = rasterization only, 20 warmup, 3 repeats.

## Results (2026-11-22, single run)
Paper protocol vs paper Table S2 (FreeTimeGS++, 6-run mean):

| Scene | PSNR | paper | d | SSIM2 / paper | LPIPS-VGG[0,1] / paper |
|---|---|---|---|---|---|
| dance1 | 27.29 | 27.41 +- 0.08 | -0.12 | 0.957 / 0.957 | 0.116 / 0.115 |
| dance2 | 26.26 | 26.36 +- 0.11 | -0.10 | 0.952 / 0.951 | 0.119 / 0.119 |
| corgi1 | 28.38 | 28.38 +- 0.46 | 0.00 | 0.950 / 0.949 | 0.137 / 0.141 |
| corgi2 | 28.14 | 27.44 +- 0.64 | +0.70 | 0.945 / 0.943 | 0.148 / 0.151 |
| bike1 | 27.46 | 27.40 +- 0.22 | +0.06 | 0.949 / 0.948 | 0.136 / 0.138 |
| bike2 | 25.60 | 25.73 +- 0.25 | -0.13 | 0.932 / 0.933 | 0.159 / 0.160 |
| **Mean** | **27.19** | **27.12 +- 0.08** | +0.07 | 0.948 / 0.947 | 0.136 / 0.137 |

Unified eval (sheet):

| Scene | PSNR | SSIM | LPIPS-A | LPIPS-V | Init s | Train s | VRAM GiB | FPS |
|---|---|---|---|---|---|---|---|---|
| dance1 | 27.29 | 0.927 | 0.082 | 0.169 | 2560 | 1529 | 1.57 | 203 |
| dance2 | 26.26 | 0.922 | 0.088 | 0.170 | 2459 | 1531 | 1.56 | 199 |
| corgi1 | 28.38 | 0.908 | 0.099 | 0.180 | 2496 | 1608 | 1.60 | 135 |
| corgi2 | 28.14 | 0.898 | 0.107 | 0.193 | 2475 | 1592 | 1.59 | 147 |
| bike1 | 27.46 | 0.909 | 0.101 | 0.198 | 1961 | 1045 | 1.19 | 261 |
| bike2 | 25.60 | 0.886 | 0.119 | 0.216 | 1936 | 1038 | 1.17 | 265 |
| **Mean** | **27.19** | 0.908 | 0.099 | 0.188 | 61.74 s/frame total | | 1.45 / 1.60 max | 202 |

124 MiB per scene (500k Gaussians) = 2.07 MiB/frame. Per-frame time and size are over 60 frames, not comparable to
N3DV (300 frames). Init is dominated by UFM flow (~860-1260 s) and RoMa points (~990-1160 s) at keyframe stride 1.
All alignment checks passed.

## Data integrity
`corgi-release.tar.gz` and `bike-release.tar.gz` (Google Drive copy, downloaded twice with identical result) fail the
gzip CRC only at end of stream, inside unused point clouds (`dense_pcds_rc_bbox_180k/005200.ply`,
`pcds_j10/033060.ply`); all deflate data decodes. All extracted videos match the tar listing sizes, and every needed
frame range (+-50 frames) decodes without ffmpeg errors on all cameras. bike videos are 1080x1080 (README says 1024)
with 37377-37383 frames per camera.

## Sheet (2026-11-22)
New tab `05_Leaderboard_SelfCap` (1 row + 4 notes); 02/03/04 appended (6/6/360 rows, Dataset = SelfCap, one 60-frame
GoF per scene, Global_Frame_ID = source frame index). Rows: `build_sheet_rows_selfcap.py`; backup and rows in
`/media/tsaichenghan/2TBSSD/FreeTimeGSPlusPlus/sheet_selfcap_20261122`.
