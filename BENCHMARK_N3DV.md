# FreeTimeGS++ N3DV benchmark (no-UFM preset)

Upstream: zhixiongzuo/FreeTimeGSPlusPlus `661be49`; fork asd56585452, branch `benchmark-n3dv`.
Run: `/media/tsaichenghan/2TBSSD/FreeTimeGSPlusPlus/benchmark_20261113` (frozen, hashed code).
Launcher: `bash scripts/benchmark/run_n3dv.sh` (resumable; Ctrl-C / `docker stop ftgspp-n3dv` safe).

## Protocol / deviations
- Config: paper final preset (gated marginalization + color correction, max_duration 1) **without UFM**
  init (`temporal_motion_adapted=false`); paper ablation: UFM +0.11 dB on DyNeRF.
- Cameras: poses_bounds.npy (same as other methods), no COLMAP/MVS. Train = all non-cam00 cameras
  (upstream cook_spinach config uses cams 1-19; we use 1-20). cam00 eval only.
- `FTGS_BENCH=1` patches: cam00 excluded from RoMa point init; in-loop cam00 eval (every 500 it) off.
- Images: upstream resize (torchvision Resize, half res = 1352x1014); metrics use the shared
  unified_eval GT (PIL bicubic) on saved uint8 cam00 renders, LPIPS v0.1 on [-1,1].
- Engineering only (no effect on results): 4 decode workers + 22 GB container RAM cap (20 workers
  exhausted host RAM), writable tiny-cuda-nn RTC cache mount, eval run in asdggg/3dgstream (lpips).
- Init_Time = extract + sfm + prep + RoMa points + init. Train_Recon = optimisation + final save
  (dataset load excluded). VRAM = torch max_memory_allocated during training. FPS = rasterization only,
  20 warmup renders. Size = gaussians.pt.

## Results (complete, 2026-11-13; cam00, 1352x1014, 300 frames, unified_eval)
| Scene | PSNR | SSIM | LPIPS-A | LPIPS-V | Init s | Train s | VRAM GiB | FPS | MiB |
|---|---|---|---|---|---|---|---|---|---|
| sear_steak | 34.77 | 0.961 | 0.065 | 0.182 | 1049 | 1094 | 1.24 | 336.3 | 124.0 |
| coffee_martini | 29.81 | 0.923 | 0.100 | 0.196 | 1093 | 1098 | 1.24 | 292.5 | 124.0 |
| cook_spinach | 32.66 | 0.954 | 0.074 | 0.192 | 1247 | 1085 | 1.23 | 335.7 | 124.0 |
| cut_roasted_beef | 33.01 | 0.955 | 0.073 | 0.190 | 943 | 1079 | 1.23 | 334.4 | 124.0 |
| flame_salmon_1 | 30.06 | 0.925 | 0.096 | 0.189 | 1130 | 1103 | 1.24 | 298.2 | 124.0 |
| flame_steak | 34.58 | 0.960 | 0.065 | 0.182 | 1038 | 1084 | 1.23 | 341.6 | 124.0 |
| **Mean** | **32.48** | 0.946 | 0.079 | 0.189 | 3.61 s/frame | 3.63 s/frame | 1.23 (max 1.24) | 323.1 | 0.413 MiB/frame |

Total time per frame 7.25 s (Init + Train; Load excluded). Single runs, no tuning on cam00.
- sear_steak alignment check flagged frame 269 (own GT 34.38 vs GT k-5 34.44 dB). GT is near-static
  there (GT k vs k+5 = 39-41 dB); sampled frames 232/274 peak at their own GT. Accepted as false positive.
- Treated as one 300-frame GoF in the Sheet (03_GoF_Details GoF_ID 0).
- Uploaded to Google Sheet 2026-11-13 (01 row 16 + footnote row 17, 02 rows 50-55, 03 rows 284-289,
  04 appended 1800 rows); backup before write in /media/tsaichenghan/2TBSSD/FreeTimeGSPlusPlus/sheet_20261113.

## Correction 2026-11-14: video decode excluded from Init
For consistency with all other benchmarked methods (they read pre-extracted frames), the `extract`
stage (ffmpeg video decode to lossless WebP, ~1.12 s/frame, inflated by the 4-worker cap) is no longer
counted in Init. Init = sfm + prep (half-res memmap) + RoMa points + init.
Per-scene Init s: sear_steak 685, coffee_martini 795, cook_spinach 877, cut_roasted_beef 623,
flame_salmon_1 828, flame_steak 675. Mean: Init 2.49 + Train 3.63 = **6.13 s/frame** (was 7.25).
Quality numbers unchanged. Sheet (01 row 16-17, 02 rows 50-55, 03 rows 284-289) updated; backup in
/media/tsaichenghan/2TBSSD/FreeTimeGSPlusPlus/sheet_20261113/backup_before_extract_fix_20261114.

## UFM preset (paper final), 2026-11-19
Run: `/media/tsaichenghan/2TBSSD/FreeTimeGSPlusPlus/benchmark_ufm_20261119` (`run_n3dv_ufm.sh`, image `asdggg/freetimegspp:ufm`,
UFM ff78d6c). UFM flow and RoMa points from training cameras only; `FTGS_EXCLUDE_CAMS` skips cam00 in UFM velocity init.

| Scene | PSNR | SSIM | LPIPS-A | LPIPS-V | Init s | Train s | no-UFM PSNR |
|---|---|---|---|---|---|---|---|
| sear_steak | 35.44 | 0.962 | 0.065 | 0.182 | 1365 | 1099 | 34.77 |
| coffee_martini | 30.29 | 0.929 | 0.092 | 0.191 | 1269 | 1103 | 29.81 |
| cook_spinach | 32.36 | 0.954 | 0.074 | 0.193 | 1206 | 1092 | 32.66 |
| cut_roasted_beef | 33.43 | 0.955 | 0.072 | 0.189 | 1281 | 1088 | 33.01 |
| flame_salmon_1 | 30.57 | 0.929 | 0.091 | 0.186 | 1425 | 1118 | 30.06 |
| flame_steak | 34.44 | 0.960 | 0.063 | 0.181 | 1388 | 1085 | 34.58 |
| **Mean** | **32.76** | 0.948 | 0.076 | 0.187 | 4.41 s/frame | 3.66 s/frame | 32.48 |

Total 8.07 s/frame; VRAM 1.23 / 1.24 GiB; FPS 323; 124 MiB. UFM flow ~490 s/scene.
prep took 259-344 s on the last 4 scenes (vs 118-159 s): RAM fine, no concurrent jobs; attributed to SSD write
throughput (25 GB memmap after large deletes), unconfirmed.

### Gap to paper (33.40) explained by GT resampling
Same decoded frames (ffmpeg vs our cv2 PNG: identical). FreeTimeGS++ trains and evaluates against
torchvision `Resize` (bilinear, antialias) half-res frames; unified eval uses PIL bicubic (all methods).
The two GTs differ by only 49 dB PSNR, but bicubic keeps more high-frequency detail the model (trained on the
smoother target) does not reproduce. Against its own GT: UFM 33.28, no-UFM 32.97 (paper 33.40 is a 6-seed mean).
cam00 leakage in upstream RoMa/UFM defaults therefore explains at most ~0.1 dB here (not measured directly).
