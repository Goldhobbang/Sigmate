# Training data provenance and license observations

## Mendeley Data kgbb3yn47p, version 3

- Title: A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels.
- DOI: 10.17632/kgbb3yn47p.3.
- Source page: https://data.mendeley.com/datasets/kgbb3yn47p/3
- Live page checked at this download, 2026-11-29 UTC: **CC BY 4.0**.
- License reference: https://creativecommons.org/licenses/by/4.0/
- Attribution: Duddela Sai Prashanth, Priya Kamath, Rakshith Bhandary,
  S Ashlesh Pai, Pratham PN, Advith P, Abhishek Mashetty. Mendeley Data v3.
- Page publication: 2026-08-10; describes 26 participants, seven exercises,
  front/side/diagonal views and manually reviewed good/bad clip labels.
- Only Standard Push-up (push_up) and Bodyweight Squat (squat) were selected.
- Three ZIPs on the page contain identical videos in alternative organizations.
  Only the Exercise-wise ZIP was downloaded (3,113,452,092 bytes), not Download All.
- Actual selected files cover **25 participant IDs**, compared with 26 described on the page.
- 294 selected MP4 clips, 881,487,550 bytes. Raw media, extracted poses and checkpoints
  are not committed. The download SHA-256 and per-file sizes/CRC are in
  /workspace/training/data/mendeley/download-manifest.json.
- Source README is preserved beside that manifest. Selected extracted videos remain.
  The redundant downloaded ZIP was removed only after verifying selected file sizes,
  to enforce the 15 GB task cap.
- Changes: MediaPipe Pose lite extraction (33 -> shared 17 joints), confidence filter,
  hip-centre/torso-scale/anatomical mirroring, extrema rep segmentation and 48-step
  resampling; participant-disjoint exercise/view/quality-stratified holdout.
- Good/bad annotations are clip-wide quality labels, inherited weakly by repetitions.
  They are not expert per-rep timing/count annotations or joint-specific error labels.
- OOF suspected-label flags are probability-based audit aids. Original labels remain
  intact and are never silently corrected. Downweighted samples retain 0.3 weight.
- Mobile ML Kit Pose and this MediaPipe extractor have compatible 33-point anatomy
  but different detector weights/backend. Physical-device transfer remains a limit.

Actual accepted/excluded clips and reasons are recorded in mendeley-data-audit.json.
Participant split and view/class cells are recorded in mendeley-split.json.

## MM-Fit

The existing archive source and SHA-256 are retained in dataset-source.json:
https://s3.eu-west-2.amazonaws.com/vradu.uk/mm-fit.zip
Official structure and participant mapping:
https://github.com/KDMStromback/mm-fit/blob/master/EDA.ipynb
Dataset site: https://mmfit.github.io/

Existing 2D/3D pose and labels.csv files are preserved; no other MM-Fit videos are
downloaded. Existing counts provide the count-MAE benchmark. MM-Fit has no real
form-quality labels. Random 3D camera projections therefore receive **no invented
good/bad truth**: they are unlabelled consistency pairs or small candidate-normal
template anchors. Only the original MM-Fit training participants are used in these
roles. Do not infer a dataset license from the starter code's MIT license.
The redundant original ZIP was removed after extraction/hash provenance was recorded.


## Good-only deviation model data (2026-11-29)
- REHAB24-6, DOI 10.5281/zenodo.13305826, Andrej Černek et al., Masaryk University/VisionCraft/4D Fyzioterapie. [Record](https://zenodo.org/records/13305826), CC BY-NC 4.0. Record description restricts academic/non-profit noncommercial research; commercial uses require contacting the provider. Derived combined templates retain this noncommercial restriction. Cite: Černek, Sedmidubsky, Budikova, *REHAB24-6: Physical Therapy Dataset for Analyzing Pose Estimation Methods*, SISAP 2024.
- Downloaded requested videos.zip, 2d_joints.zip, 3d_joints.zip, Segmentation.csv. Only Ex3/Ex6 retained. Ex3 has hands on a TABLE, so it is the separate table_push_up profile. 30fps annotation indices are matched to original decoded frame IDs despite 10fps MediaPipe sampling.
- Videos are streamed one by one, MediaPipe Pose 33 landmarks mapped to the shared 17. Cached NPZ is reused; original video removed immediately; archive removed after all selected clips. Existing Mendeley MediaPipe NPZ reused once, without re-downloading videos. Joint visibility .45; reliable frame mean .55; low coverage clips/repetitions excluded and logged.
- Correct/good repetitions from train participants fit templates and variance only. Correct/good repetitions from separate calibration participants set q95/q99 only. Incorrect/bad repetitions never fit a template, scaler, model, or threshold.
- EC3D [original repository](https://github.com/Jacoo-Zhao/3D-Pose-Based-Feedback-For-Physical-Exercises), [paper](https://arxiv.org/abs/2208.03257), public data_3D.pickle. Evaluation only; original OpenPose BODY25 mapping, restricted NumPy-only pickle unpickler, no raw pickle redistribution. Explicit dataset license not established from repository; do not assume the code license covers data.
- EC3D instruction labels are coarse, not per-joint manual annotations. Top-1/top-2 in research.md are explicitly label-to-region proxies, with unmapped label 10 excluded. All EC3D people are external held-out from fitting/calibration.
- Fit3D directory absent at inspection; skipped, no registration or download.
- Mendeley kgbb3yn47p v3 license rechecked at download: CC BY 4.0. Binary labels preserved for evaluation only; only good training/calibration records are used by the new normal model.
