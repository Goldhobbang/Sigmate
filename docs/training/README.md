# MM-Fit reference coach: experiment record

Run date: 2026-11-29 KST. Host identity and ED25519 fingerprint matched the
user-supplied target. Work copy: /workspace/training/Sigmate, branch
training_improvements. Original /workspace/Sigmate was read only.

## Scope and safety

- All project/runtime writes after the strengthened safety instruction use
  /workspace/training, including pip, matplotlib and model caches and temporary files.
- Dedicated environment: /workspace/training/.venv. No system packages were changed.
- Budget: at most five improvement rounds or six total hours, starting
  2026-11-28 19:26 UTC (2026-11-29 04:26 KST), including setup/download/evaluation.
- Disk cap: 15,000,000,000 bytes; require at least 10 GB available.
- No other project/server/Pod was accessed. No services were exposed.
- No credentials were generated, copied, forwarded or committed.
- runpodctl is present, but the current process has no RUNPOD_POD_ID.
  **Manual Pod stop required.** Do not guess a Pod ID or list other Pods.
- Only an unambiguous current RUNPOD_POD_ID permits
  `runpodctl stop pod "$RUNPOD_POD_ID"`; never terminate/remove.

## Data and split

Only the MM-Fit pose/label archive was used:
https://s3.eu-west-2.amazonaws.com/vradu.uk/mm-fit.zip

Archive size: 1,742,309,258 bytes. Selected 63 pose/label files:
1,074,852,017 uncompressed bytes. No RGB dataset, Kaggle, HF or other dataset
was downloaded. A Korean font and the existing pinned MediaPipe model are
runtime resources, not training datasets.

Primary source for frame format, joint mapping and workout/participant IDs:
https://github.com/KDMStromback/mm-fit/blob/master/EDA.ipynb
Dataset site: https://mmfit.github.io/

2D arrays are (2,N,19): first column is a reference frame ID, followed by
COCO-style 18 joints. Selection uses frame IDs, not array row offsets.
3D arrays in this archive are (3,N,18): first column is frame ID, followed by
Human3.6M 17 joints. They are not COCO 18. Missing 3D eyes/ears stay missing.
Both are mapped explicitly to a common COCO-17 order; MediaPipe-33 has its
own explicit mapping. Image x/y are converted to equal pixel units.

Participant split:
- Train: subjects 0,1,5,6,7.
- Validation: subject 8 (workout w19), six labelled sets.
- Test: subjects 2,3,4,9, thirty labelled sets; never used for model selection.

The validation cohort is small. Repeated workouts of a participant never cross
splits. See dataset-audit.json for every set.

## Method

Sets are cut by labels.csv reference frame IDs. Median/Gaussian-smoothed
knee/elbow angle extrema yield repetition windows without forcing the labelled
rep count. Short missing gaps are interpolated; long gaps remain invalid.
Candidate windows require sufficient valid joints, duration and angular range.

Reference candidates: train 428 squats / 489 pushups; validation 30 / 29;
test 149 / 152. These are *unlabelled candidate-normal*, not expert-certified
good examples. MM-Fit has no error/form-quality labels.

Repetitions are resampled to 48 steps, hip-centred, torso-scaled and anatomically
mirrored in x. One DTW alignment pass refines a mean reference and per-phase
standard deviations. Exported JSON includes pose trajectories, angle trajectories,
normal envelopes and the training DTW distance distribution. A separate 3D
auxiliary file contains rotation-invariant knee/elbow/hip angles; it is not
silently mixed with 2D webcam thresholds. Full 3D viewpoint correction is not
implemented for live coaching.

Signed errors compare aligned joint coordinates and features. Rules map signs
to Korean cues and highlighted joints. Four consecutive original frames are
required; offline persistence is adjusted for resampling. Geometry-based
synthetic errors cover shallow squat, knees inward, torso lean, short pushup
ROM, hips sag/high and elbows out. F1 is synthetic error-type multilabel F1;
joint precision/recall/F1 are micro metrics over highlighted joint sets.
There is no real-user error accuracy measurement.

The default DTW mode counts using an adaptive, smoothed hysteresis state
machine with confirmation and a refractory interval. It resets phase through
long detection gaps. The old rule mode remains explicitly available.

## Results and limits

See rounds.md, round-1.json through round-5.json, test-metrics.json and
counting-test.csv. The selected model is round 2; five rounds completed.
Later envelope/aggregation changes were rejected by validation.

Held-out counting: squat MAE 0.000 (15 sets), pushup MAE 0.133 (15 sets),
overall MAE 0.067; exact-set accuracy 96.7%, 299 predicted vs 301 annotated reps.

Held-out synthetic error macro F1 0.638, micro F1 0.742;
joint precision 0.891, recall 0.713, F1 0.792.
Candidate-normal false-positive rate 12%.

**Shallow squat and short pushup ROM each have F1 = 0 in this run.**
Their cue paths exist but thresholds/reference matching did not detect these
perturbations. Do not advertise these as reliable. Two pushup reps remain
missed in one held-out set. Real webcam accuracy, clothing/occlusion, viewpoints,
lighting, actual human quality labels and mobile integration remain unvalidated.

The webcam Python application is integrated. The Flutter mobile app is outside
this requested webcam integration. No large neural model/checkpoint was needed;
GPU utilization is not evidence of model quality.

E2E: see e2e-metrics.json. A rendered MM-Fit skeleton video + known pose replay
checks counts, DTW, Korean overlay rendering, highlights and JSON/CSV/video
plumbing. MediaPipe also processes the same video without replay to exercise
decode/inference/missing-pose paths. A rendered skeleton is not a real-person
pose benchmark. Processing FPS includes overlay and encoding; it is not a
guarantee for a physical webcam.

## Reproduction

Run all commands in the existing training root. Preserve the original start
timestamp when enforcing the six-hour budget. Never print environment/keys.

```bash
cd /workspace/training/Sigmate
export PYTHONDONTWRITEBYTECODE=1
export PIP_CACHE_DIR=/workspace/training/cache/pip
export XDG_CACHE_HOME=/workspace/training/cache
export MPLCONFIGDIR=/workspace/training/cache/matplotlib
export HF_HOME=/workspace/training/cache/huggingface
export TMPDIR=/workspace/training/tmp
mkdir -p "$PIP_CACHE_DIR" "$MPLCONFIGDIR" "$HF_HOME" "$TMPDIR"
python3 -m venv /workspace/training/.venv
/workspace/training/.venv/bin/python -m pip install -r ai/sigmate-ai-demo/requirements-coach.txt
/workspace/training/.venv/bin/python ai/sigmate-ai-demo/scripts/download_mmfit.py
export PYTHONPATH="$PWD/ai/sigmate-ai-demo/src"
# This run already completed its five-round budget. This command is for a new run.
/workspace/training/.venv/bin/python -m sigmate_ai.coach.train \
  --start-utc "$(cat /workspace/training/logs/start-utc.txt)"
/workspace/training/.venv/bin/python -m pytest -q ai/sigmate-ai-demo/tests
```

Video or webcam, using the committed reference artifacts:

```bash
/workspace/training/.venv/bin/python ai/sigmate-ai-demo/webcam_demo.py \
  --exercise push_up --source /workspace/training/example.mp4 --headless \
  --output-dir /workspace/training/sessions/my-video \
  --font /workspace/training/cache/fonts/NotoSansKR.ttf
/workspace/training/.venv/bin/python ai/sigmate-ai-demo/webcam_demo.py \
  --exercise squat --camera 0 \
  --output-dir /workspace/training/sessions/my-webcam
```

Output directories must be new. q/Esc ends an interactive session. Files:
overlay.mp4, frames.jsonl, summary.json, repetitions.csv. The per-frame JSON
contains signed feature errors and cues; per-rep JSON contains DTW distance,
signed joint/feature errors, error types/directions, joints, and Korean cues.
Unfinished repetitions are not promoted to completed rep summaries.
No pose is a withheld result, not a zero-error observation.

Use --counter rule for the legacy untrained threshold-only mode. TCN/ST-GCN
remain unavailable in this server's base checkout. Save paths must remain
under /workspace/training on this server. --max-seconds defaults to 600 per
demo session, independently of the experiment's total budget.

A Korean font is required for readable Korean pixels. On Windows the existing
Malgun font is supported. For Linux, supply --font or SIGMATE_FONT; this run
used Noto Sans KR in /workspace/training/cache/fonts. No system font install.

## Commit policy

Commit only code, small reference JSON, download/smoke scripts, README and docs.
No dataset, video, pose replay, model bundle, venv, cache, credential or large
checkpoint belongs in Git. Server push authentication was unavailable during
preflight; do not create a new authentication route to work around it.

Final checked disk use: 5.73 GB; elapsed 18.3 minutes.
Tests: 8 passed, pip check clean, Korean glyph and saved red overlay pixels verified.
Synthetic hips-sag live E2E: 392/428 cue frames, first cue on zero-based frame 3;
both hips highlighted and 11/11 reps counted. See bad-e2e-metrics.json.
GitHub push dry run failed for lack of HTTPS authentication. No new credentials were made.
