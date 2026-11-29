# Mendeley v3 results

The extension was implemented and measured, but it did **not** yield a reliable
pushup form classifier. The selected lightweight model is the LogReg baseline.
Noise downweighting and the tiny CNN did not provide the required validation
gain, so the prescribed early stop triggered after three rounds.

## Data

- Published description: 26 participants. Actual selected files: 25 participant IDs.
- Downloaded: 294 pushup/squat MP4s, 881,487,550 bytes.
- Included: 270 clips / 2,836 segmented repetitions. Excluded: 24 clips:
  19 lacked reliable rep features, 3 lacked reliable frame coverage,
  2 had no complete repetition extrema.
- Split: 15 training, 5 validation, 5 test participants.
- OOF suspected labels: 257 of 1,670 training reps. Original labels were kept.
  Noise-aware candidates used weight 0.3; that classifier candidate was not selected.
  Suspect-good reps were not used as view-template normal examples.
- License and attribution: datasets.md, CC BY 4.0 observed at download.

## Final held-out classification

These are **weak repetition labels inherited from clips**, not expert per-rep GT.
The table uses the automatic-view pipeline and groups results by original view.

| View | Pushup macro F1 (reps) | Squat macro F1 (reps) |
|---|---:|---:|
| Front | 0.3462 (17) | 0.7336 (136) |
| Side | 0.3893 (111) | 0.6442 (86) |
| Diagonal | 0.4659 (92) | 0.7415 (140) |
| All | 0.4264 (220) | 0.7210 (362) |

Mean automatic-view rep macro F1: 0.5737.
Original-clip aggregated macro F1: pushup 0.4153, squat 0.8212.
View classification accuracy: pushup 0.9909, squat 0.9558.
The test participants were evaluated after validation selection; test outcomes
did not retune the model or individual view thresholds.

See mendeley-round-1.json to mendeley-round-3.json and rounds.md:
validation automatic-view mean F1 0.6455 / 0.6248 / 0.6452.
Round 1 selected. Classifier augmentation rounds 4/5 were not run because
early stopping was required. Six separate templates do include MM-Fit 3D
training-only anchors.

## Existing coach regression and release guard

MM-Fit held-out counting MAE remains 0.0667, exact-set agreement 96.67%.
Mendeley supplies no annotated rep counts, so no invented Mendeley count MAE
is reported.

Historical requested synthetic cue F1: 0.638.
Parent/current preserved MM-Fit cue F1: 0.7697.
New automatic view-template cue F1: 0.6108 (regression).

The old envelopes/rules therefore remain the default. The classifier's
probabilities/view estimate and residual-based cue ranking are integrated,
while view-template replacement requires an explicit experimental option.
No bad label is interpreted as a faulty-joint truth label. Both model-family
limitations and the weak pushup result are visible in the app.

## Python checks

22 pytest tests passed, including portable CNN parity, missing-data abstention,
small-ROM attempts and default-template regression guarding.

## Flutter analyze

No issues found with the restored sparse SDK.

## Flutter tests

9 tests passed, including actual learned-model probability/view parity on
12 held-out coordinate fixtures, existing counting/DTW, camera stride packing,
tracking and probability/result UI.

## End-to-end video

Two actual Mendeley held-out videos passed detector -> classifier -> overlay
MP4 -> per-rep JSON/CSV plumbing. Each produced 17 quality events. These counts
are *not* ground-truth accuracy claims. See mendeley-e2e.json.
The poor pushup probability predictions remain visible in that record.

## Latency

Dart VM on this RunPod: mean 1.162ms, p95 1.574ms over 120 classifier calls,
including resampling, pose features, view detection and quality inference.
Python timings are in mendeley-python-latency.json.
**Physical-phone inference latency and native detector performance remain
unmeasured.** These are host CPU timings, not on-device benchmark claims.

## Remaining limits

Pushup quality classification is weak and must remain experimental. The new
view templates regress synthetic cue accuracy, so default activation is blocked.
Quality labels are noisy clip-wide labels; most raw-video reps have no expert
timing/joint annotations. Real camera domain transfer and physical-device
latency/behavior require measurement. Flutter overlay video recording was not
added; Python overlay/session output remains.
