# Mendeley quality extension: method and execution

This extends training_improvements at 00e8f29. The existing MM-Fit artifacts,
DTW coach, camera/video input, overlay/session exports and on-device Flutter
coach remain available. No Pod operation is part of this workflow.

## Limits and storage

The wall-clock start is recorded in /workspace/training/logs/mendeley/start-utc.txt.
At most five unique improvement rounds or six total hours, including downloads,
preprocessing and tests, are permitted. Every training round checks the budget.
Total /workspace/training usage is limited to 15,000,000,000 bytes.

Regenerable Android/Flutter/JDK/pub tools from the previous task were removed
inside the authorized root to resolve the prior 17.2GB overrun. Dart was preserved.
Verified extracted data were retained; duplicate downloaded ZIPs were removed.
A sparse minimal Flutter SDK was then restored only for analyze/test, without
Android SDK/JDK/APK downloads. No system packages or original project files
outside training were modified. GPU/compiler/model caches are also inside training.

## Data and splits

See datasets.md, mendeley-download-summary.json, mendeley-data-audit.json and
mendeley-split.json. The source page describes 26 participants; selected raw
pushup/squat files actually contain 25 participant IDs and 294 MP4s.

A fixed seed allocates whole participants to train/validation/test. Candidate
allocations minimize exercise/view/quality clip-count imbalance; every cell
must appear in each split. Only label/cell counts, never model outcomes, are
used in this stratification. Repetitions of a clip and workouts of a participant
cannot cross the holdout boundary.

MediaPipe Pose Landmarker lite uses an integer frame stride with target 12 fps
(typically 12-15 effective source fps), preserving aspect ratio. The original
source timestamps are retained; segmentation uses nominal 12 fps. Counts of
Mendeley reps are algorithmic segments, not timing/count ground truth. Its 33 landmarks map explicitly to the same shared
17-joint contract. Frames require average body visibility >=0.55 and visible
shoulder/hip centres. Clips need at least 20 reliable frames and 35% reliable
coverage; extrema segmentation must yield usable windows. Reps need >=65%
finite model features. Excluded clips and reasons are retained in the audit.

The model input is 48 x 35: normalized body joint x/y *0.15 plus normalized
angles, widths and signed hip offset. Normalization is hip-centred, torso-scaled
and anatomically mirrored, as in the existing coach. Missing values remain
missing until training-only standardization/imputation. Python and Dart use
the same finite reductions, resampling and NaN behavior.

## Noise and five-round protocol

Original good/bad is a **clip-level** label inherited weakly by segmented reps.
It is neither a per-rep expert judgment nor a joint-specific error annotation.

Four-fold participant-grouped OOF Logistic Regression estimates disagreement
on training subjects only. An original label assigned <20% probability is
flagged as suspected noise and gets weight 0.3 in the noise-aware candidate.
Original labels and OOF probabilities remain in mendeley-oof-label-audit.json.
This is an OOF disagreement heuristic, not a formal cleanlab guarantee.

Round 1: pooled feature LogReg baseline, balanced classes.
Round 2: only OOF suspected-label weighting changes.
Round 3: only the model changes to a tiny two-layer 1D CNN (16 channels).
Round 4: only unlabelled MM-Fit 3D projection consistency is added.
Round 5: only temporal-warp augmentation is added.

If there is no >=0.005 automatic-view validation macro-F1 improvement over
baseline by round 3, stop early. The round winner is selected on validation
participants. Test subjects are evaluated once after selection. Class
imbalance is balanced in both classifier families. Per-rep weak-label F1,
original-clip aggregate F1 and known/automatic-view variants are distinguished.

MM-Fit has no good/bad truth. Its original training-participant 3D repetitions
are randomly rotated/projected to create *unlabelled* same-pose consistency
pairs, within the same exercise. They never receive invented quality labels.
If early stopping prevents round 4, this classifier regularizer is not claimed
as applied. Small 3D anchors are still used in the separate view templates.

## View templates and joint cues

Six templates combine Mendeley train-good reps with five unlabelled MM-Fit 3D
anchors per exercise/view. Strong OOF-suspected good reps are not used as normal
template examples; their raw labels/files remain preserved. The original
MM-Fit reference JSONs are not overwritten.

Train-good distributions recalibrate angle envelopes and depth/ROM limits per
view. Good/bad DTW residual aggregates provide cue-priority weights only.
Anatomical directions and Korean cue mappings remain explicit geometric rules.
A bad label does not imply any particular faulty joint. The residual audit
documents this limitation. A bad classifier result prioritizes already supported
cues; it never invents a joint-error label when none is observable.

Automatic view detection is another small pose-feature LogReg. At confidence
>=0.60 the matching reference is selected; otherwise the current/base reference
is retained. Profile/unknown geometry withholds projected knee-valgus/elbow-width
claims. Quality uses its predicted view and reports confidence.

The extended mode permits angular excursions >=12 degrees so a small-ROM
attempt can reach a completed-rep quality/ROM cue. The legacy --no-quality mode
retains the original counter settings. Both 12/18 degree settings have zero
count MAE on the MM-Fit validation participant; final test results are recorded
separately. Missing frames cannot create transitions or cues.

## Portable format and app behavior

The selected model is exported as small JSON, including a linear or CNN
classifier, standardizers and view model. Runtime NumPy and pure Dart implement
the identical operations; no Torch or network service is needed on the phone.
This is the requested app-loadable lightweight alternative to TFLite, not a
claim that a .tflite file was generated.

Flutter bundles the JSON in assets/quality. On each completed rep it displays
good/bad estimated probabilities and stores them with the per-rep report.
They are uncalibrated model probabilities, not medical or expert scores.
Low-observability reps abstain. View templates are selected automatically.
The session and result scroll areas use SafeArea; the obsolete home banner is
replaced. Existing camera input, Android debug video picker and local summaries
remain. Overlay recording in Flutter is not newly implemented.

Python webcam_demo.py uses the same artifact, retains --source and saved overlay
MP4/JSON/CSV, and offers --no-quality for the existing MM-Fit-only path.

## Verification interpretation

mendeley-test-metrics.json: final participant-held-out form classifier results.
mendeley-regression.json: unchanged count source and synthetic-rule regression.
mendeley-residual-audit.json: train-only joint/angle differences, not joint GT.
mendeley-python-latency.json and mendeley-dart-latency.json: CPU/VM measurements
on this RunPod, including features/view/classification. **Not physical phone
latency**; native pose detection and real-device thermal behavior are not timed.
mendeley-e2e.json: actual selected test videos through detector, classifier and
saved session plumbing only; not an additional accuracy estimate.

Raw videos, bulk extracted poses and checkpoints are excluded from Git.
A small held-out coordinate fixture is included solely for numeric portability
tests under the source CC BY 4.0 attribution recorded in datasets.md.

## Release decision after the fixed-artifact regression check

The new automatically selected view templates scored synthetic cue macro F1
0.6108, below both the requested historical 0.638 and the parent 0.7697.
They are therefore **not silently enabled as the default**. Python requires
--experimental-view-templates; the Flutter debug build provides a clearly
labelled opt-in. View selection is automatic within that opt-in.

Default mode preserves the better MM-Fit envelopes/rules while adding quality
probabilities, view reporting and train-residual cue ranking. No model weights,
per-view thresholds or participant split were changed after test inspection.
This is a conservative release decision, not a claimed accuracy improvement.
The old --no-quality path is still available. New templates remain exported
and reproducible for further investigation.

Selected quality classifier: round 1 LogReg. Round 2 noise downweighting and
round 3 tiny CNN did not achieve the 0.005 validation-gain criterion. Early stop
was required after round 3. Classifier consistency/temporal-warp rounds 4/5 were
not run; MM-Fit 3D anchors were applied to the separate templates. OOF suspicion
flags remain for inspection, and suspect-good exclusions apply to those templates.

The held-out pushup classifier is weak (automatic-view rep macro F1 0.4264),
so the app labels the result experimental and displays its limitation.
Squat is 0.7210 on weak rep labels, 0.8212 on clip aggregation. These are
accepted-clip results, not general real-user accuracy.
