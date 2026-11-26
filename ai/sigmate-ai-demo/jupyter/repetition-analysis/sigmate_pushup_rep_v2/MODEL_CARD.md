# Sigmate pushup repetition analysis experiment

This package keeps the previous side-only classifier as the primary clip judgment. The repetition classifier is experimental and is not promoted.

Training uses original clip labels on 40 clips from 20 development participants. The 8 comparison clips are from 4 other participants. That comparison cohort was reused in earlier experiments, so it is not a fresh independent test.

Previous side classifier: 5/8 (62.5%) comparison accuracy; participant-separated nested development CV 75%.
Repetition classifier: 62.5% comparison accuracy; selected configuration OOF 65.0%; nested development CV 45.0%.
Confusion matrix [bad, good]: [[2, 2], [1, 3]]. Accuracy includes all 8 clips, before operational abstention. See verification.json for operational statuses.

Eight fixed configurations (Lite/Full x SVM/logistic/two MIL regularizations) were compared on participant-grouped development folds. Model configuration was frozen before computing this experiment's test outcomes. The selected model is lite_logistic.

Each repetition has chronological start, bottom, and end estimates. Fourteen aspect-corrected 2D features measure elbow depth/range, shoulder travel, hip alignment and body bending. Long missing runs are never interpolated across. Upright background actors are rejected by a label-independent horizontal-torso quality gate. Extreme bad postures may consequently become unmeasurable. Segmentation is estimated, not ground-truth counted.

There are no repetition-level or joint-error labels. No clip label was copied to every repetition. MIL candidates use clip-label bags. The selected logistic model pools per-repetition feature quantiles. Neither the measured angles nor model scores establish which joint is wrong. Scores are uncalibrated.

Visual review found an upright background person selected in early frames of subject 001 good side in both pose pipelines; blurred/unstable joints in subject 011 good side; high landmark coverage in subjects 013 and 021 bad side despite clip errors. These sampled-frame reviews are not exhaustive motion annotation. Review frames of test subjects were inspected before this redesign, so the repeated test cannot establish unbiased generalization.

The weaker nested result indicates unstable model selection and insufficient evidence for replacing the existing model. Use the repetitions as diagnostic measurements. New users and repetition/error annotations are needed to validate correction feedback.

Open Sigmate_Pushup_Repetition_Model.ipynb and Run All. Upload a side-view video or enter its server path. The existing classifier supplies the overall judgment; the new engine supplies repetition measurements and an overlay preview. Front/diagonal views are unsupported. Torch is needed by the existing extraction module; no GPU is required for these classifiers.
