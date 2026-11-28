# Coach v2 and Flutter integration

Branch: training_improvements. Base commit: f4ad546.
Start: 2026-11-28 20:06 UTC / 2026-11-29 05:06 KST.
Hard deadline: 23:06 UTC / 08:06 KST, including setup, downloads and checks.
No Pod operations are permitted or performed.

## Python bug fixes

- Count from one visible elbow/knee chain rather than requiring 70% of all
  body joints. Low-confidence joints stay missing; no fabricated confidence.
- Preserve the counter's phase/armed state across up to one second of missing
  frames. Missing frames cannot create transitions/counts or posture cues.
  Longer gaps discard the incomplete cycle. Short gaps in completed-rep
  analysis can be interpolated; a held tracking result is explicitly unstable.
- Detect depth and short ROM from unwarped repetition angle extrema/ROM.
  DTW matching otherwise absorbs amplitude deficits. Limits are calibrated
  using training subjects only: bottom-angle 95th percentile + 3 degrees,
  low-ROM 10th percentile * 0.85 with a training median-bottom gate.
- Hold completed-rep cues for 0.8 seconds so they remain visible.
- Gate knee-in and elbow-width cues by shoulder/hip width relative to torso:
  ratio below 0.40 means profile/unknown; withhold these projected-width claims.
  Front-view elbow width uses a conservative geometry threshold 1.65 rather
  than the corrupted variance from predominantly side-view training poses.
  This front elbow rule is tested geometrically, not validated on real people.
- Use finite-count means; all-missing channels remain NaN internally and null
  in JSON, without numpy empty-slice warnings.
- Detect the visible source region before annotations. Text is bright on a
  dark translucent box, wrapped to the source width, including letterboxing.

## Flutter implementation

The server base app had a manual count screen with no camera analyzer.
The new session screen actually instantiates ML Kit PoseDetector through
google_mlkit_pose_detection, using the Camera2 camera_android implementation.
Camera access is permission mediated by the camera plugin; audio is disabled.
Detection runs on-device. Image processing stays on the phone.

The same 17-joint contract and 48-step JSON references are bundled in
assets/coach. The Dart engine implements image-space features, adaptive
hysteresis, tracking gaps, view gating, signed errors, per-rep banded DTW,
K-frame cues and highlighted joints. The Session screen displays live counts,
a skeleton and red problem joints and a bright Korean status overlay.
PoseAssessmentCard explains held/lost tracking. One missing arm may be ignored
for counting; cues still require their own observed geometry.

Camera orientation is portrait locked. NV21 single-plane and three-plane
YUV420 (with row padding/pixel stride) are handled on Android; BGRA is used
on iOS. Busy frames are skipped instead of accumulating inference requests.
Backgrounding pauses camera use and requires explicit resume.

Finishing writes per-rep errors and DTW/signed features to a JSON file in the
app's private documents directory. SessionResultScreen shows every completed
rep's Korean cues. The old API save action remains optional; the local report
is already saved without an API. Unfinished repetitions are not counted.
Counts are labelled rule_based, not manual. The API receives only its existing
session contract; local file paths/raw per-rep results are not sent to it.

A debug-build video picker on the session screen selects an Android video.
A private MethodChannel decodes frames with MediaMetadataRetriever, corrects
rotation metadata, samples at 100ms source intervals, runs ML Kit on those
frames, and feeds the very same Dart coach. Video decode is off the UI thread.
It displays the decoded frame and pose overlay. This is a debug replay path,
not real-time playback or an upload endpoint. No external service is exposed.

Flutter 3.50.1 / Dart 3.14.0 are installed under /workspace/training/tools.
Flutter 3.50 deprecates flutter/material.dart, so Material imports now use
the official material_ui package. Other existing UI behavior is preserved.
Android compile/target SDK is fixed at 36 and min SDK at 24. Debug packaging
keeps native symbols, avoiding an NDK install solely to strip prebuilt libs.
Gradle uses its smaller binary distribution.

## Python checks

15 pytest tests pass, covering the original seven mathematical/counter cases,
CLI integration, 165 missing frames out of 430, single-arm counting,
profile valgus suppression, depth/ROM, all pushup cue paths, finite means,
and readable letterboxed text.

The 165/430 dropout fixture counts 3/3. It is a synthetic regression case,
not a remeasurement of pushup B: no original B video was supplied under the
authorized training root. Do not claim its real 0/3 issue has been measured fixed.

## flutter analyze

Passed with no issues on the server using the dedicated SDK. See logs under
/workspace/training/logs/phase2. No system package installation was used.

## Flutter tests

Seven core/unit and widget tests pass and cover known joint angles, time-based dropout
counting, Python/Dart reference replay count/cue/DTW parity, profile gating,
YUV stride packing, held-tracking UI and completed session error summaries.
These tests do not exercise a physical camera, native ML Kit or video decoder.

## Debug APK

Pending the user's disk-budget decision. No successful APK build is claimed.
Installing Flutter, Android SDK and pub dependencies increased total use to
approximately 17.2 GB, exceeding the inherited 15 GB limit. This was detected
after SDK installation; further large downloads/builds were suspended.
No original file was deleted to make room. The user was asked to approve a
temporary 25 GB cap or cleanup only the newly installed Android SDK with APK
build omitted. No cleanup or cap increase has been inferred from silence.

## Held-out metrics

test-metrics.json records one final evaluation after train-only calibration.
Counting is unchanged: 30 sets, MAE 0.0667, exact set agreement 96.67%.
Squat MAE 0; pushup MAE 0.1333, 2 reps still missed in one set.
Synthetic macro F1: 0.7697; micro F1: 0.7500.
Shallow squat F1: 0.7656; short pushup ROM F1: 0.8842.
Joint precision 0.8174, recall 0.8950, F1 0.8544.
Candidate-normal false-positive rate: 20%, still material.
Raw elbow-flare F1 is 0.254, limited by side-view gating and false positives.
The metrics retain all original synthetic labels, including unobservable
side-view elbow cases; they were not silently dropped to increase F1.

No expert good/bad quality labels exist in MM-Fit. These scores do not establish
real-user coaching accuracy. The held-out test was not used to tune thresholds.

## Remaining limits

- Original pushup B / real outdoor video is untested without its file.
- Physical device permissions, preview/landmark alignment, native video replay,
  thermal FPS and release behavior require device validation.
- Native iOS build and ML Kit resource bundle setup are not validated on Linux.
  Android is the debug video target.
- Flutter overlay video recording/export is not implemented. Live overlays and
  per-rep local JSON are implemented; Python overlay MP4 saving remains.
- API-backed history has not been replaced with a new mobile sync service.
- False positives and partial-cycle behavior remain visible in the reports.

## Commands

All server writes stay under /workspace/training. Do not print key/token values.

```bash
cd /workspace/training/Sigmate
export PYTHONDONTWRITEBYTECODE=1
export XDG_CONFIG_HOME=/workspace/training/config
export XDG_CACHE_HOME=/workspace/training/cache
export PUB_CACHE=/workspace/training/cache/pub
export GRADLE_USER_HOME=/workspace/training/cache/gradle
export ANDROID_USER_HOME=/workspace/training/cache/android
export ANDROID_HOME=/workspace/training/tools/android
export ANDROID_SDK_ROOT="$ANDROID_HOME"
export JAVA_HOME=/workspace/training/tools/jdk
export JAVA_TOOL_OPTIONS="-Duser.home=/workspace/training/cache/java-home -Djava.io.tmpdir=/workspace/training/tmp"
export TMPDIR=/workspace/training/tmp
export TAR_OPTIONS=--no-same-owner
export PATH="/workspace/training/tools/flutter/bin:$JAVA_HOME/bin:$PATH"
PYTHONPATH=ai/sigmate-ai-demo/src /workspace/training/.venv/bin/python -m pytest -q ai/sigmate-ai-demo/tests
cd apps/mobile
flutter analyze
flutter test --no-pub
# Only after the disk cap is resolved:
flutter build apk --debug --target-platform android-arm64
```


Native video orientation source: Android framework retriever JNI applies
mRotationAngle when creating the returned Bitmap. The bridge uses that upright
Bitmap and avoids a second rotation:
https://android.googlesource.com/platform/frameworks/base/+/refs/heads/main/media/jni/android_media_MediaMetadataRetriever.cpp

Camera format/rotation integration follows the plugin author's example:
https://github.com/flutter-ml/google_ml_kit_flutter/blob/master/packages/example/lib/vision_detector_views/camera_view.dart
https://pub.dev/packages/camera_android
