import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_pose_detection/flutter_pose_detection.dart';
import 'package:sigmate/features/workout_session/exercise_analyzer.dart';

/// Android/iOS pose path. The plugin uses MediaPipe Pose Landmarker on Android.
/// Web and desktop have no implementation, so callers must check [isSupported].
class MediaPipePoseAnalyzer implements ExerciseAnalyzer {
  MediaPipePoseAnalyzer({NpuPoseDetector? detector})
    : _detector = detector ?? NpuPoseDetector(config: PoseDetectorConfig.realtime()),
      _allowCpuFallback = detector == null;

  NpuPoseDetector _detector;
  final bool _allowCpuFallback;
  var _fellBackToCpu = false;
  var _ready = false;
  Object? _initializationError;

  bool get isReady => _ready;
  Object? get initializationError => _initializationError;

  static bool get isSupported =>
      !kIsWeb &&
      (defaultTargetPlatform == TargetPlatform.android ||
          defaultTargetPlatform == TargetPlatform.iOS);

  Future<void> initialize() async {
    if (!isSupported) {
      _initializationError = UnsupportedError(
        'MediaPipe pose detection is only connected on Android and iOS.',
      );
      return;
    }
    try {
      await _detector.initialize();
      _ready = _detector.isInitialized;
      if (!_ready) {
        _initializationError = StateError('Pose detector did not initialize.');
      }
    } catch (error, stackTrace) {
      debugPrint('MediaPipe pose detector initialization failed: $error\n$stackTrace');
      _initializationError = error;
      _ready = false;
    }
  }

  @override
  Stream<ExerciseAnalysis> analyze({
    required String exercise,
    required Stream<CameraImage> cameraFrames,
    int sensorOrientation = 90,
    bool Function()? isCounting,
  }) async* {
    final counter = RuleRepCounter();
    await for (final frame in cameraFrames) {
      if (!_ready) {
        yield ExerciseAnalysis(
          observedAt: DateTime.now(),
          feedback: _initializationError == null
              ? '포즈 모델을 준비하고 있습니다.'
              : '포즈 모델을 시작하지 못했습니다. 미리보기만 유지합니다.',
          status: 'unavailable',
        );
        continue;
      }

      try {
        final format = switch (frame.format.group) {
          ImageFormatGroup.nv21 => 'nv21',
          ImageFormatGroup.yuv420 => 'yuv420',
          _ => 'bgra8888',
        };
        final result = await _detector.processFrame(
          planes: frame.planes
              .map(
                (plane) => {
                  'bytes': plane.bytes,
                  'bytesPerRow': plane.bytesPerRow,
                  'bytesPerPixel': plane.bytesPerPixel ?? 1,
                },
              )
              .toList(),
          width: frame.width,
          height: frame.height,
          format: format,
          rotation: sensorOrientation,
        );
        final pose = _snapshot(result);
        final countingActive = isCounting?.call() ?? true;
        if (!countingActive) {
          yield ExerciseAnalysis(
            observedAt: DateTime.now(),
            feedback: pose == null
                ? '관절을 아직 읽지 못했습니다. 전신이 보이게 위치를 조정하세요.'
                : '포즈 검출 중입니다. 운동 시작을 누르면 횟수를 셉니다.',
            pose: pose,
            status: 'standby',
          );
          continue;
        }
        final decision = decideRulePose(
          exercise: exercise,
          pose: pose,
          counter: counter,
        );
        yield ExerciseAnalysis(
          observedAt: DateTime.now(),
          repetitionCount: decision.repetitions,
          feedback: decision.feedback,
          pose: pose,
          status: decision.counterState,
        );
      } catch (error) {
        if (_allowCpuFallback &&
            !_fellBackToCpu &&
            _detector.accelerationMode == AccelerationMode.gpu) {
          _fellBackToCpu = true;
          debugPrint('GPU pose inference failed; falling back to CPU delegate: $error');
          try {
            _detector.dispose();
            _detector = NpuPoseDetector(
              config: PoseDetectorConfig.realtime().copyWith(
                preferredAcceleration: AccelerationMode.cpu,
              ),
            );
            await _detector.initialize();
            _ready = _detector.isInitialized;
          } catch (fallbackError, stackTrace) {
            debugPrint('CPU pose fallback failed: $fallbackError\n$stackTrace');
            _initializationError = fallbackError;
            _ready = false;
          }
          yield ExerciseAnalysis(
            observedAt: DateTime.now(),
            feedback: _ready
                ? '포즈 분석을 CPU 모드로 전환했습니다.'
                : '포즈 모델을 시작하지 못했습니다. 미리보기만 유지합니다.',
            status: _ready ? 'standby' : 'unavailable',
          );
          continue;
        }
        debugPrint('Pose frame failed: $error');
        yield ExerciseAnalysis(
          observedAt: DateTime.now(),
          feedback: '이 프레임은 읽지 못했습니다. 횟수는 보류됩니다.',
          status: 'withheld',
        );
      }
    }
  }

  PoseSnapshot? _snapshot(PoseResult result) {
    final pose = result.firstPose;
    if (pose == null) {
      return null;
    }
    return PoseSnapshot(
      points: pose.landmarks
          .map(
            (landmark) => PosePoint(
              x: landmark.x,
              y: landmark.y,
              visibility: landmark.visibility,
            ),
          )
          .toList(),
    );
  }

  Future<void> dispose() async {
    _detector.dispose();
  }
}
