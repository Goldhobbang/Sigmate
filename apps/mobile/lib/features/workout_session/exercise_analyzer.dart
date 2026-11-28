import 'dart:math' as math;
import 'dart:ui';

import 'package:camera/camera.dart';

abstract interface class ExerciseAnalyzer {
  Stream<ExerciseAnalysis> analyze({
    required String exercise,
    required Stream<CameraImage> cameraFrames,
  });
}

class PosePoint {
  const PosePoint({required this.x, required this.y, required this.visibility});

  /// Normalized image coordinate. `0` is the left edge and `1` is the right edge.
  final double x;

  /// Normalized image coordinate. `0` is the top edge and `1` is the bottom edge.
  final double y;
  final double visibility;
}

class PoseSnapshot {
  const PoseSnapshot({required this.points});

  final List<PosePoint> points;

  static const connections = <(int, int)>[
    (7, 2),
    (2, 0),
    (0, 5),
    (5, 8),
    (11, 12),
    (11, 23),
    (12, 24),
    (23, 24),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (23, 25),
    (25, 27),
    (27, 29),
    (24, 26),
    (26, 28),
    (28, 30),
  ];
}

class ExerciseAnalysis {
  const ExerciseAnalysis({
    required this.observedAt,
    this.repetitionCount,
    this.feedback,
    this.pose,
    this.status,
  });

  final DateTime observedAt;
  final int? repetitionCount;
  final String? feedback;
  final PoseSnapshot? pose;
  final String? status;
}

enum ExercisePhase { unknown, extended, flexed }

/// Same hysteresis as the Python demo. These thresholds are unverified starting
/// values, not a trained model and not a clinical measurement.
class RuleRepCounter {
  ExercisePhase phase = ExercisePhase.unknown;
  int repetitions = 0;
  ExercisePhase? _pending;
  int _pendingCount = 0;
  bool _sawFlexed = false;

  static const confirmFrames = 4;

  void reset() {
    phase = ExercisePhase.unknown;
    repetitions = 0;
    _pending = null;
    _pendingCount = 0;
    _sawFlexed = false;
  }

  String update({required bool stable, required ExercisePhase? observed}) {
    if (!stable || observed == null) {
      _pending = null;
      _pendingCount = 0;
      return 'withheld';
    }
    if (observed == ExercisePhase.unknown) {
      _pending = null;
      _pendingCount = 0;
      return 'pending';
    }
    if (observed == _pending) {
      _pendingCount += 1;
    } else {
      _pending = observed;
      _pendingCount = 1;
    }
    if (_pendingCount < confirmFrames) {
      return 'pending';
    }
    if (phase != observed) {
      if (phase == ExercisePhase.flexed &&
          observed == ExercisePhase.extended &&
          _sawFlexed) {
        repetitions += 1;
        _sawFlexed = false;
      }
      if (observed == ExercisePhase.flexed) {
        _sawFlexed = true;
      }
      phase = observed;
    }
    return 'accepted';
  }
}

class ExerciseRule {
  const ExerciseRule({
    required this.flexedBelow,
    required this.extendedAbove,
    required this.chains,
  });

  final double flexedBelow;
  final double extendedAbove;
  final ((int, int, int), (int, int, int)) chains;

  static const pushUp = ExerciseRule(
    flexedBelow: 95,
    extendedAbove: 155,
    chains: ((11, 13, 15), (12, 14, 16)),
  );
  static const squat = ExerciseRule(
    flexedBelow: 100,
    extendedAbove: 160,
    chains: ((23, 25, 27), (24, 26, 28)),
  );

  static ExerciseRule? forExercise(String exercise) {
    return switch (exercise) {
      'push_up' => pushUp,
      'squat' => squat,
      _ => null,
    };
  }
}

double? angleDegrees(PosePoint a, PosePoint b, PosePoint c) {
  final baX = a.x - b.x;
  final baY = a.y - b.y;
  final bcX = c.x - b.x;
  final bcY = c.y - b.y;
  final denominator = math.sqrt(baX * baX + baY * baY) *
      math.sqrt(bcX * bcX + bcY * bcY);
  if (denominator < 1e-8) {
    return null;
  }
  final cosine = ((baX * bcX + baY * bcY) / denominator).clamp(-1.0, 1.0);
  return math.acos(cosine) * 180 / math.pi;
}

ExercisePhase? observePhase({
  required double? angle,
  required ExerciseRule rule,
  required ExercisePhase previous,
}) {
  if (angle == null || angle.isNaN) {
    return null;
  }
  if (angle <= rule.flexedBelow) {
    return ExercisePhase.flexed;
  }
  if (angle >= rule.extendedAbove) {
    return ExercisePhase.extended;
  }
  return previous;
}

class RulePoseDecision {
  const RulePoseDecision({
    required this.stable,
    required this.feedback,
    required this.repetitions,
    required this.counterState,
    this.angle,
  });

  final bool stable;
  final String feedback;
  final int repetitions;
  final String counterState;
  final double? angle;
}

const minLandmarkVisibility = 0.5;
const angleDisagreementDegrees = 35.0;

RulePoseDecision decideRulePose({
  required String exercise,
  required PoseSnapshot? pose,
  required RuleRepCounter counter,
}) {
  final rule = ExerciseRule.forExercise(exercise);
  if (rule == null || pose == null || pose.points.length < 33) {
    final state = counter.update(stable: false, observed: null);
    return RulePoseDecision(
      stable: false,
      feedback: '관절을 아직 읽지 못했습니다. 횟수를 올리지 않습니다.',
      repetitions: counter.repetitions,
      counterState: state,
    );
  }

  double? sideAngle((int, int, int) chain) {
    final points = [
      pose.points[chain.$1],
      pose.points[chain.$2],
      pose.points[chain.$3],
    ];
    if (points.any((point) => point.visibility < minLandmarkVisibility)) {
      return null;
    }
    return angleDegrees(points[0], points[1], points[2]);
  }

  final left = sideAngle(rule.chains.$1);
  final right = sideAngle(rule.chains.$2);
  double? angle;
  var stable = true;
  if (left == null && right == null) {
    stable = false;
  } else if (left == null || right == null) {
    angle = left ?? right;
  } else if ((left - right).abs() > angleDisagreementDegrees) {
    stable = false;
  } else {
    angle = (left + right) / 2;
  }

  final observed = observePhase(
    angle: angle,
    rule: rule,
    previous: counter.phase,
  );
  final state = counter.update(stable: stable, observed: observed);
  final feedback = !stable
      ? '검출이 불안정합니다. 전신이 보이게 위치를 조정하세요. 횟수는 보류됩니다.'
      : state == 'pending'
      ? '동작을 확인하는 중입니다.'
      : '규칙 기반 각도만 사용합니다. 학습된 자세 점수는 아닙니다.';
  return RulePoseDecision(
    stable: stable,
    feedback: feedback,
    repetitions: counter.repetitions,
    counterState: state,
    angle: angle,
  );
}

Offset poseOffset(PosePoint point, Size size, {required bool mirror}) {
  final x = mirror ? 1 - point.x : point.x;
  return Offset(x * size.width, point.y * size.height);
}
