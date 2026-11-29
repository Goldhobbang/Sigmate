import 'dart:math' as math;

import 'package:sigmate/pose/coach_engine.dart';

// Hand-defined kinematic test input. Contains no dataset or recorded human poses.
List<List<PosePoint>> syntheticDeviationPose(String exercise, String kind) {
  return List.generate(48, (t) {
    final depth = (1 - math.cos(t * 2 * math.pi / 47)) / 2;
    List<List<double>> a;
    if (exercise == 'squat') {
      final dy = .16 * depth;
      a = [
        [.5, .13 + dy],
        [.48, .12 + dy],
        [.52, .12 + dy],
        [.46, .14 + dy],
        [.54, .14 + dy],
        [.35, .30 + dy],
        [.65, .30 + dy],
        [.30, .43 + dy],
        [.70, .43 + dy],
        [.28, .56 + dy],
        [.72, .56 + dy],
        [.43, .55 + dy],
        [.57, .55 + dy],
        [.40, .77],
        [.60, .77],
        [.38, .95],
        [.62, .95],
      ];
    } else {
      final dy = .14 * depth;
      a = [
        [.17, .33 + dy],
        [.16, .32 + dy],
        [.18, .32 + dy],
        [.15, .34 + dy],
        [.19, .34 + dy],
        [.25, .40 + dy],
        [.27, .40 + dy],
        [.27, .57],
        [.29, .57],
        [.18, .68],
        [.20, .68],
        [.55, .43 + .08 * depth],
        [.57, .43 + .08 * depth],
        [.73, .46],
        [.75, .46],
        [.88, .46],
        [.90, .46],
      ];
    }
    if (kind == 'joint_shift' && t >= 8 && t < 23) {
      a[14][1] += .35;
      a[8][0] -= .20;
    }
    final p = a.map((r) => PosePoint(r[0], r[1])).toList();
    if (kind == 'short_gap' && t >= 10 && t < 13) {
      for (final j in [5, 6, 11, 12]) {
        p[j] = const PosePoint.missing();
      }
    }
    return p;
  });
}
