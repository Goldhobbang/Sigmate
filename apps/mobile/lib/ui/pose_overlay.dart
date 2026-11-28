import 'package:flutter/material.dart';
import 'package:sigmate/features/workout_session/exercise_analyzer.dart';

class PoseOverlayPainter extends CustomPainter {
  const PoseOverlayPainter({required this.pose, required this.mirror});

  final PoseSnapshot? pose;
  final bool mirror;

  @override
  void paint(Canvas canvas, Size size) {
    final current = pose;
    if (current == null || current.points.length < 33) {
      return;
    }

    final linePaint = Paint()
      ..color = const Color(0xFF7DFFB2)
      ..strokeWidth = 3
      ..strokeCap = StrokeCap.round;
    final pointPaint = Paint()..color = const Color(0xFFFFF4C8);

    for (final connection in PoseSnapshot.connections) {
      final start = current.points[connection.$1];
      final end = current.points[connection.$2];
      if (start.visibility < minLandmarkVisibility ||
          end.visibility < minLandmarkVisibility) {
        continue;
      }
      canvas.drawLine(
        poseOffset(start, size, mirror: mirror),
        poseOffset(end, size, mirror: mirror),
        linePaint,
      );
    }

    for (final point in current.points) {
      if (point.visibility < minLandmarkVisibility) {
        continue;
      }
      canvas.drawCircle(
        poseOffset(point, size, mirror: mirror),
        4,
        pointPaint,
      );
    }
  }

  @override
  bool shouldRepaint(covariant PoseOverlayPainter oldDelegate) {
    return oldDelegate.pose != pose || oldDelegate.mirror != mirror;
  }
}
