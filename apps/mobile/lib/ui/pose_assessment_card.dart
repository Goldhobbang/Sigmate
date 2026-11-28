import 'package:material_ui/material_ui.dart';
import 'package:sigmate/pose/coach_engine.dart';

class PoseAssessmentCard extends StatelessWidget {
  const PoseAssessmentCard({super.key, required this.frame});
  final CoachFrame? frame;
  @override
  Widget build(BuildContext context) {
    final f = frame;
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              '모범 동작 대조 · ${f?.count ?? 0}회',
              style: Theme.of(context).textTheme.titleLarge,
            ),
            Text(
              f == null
                  ? '카메라 또는 영상으로 시작하세요.'
                  : !f.stable
                  ? (f.tracking == 'held'
                        ? '포즈를 잠시 놓쳤습니다. 사이클을 유지합니다.'
                        : '전신이 보이도록 촬영해 주세요.')
                  : f.cues.isEmpty
                  ? '동작을 이어가세요.'
                  : f.cues.join('\n'),
            ),
            const SizedBox(height: 4),
            const Text('관절이 보이는 구간에서만 자세 피드백을 제공합니다.'),
          ],
        ),
      ),
    );
  }
}

class PoseOverlayPainter extends CustomPainter {
  PoseOverlayPainter(this.pose, this.joints, this.imageSize);
  final List<PosePoint> pose;
  final Set<int> joints;
  final Size imageSize;
  @override
  void paint(Canvas canvas, Size size) {
    if (imageSize.isEmpty) return;
    Offset point(int j) => Offset(
      pose[j].x * size.width / imageSize.width,
      pose[j].y * size.height / imageSize.height,
    );
    final line = Paint()
      ..color = Colors.greenAccent
      ..strokeWidth = 2;
    for (final edge in coachEdges) {
      if (pose[edge.$1].valid && pose[edge.$2].valid) {
        canvas.drawLine(point(edge.$1), point(edge.$2), line);
      }
    }
    for (int j = 0; j < pose.length; j++) {
      if (pose[j].valid) {
        canvas.drawCircle(
          point(j),
          joints.contains(j) ? 7 : 3,
          Paint()
            ..color = joints.contains(j)
                ? Colors.redAccent
                : Colors.greenAccent,
        );
      }
    }
  }

  @override
  bool shouldRepaint(covariant PoseOverlayPainter oldDelegate) => true;
}
