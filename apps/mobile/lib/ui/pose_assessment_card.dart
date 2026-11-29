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
            if (f?.quality != null && f!.quality!["available"] != false) ...[
              const SizedBox(height: 6),
              const Text('실험적 good/bad 추정'),
              if (f.quality!['warning'] is String)
                Text(f.quality!['warning'] as String),
              Text(
                '최근 회차 good ${((f.quality!["good_probability"] as num) * 100).toStringAsFixed(0)}% · '
                'bad ${((f.quality!["bad_probability"] as num) * 100).toStringAsFixed(0)}% · '
                '${f.quality!["view"]}',
              ),
              if ((f.quality!["bad_probability"] as num) >= .5 &&
                  f.cues.isEmpty)
                const Text('모범 동작과 차이가 있습니다. 촬영 각도와 동작을 확인해 주세요.'),
            ],
            if (f?.quality?['available'] == false)
              const Text('가시성 부족으로 이번 회차의 good/bad 추정을 보류했습니다.'),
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
