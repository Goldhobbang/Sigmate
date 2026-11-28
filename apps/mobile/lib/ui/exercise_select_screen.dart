import 'package:material_ui/material_ui.dart';
import 'package:sigmate/ui/session_screen.dart';
import 'package:sigmate/ui/widgets.dart';

class ExerciseSelectScreen extends StatelessWidget {
  const ExerciseSelectScreen({super.key});

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: const SigmateAppBar(title: '운동'),
      body: MobileFrame(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
          children: [
            const NoticeBanner(message: '1차 구현 대상은 푸시업입니다. 스쿼트는 같은 기록 흐름으로 확장할 수 있게 열어 두었습니다. 카메라 자세 평가는 아직 없습니다.'),
            const SizedBox(height: 16),
            _ExerciseCard(
              title: '푸시업',
              subtitle: '1차 대상 · 횟수는 직접 입력',
              onPressed: () => _open(context, 'push_up'),
            ),
            const SizedBox(height: 12),
            _ExerciseCard(
              title: '스쿼트',
              subtitle: '확장 대상 · 횟수는 직접 입력',
              onPressed: () => _open(context, 'squat'),
            ),
          ],
        ),
      ),
    );
  }

  void _open(BuildContext context, String exercise) {
    Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => SessionScreen(exercise: exercise)));
  }
}

class _ExerciseCard extends StatelessWidget {
  const _ExerciseCard({required this.title, required this.subtitle, required this.onPressed});

  final String title;
  final String subtitle;
  final VoidCallback onPressed;

  @override
  Widget build(BuildContext context) {
    return SectionCard(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(title, style: Theme.of(context).textTheme.titleLarge),
          const SizedBox(height: 6),
          Text(subtitle),
          const SizedBox(height: 12),
          Align(
            alignment: Alignment.centerRight,
            child: FilledButton(onPressed: onPressed, child: const Text('세션 열기')),
          ),
        ],
      ),
    );
  }
}
