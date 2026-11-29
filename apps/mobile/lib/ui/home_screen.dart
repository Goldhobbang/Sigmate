import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';
import 'package:sigmate/core/format.dart';
import 'package:sigmate/state/app_controller.dart';
import 'package:sigmate/ui/session_screen.dart';
import 'package:sigmate/ui/widgets.dart';

class HomeScreen extends StatelessWidget {
  const HomeScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final controller = context.watch<AppController>();
    final latest = controller.sessions.isEmpty
        ? null
        : controller.sessions.first;
    return Scaffold(
      appBar: const SigmateAppBar(title: 'Sigmate'),
      body: MobileFrame(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
          children: [
            const NoticeBanner(
              message:
                  '카메라로 횟수와 자세를 기기에서 분석합니다. 회차가 끝나면 어긋남 점수와 관절·구간별 피드백을 확인하세요.',
            ),
            const SizedBox(height: 16),
            SectionCard(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text('서버', style: Theme.of(context).textTheme.titleMedium),
                  const SizedBox(height: 8),
                  Text(
                    controller.checkingApi
                        ? '연결을 확인하는 중입니다.'
                        : (controller.apiMessage ?? '아직 확인하지 않았습니다.'),
                  ),
                  const SizedBox(height: 8),
                  Text(
                    '인증: 구현되지 않음',
                    style: Theme.of(context).textTheme.bodySmall,
                  ),
                ],
              ),
            ),
            const SizedBox(height: 12),
            FilledButton(
              onPressed: () => _openSession(context, 'push_up'),
              child: const Text('푸시업 기록 시작'),
            ),
            const SizedBox(height: 8),
            OutlinedButton(
              onPressed: () => _openSession(context, 'squat'),
              child: const Text('스쿼트 기록 시작'),
            ),
            const SizedBox(height: 16),
            SectionCard(
              child: latest == null
                  ? const Text('저장된 운동 세션이 없습니다.')
                  : Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          '최근 세션',
                          style: Theme.of(context).textTheme.titleMedium,
                        ),
                        const SizedBox(height: 8),
                        Text(
                          '${exerciseLabel(latest.exercise)} · ${latest.repetitionCount ?? '-'}회 · ${sourceLabel(latest.repetitionCountSource)}',
                        ),
                        const SizedBox(height: 4),
                        Text(
                          formatLocal(latest.startedAt),
                          style: Theme.of(context).textTheme.bodySmall,
                        ),
                      ],
                    ),
            ),
          ],
        ),
      ),
    );
  }

  void _openSession(BuildContext context, String exercise) {
    Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (_) => SessionScreen(exercise: exercise),
      ),
    );
  }
}
