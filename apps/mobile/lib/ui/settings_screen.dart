import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:sigmate/state/app_controller.dart';
import 'package:sigmate/ui/widgets.dart';

class SettingsScreen extends StatelessWidget {
  const SettingsScreen({super.key});

  Future<void> _clearWorkoutHistory(BuildContext context) async {
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('운동 기록을 삭제할까요?'),
        content: const Text('이 기기에 저장된 운동 세션과 메모를 모두 삭제합니다. 식단·회복 기록은 유지됩니다.'),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('취소'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('삭제'),
          ),
        ],
      ),
    );
    if (confirmed != true || !context.mounted) {
      return;
    }

    try {
      await context.read<AppController>().clearSessions();
      if (context.mounted) {
        ScaffoldMessenger.of(context)
            .showSnackBar(const SnackBar(content: Text('운동 기록을 삭제했습니다.')));
      }
    } catch (error) {
      if (context.mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('운동 기록을 삭제하지 못했습니다. 다시 시도해 주세요. ($error)')),
        );
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final controller = context.watch<AppController>();
    return Scaffold(
      appBar: AppBar(title: const Text('설정')),
      body: MobileFrame(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
          children: [
            SectionCard(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    '카메라 권한',
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                  const SizedBox(height: 8),
                  const Text(
                    '권한은 운동 화면에서 미리보기를 열 때 요청합니다. 현재 앱은 카메라 영상을 저장하거나 서버로 보내지 않습니다. '
                    '권한을 거부한 경우 Android 설정 > 앱 > Sigmate > 권한에서 변경할 수 있습니다.',
                  ),
                ],
              ),
            ),
            const SizedBox(height: 12),
            SectionCard(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    '데이터 관리',
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                  const SizedBox(height: 8),
                  Text('운동 기록 ${controller.sessions.length}개 · 이 기기에 저장'),
                  const SizedBox(height: 4),
                  const Text('식단과 회복 기록도 기기에 저장되며 운동 기록 삭제 대상에는 포함되지 않습니다.'),
                  const SizedBox(height: 12),
                  OutlinedButton.icon(
                    onPressed: controller.sessions.isEmpty
                        ? null
                        : () => _clearWorkoutHistory(context),
                    icon: const Icon(Icons.delete_outline),
                    label: const Text('운동 기록 삭제'),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 12),
            const SectionCard(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    '앱 정보',
                    style: TextStyle(fontSize: 18, fontWeight: FontWeight.w600),
                  ),
                  SizedBox(height: 8),
                  Text('Sigmate · 0.1.0'),
                  SizedBox(height: 4),
                  Text(
                    '계정과 서버 연결 없이 사용할 수 있습니다. 횟수는 관절 각도 규칙으로 자동 측정하며, 자세 점수와 추천 기능은 아직 없습니다.',
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}
