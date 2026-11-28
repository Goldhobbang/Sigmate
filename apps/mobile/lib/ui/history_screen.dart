import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:sigmate/core/format.dart';
import 'package:sigmate/state/app_controller.dart';
import 'package:sigmate/ui/history_detail_screen.dart';
import 'package:sigmate/ui/widgets.dart';

class HistoryScreen extends StatelessWidget {
  const HistoryScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final controller = context.watch<AppController>();
    return Scaffold(
      appBar: const SigmateAppBar(title: '기록'),
      body: MobileFrame(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
          children: [
            const Text('운동 기록은 이 기기에 저장됩니다. 반복 횟수는 직접 입력하거나 규칙 기반으로 자동 측정한 값입니다.'),
            const SizedBox(height: 12),
            if (controller.sessions.isEmpty)
              const SectionCard(child: Text('아직 저장된 운동 기록이 없습니다.')),
            for (final session in controller.sessions)
              Padding(
                padding: const EdgeInsets.only(bottom: 10),
                child: SectionCard(
                  child: ListTile(
                    contentPadding: EdgeInsets.zero,
                    title: Text(exerciseLabel(session.exercise)),
                    subtitle: Text(
                      '${formatLocal(session.startedAt)}\n'
                      '${formatDuration(Duration(seconds: session.durationSeconds))}'
                      '${session.repetitionCount == null ? '' : ' · ${session.repetitionCount}회 ${sourceLabel(session.repetitionCountSource)}'}',
                    ),
                    isThreeLine: true,
                    trailing: const Icon(Icons.chevron_right),
                    onTap: () => Navigator.of(context).push(
                      MaterialPageRoute<void>(
                        builder: (_) => HistoryDetailScreen(session: session),
                      ),
                    ),
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }
}
