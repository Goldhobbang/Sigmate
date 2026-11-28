import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';
import 'package:sigmate/core/format.dart';
import 'package:sigmate/state/app_controller.dart';
import 'package:sigmate/ui/widgets.dart';

class HistoryScreen extends StatelessWidget {
  const HistoryScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final controller = context.watch<AppController>();
    return Scaffold(
      appBar: const SigmateAppBar(title: '기록'),
      body: MobileFrame(
        child: RefreshIndicator(
          onRefresh: controller.refreshSessions,
          child: ListView(
            physics: const AlwaysScrollableScrollPhysics(),
            padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
            children: [
              const NoticeBanner(message: '목록은 서버에 저장된 세션입니다. 자세 점수 열은 없습니다.'),
              const SizedBox(height: 12),
              if (controller.loadingSessions) const LinearProgressIndicator(),
              if (controller.sessionsError != null) Text(controller.sessionsError!),
              if (!controller.loadingSessions && controller.sessions.isEmpty && controller.sessionsError == null)
                const Padding(padding: EdgeInsets.only(top: 24), child: Text('저장된 세션이 없습니다.')),
              for (final session in controller.sessions)
                Padding(
                  padding: const EdgeInsets.only(bottom: 10),
                  child: SectionCard(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(exerciseLabel(session.exercise), style: Theme.of(context).textTheme.titleMedium),
                        const SizedBox(height: 4),
                        Text('${session.repetitionCount ?? '-'}회 · ${sourceLabel(session.repetitionCountSource)}'),
                        Text(formatLocal(session.startedAt), style: Theme.of(context).textTheme.bodySmall),
                        if (session.notes != null && session.notes!.isNotEmpty) Text(session.notes!),
                      ],
                    ),
                  ),
                ),
            ],
          ),
        ),
      ),
    );
  }
}
