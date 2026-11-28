import 'package:flutter/material.dart';
import 'package:sigmate/core/format.dart';
import 'package:sigmate/data/models.dart';
import 'package:sigmate/ui/widgets.dart';

class HistoryDetailScreen extends StatelessWidget {
  const HistoryDetailScreen({super.key, required this.session});

  final ExerciseSession session;

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: const SigmateAppBar(title: '운동 기록'),
      body: MobileFrame(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
          children: [
            SectionCard(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    exerciseLabel(session.exercise),
                    style: Theme.of(context).textTheme.headlineSmall,
                  ),
                  const SizedBox(height: 16),
                  _DetailRow(
                    label: '날짜',
                    value: formatLocal(session.startedAt),
                  ),
                  _DetailRow(
                    label: '운동 시간',
                    value: formatDuration(
                      Duration(seconds: session.durationSeconds),
                    ),
                  ),
                  _DetailRow(
                    label: '반복 횟수',
                    value: session.repetitionCount == null
                        ? '입력하지 않음'
                        : '${session.repetitionCount}회 (${sourceLabel(session.repetitionCountSource)})',
                  ),
                  if (session.notes != null && session.notes!.isNotEmpty)
                    _DetailRow(label: '메모', value: session.notes!),
                ],
              ),
            ),
            const SizedBox(height: 12),
            const NoticeBanner(message: '자세 점수나 학습된 AI 분석 결과는 이 기록에 포함되지 않습니다.'),
          ],
        ),
      ),
    );
  }
}

class _DetailRow extends StatelessWidget {
  const _DetailRow({required this.label, required this.value});

  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 7),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          SizedBox(
            width: 92,
            child: Text(label, style: Theme.of(context).textTheme.bodySmall),
          ),
          Expanded(child: Text(value)),
        ],
      ),
    );
  }
}
