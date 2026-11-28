import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:sigmate/core/format.dart';
import 'package:sigmate/data/exercises.dart';
import 'package:sigmate/state/app_controller.dart';
import 'package:sigmate/ui/exercise_preparation_screen.dart';
import 'package:sigmate/ui/history_detail_screen.dart';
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
            Text(
              '오늘도 내 페이스로',
              style: Theme.of(context).textTheme.headlineSmall,
            ),
            const SizedBox(height: 6),
            Text('하고 싶은 운동을 골라 바로 시작해 보세요.'),
            const SizedBox(height: 20),
            Text('오늘의 운동', style: Theme.of(context).textTheme.titleLarge),
            const SizedBox(height: 10),
            for (final exercise in exerciseCatalog) ...[
              _ExerciseStartCard(
                exercise: exercise,
                onPressed: () => _openPreparation(context, exercise.id),
              ),
              const SizedBox(height: 10),
            ],
            const SizedBox(height: 12),
            SectionCard(
              child: latest == null
                  ? Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          '최근 운동',
                          style: Theme.of(context).textTheme.titleMedium,
                        ),
                        const SizedBox(height: 8),
                        const Text('아직 저장된 운동이 없습니다. 편한 날에 가볍게 시작해 보세요.'),
                      ],
                    )
                  : Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          '최근 운동',
                          style: Theme.of(context).textTheme.titleMedium,
                        ),
                        const SizedBox(height: 8),
                        Text(
                          '${exerciseLabel(latest.exercise)} · ${formatDuration(Duration(seconds: latest.durationSeconds))}'
                          '${latest.repetitionCount == null ? '' : ' · ${latest.repetitionCount}회'}',
                        ),
                        const SizedBox(height: 4),
                        Text(
                          formatLocal(latest.startedAt),
                          style: Theme.of(context).textTheme.bodySmall,
                        ),
                        const SizedBox(height: 8),
                        TextButton(
                          onPressed: () => Navigator.of(context).push(
                            MaterialPageRoute<void>(
                              builder: (_) =>
                                  HistoryDetailScreen(session: latest),
                            ),
                          ),
                          child: const Text('기록 자세히 보기'),
                        ),
                      ],
                    ),
            ),
            const SizedBox(height: 12),
            OutlinedButton.icon(
              onPressed: () => context.read<AppController>().setTab(2),
              icon: const Icon(Icons.history),
              label: const Text('운동 기록 전체 보기'),
            ),
          ],
        ),
      ),
    );
  }

  void _openPreparation(BuildContext context, String exercise) {
    Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (_) => ExercisePreparationScreen(exercise: exercise),
      ),
    );
  }
}

class _ExerciseStartCard extends StatelessWidget {
  const _ExerciseStartCard({required this.exercise, required this.onPressed});

  final ExerciseDefinition exercise;
  final VoidCallback onPressed;

  @override
  Widget build(BuildContext context) {
    return SectionCard(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Icon(
                exercise.id == 'push_up'
                    ? Icons.fitness_center
                    : Icons.directions_walk,
                size: 28,
                color: Theme.of(context).colorScheme.primary,
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Text(
                  exercise.name,
                  style: Theme.of(context).textTheme.titleMedium,
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Text(exercise.description),
          const SizedBox(height: 12),
          Align(
            alignment: Alignment.centerRight,
            child: FilledButton.tonal(
              onPressed: onPressed,
              child: const Text('운동 시작'),
            ),
          ),
        ],
      ),
    );
  }
}
