import 'package:flutter/material.dart';
import 'package:sigmate/data/exercises.dart';
import 'package:sigmate/ui/exercise_preparation_screen.dart';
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
            const Text('운동을 고르고 촬영 준비를 확인하세요. 반복 횟수는 자동으로 세거나 직접 입력할 수 있습니다.'),
            const SizedBox(height: 16),
            for (final exercise in exerciseCatalog) ...[
              _ExerciseCard(
                exercise: exercise,
                onPressed: () => _open(context, exercise.id),
              ),
              const SizedBox(height: 12),
            ],
          ],
        ),
      ),
    );
  }

  void _open(BuildContext context, String exercise) {
    Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (_) => ExercisePreparationScreen(exercise: exercise),
      ),
    );
  }
}

class _ExerciseCard extends StatelessWidget {
  const _ExerciseCard({required this.exercise, required this.onPressed});

  final ExerciseDefinition exercise;
  final VoidCallback onPressed;

  @override
  Widget build(BuildContext context) {
    return SectionCard(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(exercise.name, style: Theme.of(context).textTheme.titleLarge),
          const SizedBox(height: 6),
          Text(exercise.description),
          const SizedBox(height: 12),
          Text('촬영 위치', style: Theme.of(context).textTheme.titleSmall),
          const SizedBox(height: 4),
          Text(exercise.cameraPlacement),
          const SizedBox(height: 12),
          Align(
            alignment: Alignment.centerRight,
            child: FilledButton(
              onPressed: onPressed,
              child: const Text('준비 안내 보기'),
            ),
          ),
        ],
      ),
    );
  }
}
