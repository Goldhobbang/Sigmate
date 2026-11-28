import 'package:flutter/material.dart';
import 'package:sigmate/data/exercises.dart';
import 'package:sigmate/ui/session_screen.dart';
import 'package:sigmate/ui/widgets.dart';

class ExercisePreparationScreen extends StatelessWidget {
  const ExercisePreparationScreen({super.key, required this.exercise});

  final String exercise;

  @override
  Widget build(BuildContext context) {
    final definition = exerciseDefinition(exercise);
    return Scaffold(
      appBar: SigmateAppBar(title: '${definition.name} 준비'),
      body: MobileFrame(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
          children: [
            Text(
              definition.description,
              style: Theme.of(context).textTheme.titleMedium,
            ),
            const SizedBox(height: 16),
            SectionCard(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text('촬영 위치', style: Theme.of(context).textTheme.titleMedium),
                  const SizedBox(height: 8),
                  Text(definition.cameraPlacement),
                ],
              ),
            ),
            const SizedBox(height: 12),
            SectionCard(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    '시작 전 확인',
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                  const SizedBox(height: 8),
                  Text(definition.safetyNote),
                  const SizedBox(height: 10),
                  const Text(
                    '관절 각도 규칙으로 횟수를 자동으로 세고, 직접 고칠 수 있습니다. 자세 점수는 제공하지 않습니다.',
                  ),
                ],
              ),
            ),
            const SizedBox(height: 20),
            FilledButton(
              onPressed: () => Navigator.of(context).push(
                MaterialPageRoute<void>(
                  builder: (_) => SessionScreen(exercise: exercise),
                ),
              ),
              child: const Text('카메라 준비하고 운동 시작'),
            ),
          ],
        ),
      ),
    );
  }
}
