import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:sigmate/pose/coach_engine.dart';
import 'package:sigmate/ui/pose_assessment_card.dart';
import 'package:sigmate/data/models.dart';
import 'package:sigmate/ui/session_result_screen.dart';

void main() {
  qualityProbabilityUiTests();
  testWidgets('held tracking and Korean cues are readable on a narrow screen', (
    tester,
  ) async {
    await tester.pumpWidget(
      const MaterialApp(
        home: Scaffold(
          body: SizedBox(
            width: 240,
            child: PoseAssessmentCard(
              frame: CoachFrame(
                count: 3,
                phase: 'flexed',
                stable: false,
                tracking: 'held',
                cues: [],
                joints: {},
              ),
            ),
          ),
        ),
      ),
    );
    expect(find.textContaining('사이클을 유지'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });
  testWidgets('completed session exposes each rep error summary', (
    tester,
  ) async {
    final draft = SessionDraft(
      exercise: 'push_up',
      startedAt: DateTime.utc(2026),
      endedAt: DateTime.utc(2026, 1, 1, 0, 1),
      repetitionCount: 1,
      notes: '',
      repetitionCountSource: 'rule_based',
      summaryPath: '/app/session.json',
      repSummaries: [
        {
          'rep': 1,
          'dtw_distance': .25,
          'errors': [
            {'cue': '엉덩이를 더 올려요!'},
          ],
        },
      ],
    );
    await tester.pumpWidget(
      MaterialApp(home: SessionResultScreen(draft: draft)),
    );
    expect(find.textContaining('온디바이스 관절 분석'), findsOneWidget);
    expect(find.text('엉덩이를 더 올려요!'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });
}

void qualityProbabilityUiTests() {
  testWidgets('shows learned probability and abstains for unobservable reps', (
    tester,
  ) async {
    await tester.pumpWidget(
      const MaterialApp(
        home: Scaffold(
          body: PoseAssessmentCard(
            frame: CoachFrame(
              count: 1,
              phase: 'extended',
              stable: true,
              tracking: 'observed',
              cues: [],
              joints: {},
              quality: {
                'available': true,
                'good_probability': .3,
                'bad_probability': .7,
                'view': 'side',
              },
            ),
          ),
        ),
      ),
    );
    expect(find.textContaining('good 30%'), findsOneWidget);
    expect(find.textContaining('bad 70%'), findsOneWidget);
    expect(find.textContaining('촬영 각도'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });
}
