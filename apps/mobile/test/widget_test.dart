import 'package:flutter_test/flutter_test.dart';
import 'package:sigmate/features/workout_session/exercise_analyzer.dart';

PoseSnapshot _pushUpPose({required double elbowAngleDegrees}) {
  final points = List<PosePoint>.generate(
    33,
    (_) => const PosePoint(x: 0.5, y: 0.5, visibility: 1.0),
  );
  // Shoulder at (0.5, 0.2), elbow at (0.5, 0.5), wrist positioned by angle.
  const shoulder = PosePoint(x: 0.5, y: 0.2, visibility: 1.0);
  const elbow = PosePoint(x: 0.5, y: 0.5, visibility: 1.0);
  final wrist = elbowAngleDegrees <= 95
      ? const PosePoint(x: 0.8, y: 0.5, visibility: 1.0) // 90 deg
      : const PosePoint(x: 0.5, y: 0.8, visibility: 1.0); // 180 deg

  points[11] = shoulder;
  points[13] = elbow;
  points[15] = wrist;
  points[12] = shoulder;
  points[14] = elbow;
  points[16] = wrist;
  return PoseSnapshot(points: points);
}

void main() {
  test('RuleRepCounter counts one push-up cycle after confirmFrames', () {
    final counter = RuleRepCounter();
    final extended = _pushUpPose(elbowAngleDegrees: 180);
    final flexed = _pushUpPose(elbowAngleDegrees: 90);

    for (var i = 0; i < RuleRepCounter.confirmFrames; i++) {
      decideRulePose(exercise: 'push_up', pose: extended, counter: counter);
    }
    expect(counter.phase, ExercisePhase.extended);
    expect(counter.repetitions, 0);

    for (var i = 0; i < RuleRepCounter.confirmFrames; i++) {
      decideRulePose(exercise: 'push_up', pose: flexed, counter: counter);
    }
    expect(counter.phase, ExercisePhase.flexed);
    expect(counter.repetitions, 0);

    for (var i = 0; i < RuleRepCounter.confirmFrames; i++) {
      decideRulePose(exercise: 'push_up', pose: extended, counter: counter);
    }
    expect(counter.phase, ExercisePhase.extended);
    expect(counter.repetitions, 1);
  });

  test('decideRulePose withholds count when pose is null', () {
    final counter = RuleRepCounter();
    final decision = decideRulePose(
      exercise: 'push_up',
      pose: null,
      counter: counter,
    );
    expect(decision.stable, isFalse);
    expect(decision.counterState, 'withheld');
    expect(decision.repetitions, 0);
  });
}
