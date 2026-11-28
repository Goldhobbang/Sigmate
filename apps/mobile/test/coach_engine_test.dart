import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:sigmate/pose/coach_engine.dart';

void main() {
  test('joint angle and anatomical normalization', () {
    expect(
      jointAngle(
        const PosePoint(1, 0),
        const PosePoint(0, 0),
        const PosePoint(0, 1),
      ),
      closeTo(90, 1e-8),
    );
    expect(
      jointAngle(
        const PosePoint.missing(),
        const PosePoint(0, 0),
        const PosePoint(0, 1),
      ).isNaN,
      isTrue,
    );
  });
  test('three cycles with 165 missing frames, no gap-generated rep', () {
    final counter = AdaptivePoseCounter();
    final missing = List.generate(
      430,
      (i) => i,
    ).where((i) => i % 13 < 5).take(165).toSet();
    expect(missing.length, 165);
    for (int i = 0; i < 430; i++) {
      counter.update(
        missing.contains(i)
            ? double.nan
            : 145 + 22 * math.cos(i / 429 * 6 * math.pi),
        (i * 1000 / 30).round(),
      );
    }
    expect(counter.count, 3);
    for (int i = 430; i < 500; i++) {
      counter.update(double.nan, (i * 1000 / 30).round());
    }
    for (int i = 500; i < 540; i++) {
      counter.update(167, (i * 1000 / 30).round());
    }
    expect(counter.count, 3);
  });
  test('reference artifacts and Python/Dart count, cue and DTW parity', () {
    final cases = jsonDecode(
      File('test/fixtures/coach-parity.json').readAsStringSync(),
    ) as List;
    for (final data in cases) {
      final ref = CoachReference(
        jsonDecode(
          File('assets/coach/${data["exercise"]}.json').readAsStringSync(),
        ) as Map<String, dynamic>,
      );
      final coach = PoseCoach(ref), cues = <String>{};
      final one = (data['one_cycle'] as List)
          .map(
            (row) => (row as List)
                .map(
                  (p) => PosePoint(
                    (p[0] as num).toDouble(),
                    (p[1] as num).toDouble(),
                  ),
                )
                .toList(),
          )
          .toList();
      int i = 0;
      for (int cycle = 0; cycle < (data['cycles'] as int); cycle++) {
        for (final pose in one) {
          cues.addAll(coach.update(pose, (i++ * 1000 / 30).round()).cues);
        }
      }
      expect(
        coach.counter.count,
        data['count'],
        reason: '${data["exercise"]} ${data["kind"]}',
      );
      expect(cues, unorderedEquals((data['cues'] as List).cast<String>()));
      final distances = (data['dtw'] as List).cast<num>();
      for (int i = 0; i < distances.length; i++) {
        expect(
          coach.repetitions[i]['dtw_distance'],
          closeTo(distances[i], .015),
        );
      }
    }
  });
  test('profile projection suppresses knee-in feedback', () {
    final ref = CoachReference(
      jsonDecode(File('assets/coach/squat.json').readAsStringSync())
          as Map<String, dynamic>,
    );
    final coach = PoseCoach(ref);
    for (final frame in List.generate(180, (i) => ref.poses[i % 48])) {
      final pose = List<PosePoint>.from(frame);
      for (final pair in [(5, 6), (11, 12)]) {
        final mid = (pose[pair.$1] + pose[pair.$2]) * .5;
        pose[pair.$1] = mid + const PosePoint(.01, 0);
        pose[pair.$2] = mid - const PosePoint(.01, 0);
      }
      expect(frontalView(pose), isFalse);
      final state = coach.update(pose, coach.counter.history.length * 33);
      expect(state.cues, isNot(contains('무릎을 더 바깥으로!')));
    }
  });
}
