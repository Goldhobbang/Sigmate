import 'support/synthetic_deviation.dart';

import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:sigmate/pose/coach_engine.dart';
import 'package:sigmate/pose/deviation_model.dart';

void main() {
  final runtime = DeviationRuntime(
    jsonDecode(File('assets/deviation/normal-bundle.json').readAsStringSync()),
  );
  test('missing body abstains without a false zero score', () {
    final out = runtime.predict(
      List.generate(48, (_) => List.filled(17, const PosePoint.missing())),
      'squat',
    );
    expect(out['available'], false);
    expect(out['deviation_score'], isNull);
  });
  test(
    'Python and Dart scores, alignment and directional phase feedback agree',
    () {
      final fixtures = jsonDecode(
        File('test/fixtures/deviation-synthetic.json').readAsStringSync(),
      ) as List;
      for (final c in fixtures) {
        final out = runtime.predict(
          syntheticDeviationPose(c['exercise'] as String, c['kind'] as String),
          c['exercise'],
          profile: c['profile'],
        );
        final expected = c['expected'] as Map;
        expect(
          out['deviation_score'],
          closeTo(expected['deviation_score'] as num, 1e-5),
        );
        expect(
          out['dtw_distance'],
          closeTo(expected['dtw_distance'] as num, 1e-5),
        );
        expect(out['view'], expected['view']);
        final a = out['joint_phase_feedback'] as List,
            b = expected['joint_phase_feedback'] as List;
        expect(
          a
              .map((e) => [e['joint'], e['phase'], e['direction'], e['cue']])
              .toList(),
          b
              .map((e) => [e['joint'], e['phase'], e['direction'], e['cue']])
              .toList(),
        );
        expect(out.containsKey('bad_probability'), false);
        expect(a.length, lessThanOrEqualTo(2));
      }
    },
  );
  test(
    'live coach preserves counts and exports deviation-only session fields',
    () {
      final fixtures = jsonDecode(
        File('test/fixtures/coach-parity.json').readAsStringSync(),
      ) as List;
      for (final c in fixtures) {
        final exercise = c['exercise'] as String;
        final ref = CoachReference(
          jsonDecode(File('assets/coach/$exercise.json').readAsStringSync()),
        );
        final a = PoseCoach(ref, counterMinRange: 12);
        final b = PoseCoach(
          ref,
          counterMinRange: 12,
          deviationAssessor: (p) => runtime.predict(p, exercise),
        );
        final one = decodeDeviationPose(c['one_cycle']);
        int frame = 0;
        for (int n = 0; n < (c['cycles'] as int); n++) {
          for (final p in one) {
            final ms = (frame++ * 1000 / 30).round();
            a.update(p, ms);
            b.update(p, ms);
          }
        }
        expect(b.counter.count, a.counter.count);
        for (final rep in b.repetitions) {
          expect(rep.containsKey('deviation_score'), true);
          expect(rep.containsKey('joint_phase_feedback'), true);
          expect(rep.containsKey('quality'), false);
          expect(rep.containsKey('bad_probability'), false);
        }
      }
    },
  );
}
