import '../test/support/synthetic_deviation.dart';

import 'dart:convert';
import 'dart:io';

import 'package:sigmate/pose/deviation_model.dart';

void main() {
  final model = DeviationRuntime(
    jsonDecode(File('assets/deviation/normal-bundle.json').readAsStringSync()),
  );
  final cases = jsonDecode(
    File('test/fixtures/deviation-synthetic.json').readAsStringSync(),
  ) as List;
  for (final c in cases) {
    final p = syntheticDeviationPose(
      c['exercise'] as String,
      c['kind'] as String,
    );
    final actual = model.predict(p, c['exercise'], profile: c['profile']),
        expected = c['expected'] as Map;
    if (actual['available'] != expected['available']) {
      throw StateError('availability mismatch');
    }
    if (actual['available'] == true) {
      for (final key in ['deviation_score', 'dtw_distance']) {
        if (((actual[key] as num) - (expected[key] as num)).abs() > 1e-5) {
          throw StateError('$key mismatch: ${actual[key]} vs ${expected[key]}');
        }
      }
      final a = actual['joint_phase_feedback'] as List,
          b = expected['joint_phase_feedback'] as List;
      if (jsonEncode(
            a
                .map((e) => [e['joint'], e['phase'], e['direction'], e['cue']])
                .toList(),
          ) !=
          jsonEncode(
            b
                .map((e) => [e['joint'], e['phase'], e['direction'], e['cue']])
                .toList(),
          )) {
        throw StateError('feedback mismatch');
      }
    }
  }
  final elapsed = <double>[];
  for (int i = 0; i < 90; i++) {
    final c = cases[i % cases.length],
        p = syntheticDeviationPose(
          c['exercise'] as String,
          c['kind'] as String,
        ),
        watch = Stopwatch()..start();
    model.predict(p, c['exercise'], profile: c['profile']);
    watch.stop();
    if (i >= 15) elapsed.add(watch.elapsedMicroseconds / 1000);
  }
  elapsed.sort();
  final result = {
    'platform': 'RunPod x64 Dart VM; physical phone latency unmeasured',
    'parity_cases': cases.length,
    'mean_ms': elapsed.reduce((a, b) => a + b) / elapsed.length,
    'p95_ms': elapsed[(elapsed.length * .95).floor()],
  };
  File('../../docs/training/deviation-dart-latency.json')
      .writeAsStringSync('${jsonEncode(result)}\n');
  stdout.writeln(jsonEncode(result));
}
