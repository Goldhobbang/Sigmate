import 'dart:io';
import 'dart:convert';

import 'package:sigmate/pose/coach_engine.dart';
import 'package:sigmate/pose/quality_model.dart';

void main() {
  final model = QualityRuntime(
    jsonDecode(File('assets/quality/quality-bundle.json').readAsStringSync()),
  );
  final raw = jsonDecode(
    File('test/fixtures/quality-parity.json').readAsStringSync(),
  ) as List;
  final cases = raw
      .map(
        (c) => {
          'exercise': c['exercise'],
          'expected': c['expected'],
          'pose': (c['pose'] as List)
              .map(
                (row) => (row as List)
                    .map(
                      (v) => PosePoint(
                        (v[0] as num?)?.toDouble() ?? double.nan,
                        (v[1] as num?)?.toDouble() ?? double.nan,
                      ),
                    )
                    .toList(),
              )
              .toList(),
        },
      )
      .toList();
  for (final c in cases) {
    final out = model.predict(
      c['pose'] as List<List<PosePoint>>,
      c['exercise'] as String,
    );
    final expected = c['expected'] as Map;
    if (out['view'] != expected['view'] ||
        ((out['bad_probability'] as num) - (expected['bad_probability'] as num))
                .abs() >
            1e-5) {
      throw StateError('Python/Dart classifier mismatch');
    }
  }
  for (int i = 0; i < 20; i++) {
    final c = cases[i % cases.length];
    model.predict(c['pose'] as List<List<PosePoint>>, c['exercise'] as String);
  }
  final elapsed = <double>[];
  for (int i = 0; i < 120; i++) {
    final c = cases[i % cases.length], watch = Stopwatch()..start();
    model.predict(c['pose'] as List<List<PosePoint>>, c['exercise'] as String);
    watch.stop();
    elapsed.add(watch.elapsedMicroseconds / 1000);
  }
  elapsed.sort();
  final report = {
    'platform': 'RunPod x64 Dart VM; NOT a physical phone measurement',
    'includes': 'resampling, features, automatic view, quality inference',
    'cases_with_python_parity': cases.length,
    'samples': elapsed.length,
    'mean_ms': elapsed.reduce((a, b) => a + b) / elapsed.length,
    'p95_ms': elapsed[(elapsed.length * .95).floor()],
  };
  File('../../docs/training/mendeley-dart-latency.json').writeAsStringSync(
    '${const JsonEncoder.withIndent('  ').convert(report)}\n',
  );
  stdout.writeln(jsonEncode(report));
}
