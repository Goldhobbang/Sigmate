import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:sigmate/pose/coach_engine.dart';
import 'package:sigmate/pose/quality_model.dart';

void main() {
  test('learned Python and Dart probability/view parity on held-out clips', () {
    final runtime = QualityRuntime(
      jsonDecode(File('assets/quality/quality-bundle.json').readAsStringSync())
          as Map<String, dynamic>,
    );
    final cases = jsonDecode(
      File('test/fixtures/quality-parity.json').readAsStringSync(),
    ) as List;
    for (final c in cases) {
      final pose = (c['pose'] as List)
          .map(
            (frame) => (frame as List)
                .map(
                  (p) => PosePoint(
                    (p[0] as num?)?.toDouble() ?? double.nan,
                    (p[1] as num?)?.toDouble() ?? double.nan,
                  ),
                )
                .toList(),
          )
          .toList();
      final got = runtime.predict(pose, c['exercise'] as String),
          expected = c['expected'] as Map;
      expect(got['view'], expected['view']);
      expect(
        got['bad_probability'],
        closeTo((expected['bad_probability'] as num).toDouble(), 1e-5),
      );
      expect(
        got['view_confidence'],
        closeTo((expected['view_confidence'] as num).toDouble(), 1e-5),
      );
    }
  });
}
