import 'dart:math' as math;

import 'coach_engine.dart';

List<double> _vector(Object? value) =>
    (value as List).map((v) => (v as num?)?.toDouble() ?? double.nan).toList();
List<double> qualityPooled(List<List<double>> x) {
  final out = <double>[];
  for (int stat = 0; stat < 4; stat++) {
    for (int col = 0; col < 35; col++) {
      final values = x.map((r) => r[col]).where((v) => v.isFinite).toList();
      final mean = finiteMean(values);
      out.add(
        values.isEmpty
            ? double.nan
            : stat == 0
            ? mean
            : stat == 1
            ? math.sqrt(finiteMean(values.map((v) => (v - mean) * (v - mean))))
            : percentile(values, stat == 2 ? .1 : .9),
      );
    }
  }
  return out;
}

List<double> _standardize(List<double> x, Map<String, dynamic> model) {
  final mean = _vector(model['mean']), scale = _vector(model['scale']);
  return List.generate(
    x.length,
    (i) =>
        x[i].isFinite ? ((x[i] - mean[i]) / scale[i]).clamp(-15.0, 15.0) : 0.0,
  );
}

List<double> _softmax(List<double> scores) {
  final max = scores.reduce(math.max);
  final exp = scores.map((v) => math.exp(v - max)).toList();
  final total = exp.reduce((a, b) => a + b);
  return exp.map((v) => v / total).toList();
}

double _dot(List<double> a, List<double> b) {
  double sum = 0;
  for (int i = 0; i < a.length; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

List<List<double>> _conv(
  List<List<double>> x,
  Object? weights,
  Object? biases,
) {
  final w = weights as List, b = _vector(biases);
  final output = List.generate(x.length, (_) => List.filled(w.length, 0.0));
  for (int c = 0; c < w.length; c++) {
    final wc = w[c] as List;
    final typed = wc.map(_vector).toList();
    final kernel = (wc.first as List).length;
    for (int t = 0; t < x.length; t++) {
      double sum = b[c];
      for (int channel = 0; channel < wc.length; channel++) {
        final coeff = typed[channel];
        for (int k = 0; k < kernel; k++) {
          final time = t + k - kernel ~/ 2;
          if (time >= 0 && time < x.length) {
            sum += x[time][channel] * coeff[k];
          }
        }
      }
      output[t][c] = math.max(0.0, sum);
    }
  }
  return output;
}

class QualityRuntime {
  QualityRuntime(this.bundle) {
    if (bundle['schema_version'] != 1) {
      throw ArgumentError('Unsupported quality schema');
    }
  }
  final Map<String, dynamic> bundle;
  static const views = ['front', 'side', 'diagonal'];
  Map<String, dynamic> predict(List<List<PosePoint>> poses, String exercise) {
    if (poses.length < 8) {
      return {
        'available': false,
        'bad_probability': null,
        'good_probability': null,
        'label': 'unavailable',
        'view': 'unknown',
        'view_confidence': 0.0,
      };
    }
    final x = qualityResample(poses).map(alignmentFeatures).toList();
    final coverage =
        x.expand((r) => r).where((v) => v.isFinite).length / (48 * 35);
    if (coverage < .65) {
      return {
        'available': false,
        'bad_probability': null,
        'good_probability': null,
        'label': 'unavailable',
        'view': 'unknown',
        'view_confidence': 0.0,
      };
    }
    final model =
        (bundle['exercises'] as Map)[exercise] as Map<String, dynamic>;
    final view = model['view_model'] as Map<String, dynamic>;
    final pooled = qualityPooled(x);
    final z = _standardize(pooled, view),
        intercept = _vector(view['intercept']);
    final vweights = view['coef'] as List;
    final vp = _softmax(
      List.generate(3, (i) => _dot(_vector(vweights[i]), z) + intercept[i]),
    );
    int vi = 0;
    for (int i = 1; i < 3; i++) {
      if (vp[i] > vp[vi]) vi = i;
    }
    final quality = model['quality_model'] as Map<String, dynamic>;
    double bad;
    if (quality['kind'] == 'linear') {
      final values = [
        ...pooled,
        for (int i = 0; i < 3; i++) i == vi ? 1.0 : 0.0,
      ];
      final score =
          _dot(_vector(quality['coef']), _standardize(values, quality)) +
          (quality['intercept'] as num).toDouble();
      bad = 1 / (1 + math.exp(-score.clamp(-50.0, 50.0)));
    } else {
      final zx = x.map((r) => _standardize(r, quality)).toList();
      final h1 = _conv(zx, quality['conv1_weight'], quality['conv1_bias']);
      final h2 = _conv(h1, quality['conv2_weight'], quality['conv2_bias']);
      final avg = List.generate(
        h2.first.length,
        (j) => finiteMean(h2.map((r) => r[j])),
      );
      final inputs = [...avg, for (int i = 0; i < 3; i++) i == vi ? 1.0 : 0.0];
      final fc = quality['fc_weight'] as List,
          bias = _vector(quality['fc_bias']);
      bad = _softmax(
        List.generate(2, (i) => _dot(_vector(fc[i]), inputs) + bias[i]),
      )[1];
    }
    return {
      'available': true,
      'bad_probability': bad,
      'good_probability': 1 - bad,
      'label': bad >= .5 ? 'bad' : 'good',
      'warning': (bundle['warning_by_exercise'] as Map?)?[exercise],
      'view': views[vi],
      'view_confidence': vp[vi],
      'source': 'Mendeley v3 clip-label model; not joint-error ground truth',
    };
  }
}

List<List<PosePoint>> qualityResample(List<List<PosePoint>> poses) {
  final out = List.generate(
    48,
    (_) => List<PosePoint>.filled(17, const PosePoint.missing()),
  );
  final coordinates = List.generate(
    17,
    (_) => List.generate(2, (_) => List<double>.filled(48, double.nan)),
  );
  for (int j = 0; j < 17; j++) {
    for (int d = 0; d < 2; d++) {
      final good = <int>[];
      for (int t = 0; t < poses.length; t++) {
        final v = d == 0 ? poses[t][j].x : poses[t][j].y;
        if (v.isFinite) good.add(t);
      }
      if (good.length < 2) continue;
      for (int i = 0; i < 48; i++) {
        final t = i * (poses.length - 1) / 47;
        int right = 0;
        while (right < good.length && good[right] < t) {
          right++;
        }
        final r = good[math.min(right, good.length - 1)];
        final l = good[math.max(0, right - 1)];
        final a = d == 0 ? poses[l][j].x : poses[l][j].y;
        final b = d == 0 ? poses[r][j].x : poses[r][j].y;
        coordinates[j][d][i] = r == l
            ? a
            : a + (b - a) * ((t - l) / (r - l)).clamp(0.0, 1.0);
      }
    }
  }
  for (int i = 0; i < 48; i++) {
    for (int j = 0; j < 17; j++) {
      out[i][j] = PosePoint(coordinates[j][0][i], coordinates[j][1][i]);
    }
  }
  return out;
}
