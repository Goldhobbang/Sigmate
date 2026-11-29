import 'dart:math' as math;

import 'coach_engine.dart';

const deviationPhases = ['descending', 'bottom', 'ascending', 'top'];
const _phaseKo = ['내려갈 때', '바닥 구간에서', '올라갈 때', '정점 구간에서'];
const _jointKo = [
  '왼쪽 어깨',
  '오른쪽 어깨',
  '왼쪽 팔꿈치',
  '오른쪽 팔꿈치',
  '왼쪽 손목',
  '오른쪽 손목',
  '왼쪽 엉덩이',
  '오른쪽 엉덩이',
  '왼쪽 무릎',
  '오른쪽 무릎',
  '왼쪽 발목',
  '오른쪽 발목',
];
const _angleJoints = [
  [13],
  [14],
  [7],
  [8],
  [11],
  [12],
  [5, 6],
  [11, 12],
  [13, 14],
  [7, 8],
  [11, 12],
];
double _num(Object? x) => (x as num?)?.toDouble() ?? double.nan;
List<List<double>> _matrix(Object? x) =>
    (x as List).map((r) => (r as List).map(_num).toList()).toList();
List<List<PosePoint>> decodeDeviationPose(Object? x) => (x as List)
    .map(
      (r) => (r as List).map((v) => PosePoint(_num(v[0]), _num(v[1]))).toList(),
    )
    .toList();
List<List<double>> _sample(List<List<double>> a) {
  return List.generate(
    48,
    (t) => List.generate(a.first.length, (k) {
      final valid = [
        for (int i = 0; i < a.length; i++)
          if (a[i][k].isFinite) i,
      ];
      if (valid.length < 2) return double.nan;
      final x = t * (a.length - 1) / 47;
      if (x <= valid.first) return a[valid.first][k];
      if (x >= valid.last) return a[valid.last][k];
      final r = valid.firstWhere((i) => i >= x),
          l = valid[valid.indexOf(r) - 1];
      return a[l][k] + (a[r][k] - a[l][k]) * (x - l) / (r - l);
    }),
  );
}

List<List<PosePoint>> _gaps(List<List<PosePoint>> a) {
  final p = a.map((r) => r.toList()).toList();
  for (int j = 0; j < 17; j++) {
    final good = [
      for (int t = 0; t < p.length; t++)
        if (p[t][j].valid) t,
    ];
    for (int k = 1; k < good.length; k++) {
      final l = good[k - 1], r = good[k];
      if (r - l > 1 && r - l <= 11) {
        for (int t = l + 1; t < r; t++) {
          p[t][j] =
              p[l][j] * ((r - t) / (r - l)) + p[r][j] * ((t - l) / (r - l));
        }
      }
    }
  }
  return p;
}

class DeviationRuntime {
  DeviationRuntime(this.bundle, {this.enableRangeOfMotion = false}) {
    if (bundle['method'] != 'good_only_dtw' || bundle['schema_version'] != 1) {
      throw ArgumentError('Unsupported deviation schema');
    }
  }
  final Map<String, dynamic> bundle;
  final bool enableRangeOfMotion;
  double? _rangeOfMotionScore(
    List<List<double>> features,
    String profile,
    String view,
  ) {
    final calibration = (bundle['range_of_motion'] as Map?)?[profile] as Map?;
    final reference = (calibration?[view] ?? calibration?['all']) as Map?;
    if (reference == null) return null;
    final first = profile == 'squat' ? 0 : 2;
    final trace = features
        .map((r) => finiteMean([r[first], r[first + 1]]))
        .toList();
    final bottom = trace.sublist(6, 42).where((v) => v.isFinite).toList()
      ..sort();
    final top = [...trace.take(6), ...trace.skip(42)].where((v) => v.isFinite);
    if (bottom.length < 12 || top.length < 6) return null;
    final deficit = finiteMean(bottom.take(5)) - finiteMean(top);
    final q95 = _num(reference['q95']);
    final center = _num(reference['center']);
    return math.max(
      0.0,
      100 + 100 * (deficit - q95) / math.max(1.0, q95 - center),
    );
  }

  Map<String, dynamic> predict(
    List<List<PosePoint>> raw,
    String exercise, {
    String? profile,
  }) {
    Map<String, dynamic> unavailable(String reason) => {
      'available': false,
      'reason': reason,
      'deviation_score': null,
      'joint_phase_feedback': <Map<String, dynamic>>[],
      'errors': <Map<String, dynamic>>[],
    };
    if (raw.length < 6) return unavailable('too_short');
    final filled = _gaps(raw);
    final coverage =
        filled.expand((r) => r.skip(5)).where((p) => p.valid).length /
        (filled.length * 12);
    if (coverage < .65) return unavailable('low_joint_coverage');
    final norm = filled.map(normalizePose).toList();
    final pv = _sample(
      norm.map((r) => r.expand((p) => [p.x, p.y]).toList()).toList(),
    );
    final p = [
      for (final r in pv)
        [for (int j = 0; j < 17; j++) PosePoint(r[j * 2], r[j * 2 + 1])],
    ];
    final f = _sample(filled.map(poseFeatures).toList());
    final width = finiteMean(p.map((r) => (r[5] - r[6]).length));
    final view = width >= .65
        ? 'front'
        : width < .30
        ? 'side'
        : 'diagonal';
    final name = profile ?? exercise,
        group = (bundle['profiles'] as Map)[profile ?? exercise] as Map?;
    if (group == null) return unavailable('unsupported_profile');
    final key = group.containsKey(view) ? view : 'all',
        m = group[group.containsKey(view) ? view : 'all'] as Map;
    final target = decodeDeviationPose(m['pose_mean']),
        fm = _matrix(m['feature_mean']),
        fs = _matrix(m['feature_std']),
        std = decodeDeviationPose(m['pose_std']);
    final alignment = alignDtw(p, target);
    final dp = List.generate(
      48,
      (_) => List.generate(17, (_) => const PosePoint.missing()),
    );
    final df = List.generate(48, (_) => List.filled(11, double.nan));
    final scores = List.generate(48, (_) => List.filled(12, double.nan));
    for (int t = 0; t < 48; t++) {
      final ix = alignment.$2
          .where((ij) => ij.$2 == t)
          .map((ij) => ij.$1)
          .toList();
      for (int j = 5; j < 17; j++) {
        dp[t][j] = PosePoint(
          finiteMean(ix.map((i) => p[i][j].x)) - target[t][j].x,
          finiteMean(ix.map((i) => p[i][j].y)) - target[t][j].y,
        );
      }
      for (int k = 0; k < 11; k++) {
        df[t][k] = finiteMean(ix.map((i) => f[i][k])) - fm[t][k];
      }
      for (int j = 5; j < 17; j++) {
        final d = dp[t][j], s = std[t][j];
        final pos = finiteMean([
          math.pow(d.x / s.x, 2).toDouble(),
          math.pow(d.y / s.y, 2).toDouble(),
        ]);
        final angles = [
          for (int k = 0; k < 11; k++)
            if (_angleJoints[k].contains(j))
              math.pow(df[t][k] / fs[t][k], 2).toDouble(),
        ];
        scores[t][j - 5] = math.sqrt((pos + finiteMean(angles)) / 2);
        if (angles.isEmpty) scores[t][j - 5] = math.sqrt(pos);
      }
    }
    final phases = (m['phases'] as List).cast<int>(), q95 = _matrix(m['q95']);
    final s = List.generate(4, (_) => List.filled(12, double.nan)),
        xy = List.generate(
          4,
          (_) => List.generate(12, (_) => const PosePoint.missing()),
        ),
        da = List.generate(4, (_) => List.filled(12, double.nan));
    final candidates = <(double, int, int)>[];
    for (int ph = 0; ph < 4; ph++) {
      final times = [
        for (int t = 0; t < 48; t++)
          if (phases[t] == ph) t,
      ];
      for (int k = 0; k < 12; k++) {
        final j = k + 5;
        s[ph][k] = math.sqrt(
          finiteMean(times.map((t) => scores[t][k] * scores[t][k])),
        );
        xy[ph][k] = PosePoint(
          finiteMean(times.map((t) => dp[t][j].x)),
          finiteMean(times.map((t) => dp[t][j].y)),
        );
        final attached = [
          for (int a = 0; a < 6; a++)
            if (_angleJoints[a].contains(j)) a,
        ];
        da[ph][k] = finiteMean(
          times.expand((t) => attached.map((a) => df[t][a])),
        );
        if (view == 'side' &&
            [13, 14].contains(j) &&
            xy[ph][k].x.abs() > xy[ph][k].y.abs()) {
          continue;
        }
        if (s[ph][k].isFinite && s[ph][k] > q95[ph][k]) {
          candidates.add((s[ph][k] / q95[ph][k], ph, k));
        }
      }
    }
    final flat = s.expand((r) => r).where((v) => v.isFinite).toList()..sort();
    final rawScore = finiteMean(flat.skip(math.max(0, flat.length - 2)));
    candidates.sort((a, b) => b.$1.compareTo(a.$1));
    final selected = <Map<String, dynamic>>[], used = <int>{};
    for (final item in candidates) {
      final ph = item.$2,
          k = item.$3,
          j = k + 5,
          d = xy[ph][k],
          angle = da[ph][k];
      if (used.contains(k)) continue;
      String direction = d.y >= 0 ? 'down' : 'up', word = d.y >= 0 ? '아래' : '위';
      if (d.x.abs() > d.y.abs()) {
        final inward = j.isOdd ? d.x < 0 : d.x > 0;
        direction = inward ? 'inward' : 'outward';
        word = inward ? '안쪽' : '바깥쪽';
      }
      final subject =
          '${_jointKo[k]}${[5, 6, 7, 8, 11, 12].contains(j) ? '가' : '이'}';
      String cue = '${_phaseKo[ph]} $subject 기준보다 $word 방향으로 어긋남';
      if ([7, 8, 13, 14].contains(j) && angle.isFinite && angle.abs() > 8) {
        direction = angle > 0 ? 'less_flexion' : 'more_flexion';
        cue = '${_phaseKo[ph]} $subject 기준보다 ${angle > 0 ? '덜 굽혀짐' : '더 굽혀짐'}';
      }
      selected.add({
        'joint': coachJointNames[j],
        'phase': deviationPhases[ph],
        'direction': direction,
        'cue': cue,
        'joint_indices': [j],
        'joints': [coachJointNames[j]],
        'type': 'deviation',
        'signed_xy': [d.x.isFinite ? d.x : null, d.y.isFinite ? d.y : null],
        'signed_angle': angle.isFinite ? angle : null,
        'score': s[ph][k],
        'threshold_q95': q95[ph][k],
      });
      used.add(k);
      if (selected.length == 2) break;
    }
    final rangeScore = enableRangeOfMotion
        ? _rangeOfMotionScore(f, name, view)
        : null;
    if (rangeScore != null && rangeScore > 100) {
      final squat = name == 'squat';
      final joints = squat ? [13, 14] : [7, 8];
      selected.insert(0, {
        'joint': coachJointNames[joints.first],
        'phase': 'bottom',
        'direction': 'less_flexion',
        'cue': squat ? '바닥 구간에서 더 깊이 앉아요' : '바닥 구간에서 가슴을 더 내려요',
        'joint_indices': joints,
        'joints': joints.map((j) => coachJointNames[j]).toList(),
        'type': 'deviation',
        'signed_xy': [null, null],
        'signed_angle': null,
        'score': rangeScore,
        'threshold_q95': 100.0,
      });
      if (selected.length > 2) selected.removeLast();
    }
    final ranking = [for (int k = 0; k < 12; k++) k]
      ..sort(
        (a, b) => s
            .map((r) => r[b])
            .where((v) => v.isFinite)
            .fold(double.negativeInfinity, math.max)
            .compareTo(
              s
                  .map((r) => r[a])
                  .where((v) => v.isFinite)
                  .fold(double.negativeInfinity, math.max),
            ),
      );
    return {
      'available': true,
      'profile': name,
      'view': view,
      'template_view': key,
      'deviation_score': math.max(
        100 * rawScore / _num(m['overall_q95']),
        rangeScore ?? 0.0,
      ),
      if (rangeScore != null) 'range_of_motion_score': rangeScore,
      if (rangeScore == null)
        'score_q99': 100 * _num(m['overall_q99']) / _num(m['overall_q95']),
      'dtw_distance': alignment.$1,
      'joint_phase_scores': s
          .map((r) => r.map((x) => x.isFinite ? x : null).toList())
          .toList(),
      'joint_phase_feedback': selected,
      'errors': selected,
      'joint_ranking': ranking.map((k) => k + 5).toList(),
      'score_meaning': rangeScore == null
          ? '100 = good calibration q95; not a probability'
          : '100 = per-signal normal q95 (DTW or range of motion)',
    };
  }
}
