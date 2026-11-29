import 'dart:math' as math;

const coachJointNames = [
  'nose',
  'left_eye',
  'right_eye',
  'left_ear',
  'right_ear',
  'left_shoulder',
  'right_shoulder',
  'left_elbow',
  'right_elbow',
  'left_wrist',
  'right_wrist',
  'left_hip',
  'right_hip',
  'left_knee',
  'right_knee',
  'left_ankle',
  'right_ankle',
];
const coachMpIndices = [
  0,
  2,
  5,
  7,
  8,
  11,
  12,
  13,
  14,
  15,
  16,
  23,
  24,
  25,
  26,
  27,
  28,
];
const coachEdges = [
  (5, 6),
  (5, 7),
  (7, 9),
  (6, 8),
  (8, 10),
  (5, 11),
  (6, 12),
  (11, 12),
  (11, 13),
  (13, 15),
  (12, 14),
  (14, 16),
];

class PosePoint {
  const PosePoint(this.x, this.y);
  const PosePoint.missing() : x = double.nan, y = double.nan;
  final double x, y;
  bool get valid => x.isFinite && y.isFinite;
  PosePoint operator +(PosePoint p) => PosePoint(x + p.x, y + p.y);
  PosePoint operator -(PosePoint p) => PosePoint(x - p.x, y - p.y);
  PosePoint operator *(double n) => PosePoint(x * n, y * n);
  double get length => math.sqrt(x * x + y * y);
  double dot(PosePoint p) => x * p.x + y * p.y;
}

double finiteMean(Iterable<double> values) {
  final good = values.where((v) => v.isFinite).toList();
  return good.isEmpty ? double.nan : good.reduce((a, b) => a + b) / good.length;
}

double percentile(List<double> values, double q) {
  final a = values.where((v) => v.isFinite).toList()..sort();
  if (a.isEmpty) return double.nan;
  final pos = (a.length - 1) * q, lo = pos.floor(), hi = pos.ceil();
  return a[lo] + (a[hi] - a[lo]) * (pos - lo);
}

double jointAngle(PosePoint a, PosePoint b, PosePoint c) {
  final u = a - b, v = c - b, d = u.length * v.length;
  if (!d.isFinite || d < 1e-8) return double.nan;
  return math.acos((u.dot(v) / d).clamp(-1.0, 1.0)) * 180 / math.pi;
}

List<double> poseFeatures(List<PosePoint> p) {
  final values = <double>[];
  for (final t in [
    (11, 13, 15),
    (12, 14, 16),
    (5, 7, 9),
    (6, 8, 10),
    (5, 11, 13),
    (6, 12, 14),
  ]) {
    values.add(jointAngle(p[t.$1], p[t.$2], p[t.$3]));
  }
  final h = (p[11] + p[12]) * .5,
      s = (p[5] + p[6]) * .5,
      a = (p[15] + p[16]) * .5,
      t = s - h,
      line = a - s;
  final tilt = !t.valid
      ? double.nan
      : math.acos((t.y.abs() / math.max(t.length, 1e-6)).clamp(0.0, 1.0)) *
            180 /
            math.pi;
  final projection = (h - s).dot(line) / math.max(line.dot(line), 1e-6);
  values.addAll([
    tilt,
    jointAngle(s, h, a),
    (p[13] - p[14]).length / math.max((p[15] - p[16]).length, 1e-6),
    (p[7] - p[8]).length / math.max((p[5] - p[6]).length, 1e-6),
    (h - (s + line * projection)).y / math.max(t.length, 1e-6),
  ]);
  return values;
}

bool frontalView(List<PosePoint> p) {
  final torso = ((p[5] + p[6]) * .5 - (p[11] + p[12]) * .5).length;
  final ratio =
      ((p[5] - p[6]).length + (p[11] - p[12]).length) /
      math.max(2 * torso, 1e-6);
  return ratio.isFinite && ratio >= .4;
}

List<PosePoint> normalizePose(List<PosePoint> p) {
  final h = (p[11] + p[12]) * .5, s = (p[5] + p[6]) * .5;
  final scale = math.max((s - h).length, 1e-6),
      sign = p[5].x - p[6].x < 0 ? -1.0 : 1.0;
  return p
      .map((v) => PosePoint((v.x - h.x) / scale * sign, (v.y - h.y) / scale))
      .toList();
}

class CueRule {
  const CueRule(this.type, this.indices, this.sign, this.joints, this.cue);
  final String type, cue;
  final List<int> indices, joints;
  final int sign;
}

List<CueRule> rulesFor(String exercise) => exercise == 'squat'
    ? const [
        CueRule('shallow', [0, 1], 1, [13, 14], '더 깊이 앉아요!'),
        CueRule('knees_in', [8], -1, [13, 14], '무릎을 더 바깥으로!'),
        CueRule('torso_lean', [6], 1, [5, 6, 11, 12], '상체를 조금 더 세워요!'),
      ]
    : const [
        CueRule('short_rom', [2, 3], 1, [7, 8], '가슴을 더 내려요!'),
        CueRule('hips_sag', [10], 1, [11, 12], '엉덩이를 더 올려요!'),
        CueRule('hips_high', [10], -1, [11, 12], '엉덩이를 조금 내려요!'),
        CueRule('elbows_out', [9], 1, [7, 8], '팔꿈치를 몸쪽으로!'),
      ];

class CoachReference {
  CoachReference(Map<String, dynamic> json)
    : exercise = json['exercise'] as String,
      mean = (json['feature_mean'] as List)
          .map(
            (r) => (r as List)
                .map((v) => (v as num?)?.toDouble() ?? double.nan)
                .toList(),
          )
          .toList(),
      std = (json['feature_std'] as List)
          .map(
            (r) => (r as List)
                .map((v) => (v as num?)?.toDouble() ?? double.nan)
                .toList(),
          )
          .toList(),
      poses = (json['pose_mean'] as List)
          .map(
            (r) => (r as List)
                .map(
                  (v) => PosePoint(
                    (v[0] as num?)?.toDouble() ?? double.nan,
                    (v[1] as num?)?.toDouble() ?? double.nan,
                  ),
                )
                .toList(),
          )
          .toList(),
      calibration = json['depth_calibration'] as Map<String, dynamic>?,
      view = json['view'] as String?,
      cuePriority = Map<String, dynamic>.from(
        (json['cue_priority'] as Map?) ?? {},
      ),
      k = (json['k'] as num).toDouble();
  final String exercise;
  final String? view;
  final Map<String, dynamic> cuePriority;
  final List<List<double>> mean, std;
  final List<List<PosePoint>> poses;
  final double k;
  final Map<String, dynamic>? calibration;
  double primary(List<double> f) =>
      finiteMean(exercise == 'squat' ? [f[0], f[1]] : [f[2], f[3]]);
  double get depthLimit {
    if (calibration != null) {
      return (calibration!['bottom_limit'] as num).toDouble();
    }
    final a = mean.map(primary).toList();
    return percentile(a, 0) +
        math.max(10.0, .2 * (percentile(a, 1) - percentile(a, 0)));
  }
}

class AdaptivePoseCounter {
  AdaptivePoseCounter({this.minRange = 18});
  final double minRange;
  final List<(int, double)> history = [];
  final List<double> smooth = [];
  int count = 0, gapMs = 0;
  int? lastValidMs, lastRepMs;
  String phase = 'unknown', pending = '';
  int pendingFrames = 0;
  bool armed = false;
  bool update(double value, int ms) {
    if (!value.isFinite) {
      gapMs = lastValidMs == null ? 1001 : ms - lastValidMs!;
      pending = '';
      pendingFrames = 0;
      if (gapMs > 1000) {
        phase = 'unknown';
        armed = false;
        history.clear();
        smooth.clear();
      }
      return false;
    }
    if (lastValidMs != null && ms - lastValidMs! > 1000) {
      phase = 'unknown';
      armed = false;
      history.clear();
      smooth.clear();
    }
    lastValidMs = ms;
    gapMs = 0;
    smooth.add(value);
    if (smooth.length > 5) smooth.removeAt(0);
    final v = percentile(smooth, .5);
    history.add((ms, v));
    history.removeWhere((r) => ms - r.$1 > 12000);
    if (history.length < 8) return false;
    final a = history.map((r) => r.$2).toList(),
        low = percentile(a, .1),
        high = percentile(a, .9);
    if (high - low < minRange) return false;
    final target = v <= low + (high - low) * .35
        ? 'flexed'
        : v >= high - (high - low) * .35
        ? 'extended'
        : '';
    if (target.isEmpty) {
      pending = '';
      pendingFrames = 0;
      return false;
    }
    if (target == pending) {
      pendingFrames++;
    } else {
      pending = target;
      pendingFrames = 1;
    }
    if (pendingFrames < 2 || target == phase) return false;
    final old = phase;
    phase = target;
    if (target == 'flexed') {
      armed = true;
      return false;
    }
    if (old == 'flexed' &&
        armed &&
        (lastRepMs == null || ms - lastRepMs! >= 650)) {
      count++;
      lastRepMs = ms;
      armed = false;
      return true;
    }
    return false;
  }
}

class CoachFrame {
  const CoachFrame({
    required this.count,
    required this.phase,
    required this.stable,
    required this.tracking,
    required this.cues,
    required this.joints,
    this.summary,
    this.quality,
  });
  final int count;
  final String phase, tracking;
  final bool stable;
  final List<String> cues;
  final Set<int> joints;
  final Map<String, dynamic>? summary;
  final Map<String, dynamic>? quality;
}

List<List<PosePoint>> resamplePose(List<List<PosePoint>> poses, int n) {
  return List.generate(n, (i) {
    final x = i * (poses.length - 1) / (n - 1),
        l = x.floor(),
        r = x.ceil(),
        t = x - l;
    return List.generate(17, (j) {
      final a = poses[l][j], b = poses[r][j];
      return a.valid && b.valid
          ? a * (1 - t) + b * t
          : a.valid
          ? a
          : b;
    });
  });
}

List<double> alignmentFeatures(List<PosePoint> pose) {
  final norm = normalizePose(pose), f = poseFeatures(pose);
  return [
    for (final p in norm.skip(5)) ...[p.x * .15, p.y * .15],
    for (int i = 0; i < 11; i++)
      i < 8
          ? f[i] / 180
          : i < 10
          ? (f[i].isFinite ? f[i].clamp(0.0, 4.0) / 4 : double.nan)
          : f[i],
  ];
}

(double, List<(int, int)>) alignDtw(
  List<List<PosePoint>> a,
  List<List<PosePoint>> b,
) {
  final x = a.map(alignmentFeatures).toList(),
      y = b.map(alignmentFeatures).toList();
  final n = x.length, m = y.length;
  final d = List.generate(n + 1, (_) => List.filled(m + 1, double.infinity));
  final prev = List.generate(n, (_) => List.filled(m, 0));
  d[0][0] = 0;
  for (int i = 1; i <= n; i++) {
    for (
      int j = math.max(1, (i * m / n).floor() - 12);
      j <= math.min(m, (i * m / n).floor() + 12);
      j++
    ) {
      double total = 0;
      int valid = 0;
      for (int k = 0; k < x[i - 1].length; k++) {
        if (x[i - 1][k].isFinite && y[j - 1][k].isFinite) {
          final delta = x[i - 1][k] - y[j - 1][k];
          total += delta * delta;
          valid++;
        }
      }
      final candidates = [d[i - 1][j - 1], d[i - 1][j], d[i][j - 1]];
      int best = 0;
      for (int k = 1; k < 3; k++) {
        if (candidates[k] < candidates[best]) best = k;
      }
      prev[i - 1][j - 1] = best;
      d[i][j] = (valid == 0 ? 1e6 : total / valid) + candidates[best];
    }
  }
  int i = n, j = m;
  final path = <(int, int)>[];
  while (i > 0 && j > 0) {
    path.add((i - 1, j - 1));
    final k = prev[i - 1][j - 1];
    if (k == 0) {
      i--;
      j--;
    } else if (k == 1) {
      i--;
    } else {
      j--;
    }
  }
  return (
    math.sqrt(d[n][m] / math.max(path.length, 1)),
    path.reversed.toList(),
  );
}

class PoseCoach {
  PoseCoach(
    this.reference, {
    this.qualityAssessor,
    this.referenceSelector,
    double counterMinRange = 18,
  }) : counter = AdaptivePoseCounter(minRange: counterMinRange);
  final Map<String, dynamic> Function(List<List<PosePoint>>)? qualityAssessor;
  final CoachReference? Function(List<List<PosePoint>>)? referenceSelector;
  Map<String, dynamic>? lastQuality;
  CoachReference reference;
  final AdaptivePoseCounter counter;
  final List<Map<String, dynamic>> repetitions = [];
  final List<List<PosePoint>> _buffer = [];
  final Map<String, int> _pending = {};
  final List<double> _recent = [];
  List<CueRule> _heldCues = [];
  int _cueUntil = 0, _startMs = 0;
  List<CueRule> _flags(List<double> f, int phase, bool front) {
    front = front && reference.view != "side";
    final out = <CueRule>[];
    for (final r in rulesFor(reference.exercise)) {
      if (['shallow', 'short_rom'].contains(r.type)) continue;
      if (['knees_in', 'elbows_out'].contains(r.type) && !front) continue;
      if (r.type == 'elbows_out') {
        if (f[9].isFinite && f[9] > 1.65) out.add(r);
        continue;
      }
      final ratios = r.indices
          .map(
            (i) =>
                r.sign *
                (f[i] - reference.mean[phase][i]) /
                reference.std[phase][i],
          )
          .toList();
      if (ratios.every((v) => v.isFinite) && finiteMean(ratios) > reference.k) {
        out.add(r);
      }
    }
    return out;
  }

  Map<String, dynamic> _summarize(int ms) {
    final selected = referenceSelector?.call(_buffer);
    if (selected != null) reference = selected;
    lastQuality = qualityAssessor?.call(_buffer);
    final sampled = resamplePose(_buffer, 48),
        alignment = alignDtw(sampled, reference.poses);
    final fs = sampled.map(poseFeatures).toList();
    final signed = List.generate(
      11,
      (k) => finiteMean(
        alignment.$2.map((ij) => fs[ij.$1][k] - reference.mean[ij.$2][k]),
      ),
    );
    final hits = <String, int>{}, maxRun = <String, int>{};
    final front = _buffer.where(frontalView).length > _buffer.length / 2;
    final primary = _buffer
        .map((p) => reference.primary(poseFeatures(p)))
        .where((v) => v.isFinite)
        .toList();
    final bottomAngle = percentile(primary, .1),
        rom = percentile(primary, .9) - bottomAngle;
    final calibration = reference.calibration;
    final depthBad =
        primary.length >= 4 &&
        (bottomAngle > reference.depthLimit ||
            (calibration != null &&
                bottomAngle > (calibration['bottom_median'] as num) &&
                rom < (calibration['rom_limit'] as num)));
    for (final pair in alignment.$2) {
      final flags = _flags(
        fs[pair.$1],
        pair.$2,
        front,
      ).map((r) => r.type).toSet();
      for (final rule in rulesFor(reference.exercise)) {
        final isDepth = ['shallow', 'short_rom'].contains(rule.type);
        hits[rule.type] = (isDepth ? depthBad : flags.contains(rule.type))
            ? (hits[rule.type] ?? 0) + 1
            : 0;
        maxRun[rule.type] = math.max(maxRun[rule.type] ?? 0, hits[rule.type]!);
      }
    }
    final errors = <Map<String, dynamic>>[];
    _heldCues = [];
    for (final rule in rulesFor(reference.exercise)) {
      if ((maxRun[rule.type] ?? 0) >=
          math.max(1, (4 * 48 / _buffer.length).ceil())) {
        _heldCues.add(rule);
        errors.add({
          'type': rule.type,
          'cue': rule.cue,
          'direction': rule.sign,
          'joints': rule.joints.map((j) => coachJointNames[j]).toList(),
          'joint_indices': rule.joints,
          'signed_error': finiteMean(rule.indices.map((i) => signed[i])),
        });
      }
    }
    if ((lastQuality?['bad_probability'] as num? ?? 0) >= .5) {
      errors.sort(
        (a, b) => (reference.cuePriority[b['type']] as num? ?? 1).compareTo(
          reference.cuePriority[a['type']] as num? ?? 1,
        ),
      );
      _heldCues.sort(
        (a, b) => (reference.cuePriority[b.type] as num? ?? 1).compareTo(
          reference.cuePriority[a.type] as num? ?? 1,
        ),
      );
    }
    return {
      'quality': lastQuality,
      'rep': counter.count,
      'start_ms': _startMs,
      'end_ms': ms,
      'dtw_distance': alignment.$1,
      'errors': errors,
      'signed_feature_errors': signed
          .map((v) => v.isFinite ? v : null)
          .toList(),
    };
  }

  CoachFrame update(List<PosePoint> pose, int ms) {
    final f = poseFeatures(pose), value = reference.primary(f);
    final completed = counter.update(value, ms);
    if (!value.isFinite) {
      _pending.clear();
      if (counter.gapMs > 1000) {
        _buffer.clear();
        _recent.clear();
      }
      return CoachFrame(
        count: counter.count,
        phase: counter.phase,
        stable: false,
        tracking: counter.gapMs <= 1000 ? 'held' : 'lost',
        cues: const [],
        joints: const {},
      );
    }
    if (_buffer.isEmpty) _startMs = ms;
    _buffer.add(pose);
    if (_buffer.length > 360) _buffer.removeAt(0);
    if (_buffer.length >= 12 && _buffer.length % 12 == 0) {
      final selected = referenceSelector?.call(_buffer);
      if (selected != null) reference = selected;
    }
    _recent.add(value);
    if (_recent.length > 5) _recent.removeAt(0);
    final a = reference.mean.map(reference.primary).toList();
    int bottom = 0;
    for (int i = 1; i < a.length; i++) {
      if (a[i] < a[bottom]) bottom = i;
    }
    final descending = _recent.length < 3 || _recent.last <= _recent.first;
    int phase = descending ? 0 : bottom;
    for (
      int i = descending ? 0 : bottom;
      i < (descending ? bottom + 1 : a.length);
      i++
    ) {
      if ((a[i] - value).abs() < (a[phase] - value).abs()) phase = i;
    }
    final flags = _flags(
      f,
      phase,
      frontalView(pose),
    ).map((r) => r.type).toSet();
    final cues = <CueRule>[];
    for (final r in rulesFor(reference.exercise)) {
      _pending[r.type] = flags.contains(r.type)
          ? (_pending[r.type] ?? 0) + 1
          : 0;
      if (_pending[r.type]! >= 4) cues.add(r);
    }
    Map<String, dynamic>? summary;
    if (completed && _buffer.length >= 6) {
      summary = _summarize(ms);
      repetitions.add(summary);
      _cueUntil = ms + 800;
      final tail = _buffer.sublist(math.max(0, _buffer.length - 3));
      _buffer
        ..clear()
        ..addAll(tail);
      _startMs = ms;
      _pending.clear();
    }
    if (ms <= _cueUntil) cues.addAll(_heldCues);
    return CoachFrame(
      count: counter.count,
      phase: counter.phase,
      stable: true,
      tracking: 'observed',
      cues: cues.map((r) => r.cue).toSet().toList(),
      joints: cues.expand((r) => r.joints).toSet(),
      summary: summary,
      quality: lastQuality,
    );
  }
}
