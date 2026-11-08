String formatLocal(DateTime value) {
  final local = value.toLocal();
  String two(int number) => number.toString().padLeft(2, '0');
  final offset = local.timeZoneOffset;
  final sign = offset.isNegative ? '-' : '+';
  final absolute = offset.abs();
  final hours = two(absolute.inHours);
  final minutes = two(absolute.inMinutes.remainder(60));
  return '${local.year}-${two(local.month)}-${two(local.day)} '
      '${two(local.hour)}:${two(local.minute)} (UTC$sign$hours:$minutes)';
}

String formatDuration(Duration value) {
  String two(int number) => number.toString().padLeft(2, '0');
  final hours = two(value.inHours);
  final minutes = two(value.inMinutes.remainder(60));
  final seconds = two(value.inSeconds.remainder(60));
  return '$hours:$minutes:$seconds';
}

String sourceLabel(String source) {
  return switch (source) {
    'manual' => '직접 입력',
    'rule_based' => '규칙 기반 선언(서버 미검증)',
    'tcn' => 'TCN 선언(서버 미검증)',
    _ => source,
  };
}

String exerciseLabel(String apiValue) {
  return switch (apiValue) {
    'push_up' => '푸시업',
    'squat' => '스쿼트',
    _ => apiValue,
  };
}
