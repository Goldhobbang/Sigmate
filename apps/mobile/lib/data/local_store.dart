import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:sigmate/data/models.dart';

class LocalStore {
  static const _apiKey = 'sigmate.api_base_url';
  static const _onboardingKey = 'sigmate.onboarding_complete';
  static const _sessionsKey = 'sigmate.exercise_sessions';
  static const _dietKey = 'sigmate.diet_entries';
  static const _recoveryKey = 'sigmate.recovery_entries';

  Future<bool> readOnboardingComplete() async {
    final preferences = await SharedPreferences.getInstance();
    return preferences.getBool(_onboardingKey) ?? false;
  }

  Future<void> writeOnboardingComplete() async {
    final preferences = await SharedPreferences.getInstance();
    if (!await preferences.setBool(_onboardingKey, true)) {
      throw StateError('온보딩 완료 상태를 저장하지 못했습니다.');
    }
  }

  Future<List<ExerciseSession>> readSessions() async {
    return _readList(_sessionsKey, ExerciseSession.fromJson);
  }

  Future<void> writeSessions(List<ExerciseSession> sessions) async {
    await _writeList(
      _sessionsKey,
      sessions.map((session) => session.toJson()).toList(),
    );
  }

  Future<void> clearSessions() async {
    final preferences = await SharedPreferences.getInstance();
    if (!await preferences.remove(_sessionsKey)) {
      throw StateError('운동 기록을 기기에서 삭제하지 못했습니다.');
    }
  }

  Future<String?> readApiBaseUrl() async {
    final preferences = await SharedPreferences.getInstance();
    return preferences.getString(_apiKey);
  }

  Future<void> writeApiBaseUrl(String value) async {
    final preferences = await SharedPreferences.getInstance();
    await preferences.setString(_apiKey, value.trim());
  }

  Future<List<DietEntry>> readDiet() async {
    return _readList(_dietKey, DietEntry.fromJson);
  }

  Future<void> writeDiet(List<DietEntry> entries) async {
    await _writeList(_dietKey, entries.map((entry) => entry.toJson()).toList());
  }

  Future<List<RecoveryEntry>> readRecovery() async {
    return _readList(_recoveryKey, RecoveryEntry.fromJson);
  }

  Future<void> writeRecovery(List<RecoveryEntry> entries) async {
    await _writeList(
      _recoveryKey,
      entries.map((entry) => entry.toJson()).toList(),
    );
  }

  Future<List<T>> _readList<T>(
    String key,
    T Function(Map<String, dynamic>) decode,
  ) async {
    final preferences = await SharedPreferences.getInstance();
    final raw = preferences.getString(key);
    if (raw == null || raw.isEmpty) {
      return [];
    }
    // A damaged entry must not lock the user out of the app. Readable entries
    // are kept, and the original text is copied to `<key>.backup` before the
    // next write drops the unreadable ones.
    Object? decoded;
    try {
      decoded = jsonDecode(raw);
    } on FormatException {
      decoded = null;
    }
    final entries = <T>[];
    var damaged = decoded is! List;
    if (decoded is List) {
      for (final entry in decoded) {
        try {
          entries.add(decode(entry as Map<String, dynamic>));
        } catch (_) {
          damaged = true;
        }
      }
    }
    if (damaged) {
      debugPrint(
        'Stored list "$key" had unreadable data; kept ${entries.length} entries.',
      );
      await preferences.setString('$key.backup', raw);
    }
    return entries;
  }

  Future<void> _writeList(String key, List<Map<String, dynamic>> values) async {
    final preferences = await SharedPreferences.getInstance();
    if (!await preferences.setString(key, jsonEncode(values))) {
      throw StateError('기록을 기기에 저장하지 못했습니다.');
    }
  }
}
