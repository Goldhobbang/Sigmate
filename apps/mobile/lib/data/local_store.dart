import 'dart:convert';

import 'package:shared_preferences/shared_preferences.dart';
import 'package:sigmate/data/models.dart';

class LocalStore {
  static const _apiKey = 'sigmate.api_base_url';
  static const _dietKey = 'sigmate.diet_entries';
  static const _recoveryKey = 'sigmate.recovery_entries';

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
    await _writeList(_recoveryKey, entries.map((entry) => entry.toJson()).toList());
  }

  Future<List<T>> _readList<T>(String key, T Function(Map<String, dynamic>) decode) async {
    final preferences = await SharedPreferences.getInstance();
    final raw = preferences.getString(key);
    if (raw == null || raw.isEmpty) {
      return [];
    }
    try {
      final decoded = jsonDecode(raw);
      if (decoded is! List) {
        return [];
      }
      return decoded.whereType<Map<String, dynamic>>().map(decode).toList();
    } catch (_) {
      return [];
    }
  }

  Future<void> _writeList(String key, List<Map<String, dynamic>> values) async {
    final preferences = await SharedPreferences.getInstance();
    await preferences.setString(key, jsonEncode(values));
  }
}
