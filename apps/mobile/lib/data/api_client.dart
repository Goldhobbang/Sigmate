import 'dart:convert';

import 'package:http/http.dart' as http;
import 'package:sigmate/data/models.dart';

class ApiException implements Exception {
  ApiException(this.message, {this.statusCode});

  final String message;
  final int? statusCode;

  @override
  String toString() => message;
}

class ApiClient {
  ApiClient({http.Client? client, this.baseUrl = defaultBaseUrl}) : _client = client ?? http.Client();

  static const defaultBaseUrl = 'http://127.0.0.1:8000';
  static const _timeout = Duration(seconds: 8);

  final http.Client _client;
  String baseUrl;

  Uri _uri(String path) {
    final root = baseUrl.endsWith('/') ? baseUrl.substring(0, baseUrl.length - 1) : baseUrl;
    return Uri.parse('$root$path');
  }

  Future<HealthReport> health() async {
    final response = await _client.get(_uri('/health')).timeout(_timeout);
    final json = _decodeMap(response);
    if (response.statusCode != 200 && response.statusCode != 503) {
      throw ApiException(_message(json, response.statusCode), statusCode: response.statusCode);
    }
    return HealthReport.fromJson(json);
  }

  Future<List<ExerciseSession>> listSessions() async {
    final response = await _client.get(_uri('/api/v1/exercise-sessions')).timeout(_timeout);
    if (response.statusCode != 200) {
      throw ApiException(_message(_tryMap(response), response.statusCode), statusCode: response.statusCode);
    }
    final decoded = jsonDecode(utf8.decode(response.bodyBytes));
    if (decoded is! List) {
      throw ApiException('세션 목록 형식이 올바르지 않습니다.');
    }
    return decoded
        .whereType<Map<String, dynamic>>()
        .map(ExerciseSession.fromJson)
        .toList(growable: false);
  }

  Future<ExerciseSession> createSession(SessionDraft draft) async {
    final response = await _client
        .post(
          _uri('/api/v1/exercise-sessions'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode(draft.toJson()),
        )
        .timeout(_timeout);
    final json = _tryMap(response);
    if (response.statusCode != 201) {
      throw ApiException(_message(json, response.statusCode), statusCode: response.statusCode);
    }
    return ExerciseSession.fromJson(json);
  }

  Future<bool> poseAssessmentAvailable(String exercise) async {
    final response = await _client
        .get(_uri('/api/v1/pose-assessments/$exercise'))
        .timeout(_timeout);
    final json = _tryMap(response);
    if (response.statusCode != 200) {
      throw ApiException(_message(json, response.statusCode), statusCode: response.statusCode);
    }
    return json['available'] == true;
  }

  Future<PoseAssessment> assessPose({
    required String exercise,
    required String format,
    required bool sideView,
    required List<int> video,
  }) async {
    final uri = _uri('/api/v1/pose-assessments/$exercise').replace(
      queryParameters: {'format': format, 'side_view': sideView.toString()},
    );
    final response = await _client
        .post(uri, headers: const {'Content-Type': 'application/octet-stream'}, body: video)
        .timeout(const Duration(minutes: 3));
    final json = _tryMap(response);
    if (response.statusCode != 200) {
      throw ApiException(_message(json, response.statusCode), statusCode: response.statusCode);
    }
    return PoseAssessment.fromJson(json);
  }

  Map<String, dynamic> _decodeMap(http.Response response) {
    final json = _tryMap(response);
    if (json.isEmpty && response.body.isNotEmpty) {
      throw ApiException('응답을 해석할 수 없습니다.', statusCode: response.statusCode);
    }
    return json;
  }

  Map<String, dynamic> _tryMap(http.Response response) {
    try {
      final decoded = jsonDecode(utf8.decode(response.bodyBytes));
      if (decoded is Map<String, dynamic>) {
        return decoded;
      }
    } catch (_) {
      return const {};
    }
    return const {};
  }

  String _message(Map<String, dynamic> json, int statusCode) {
    final error = json['error'];
    if (error is Map && error['message'] is String) {
      return error['message'] as String;
    }
    return '요청이 실패했습니다. ($statusCode)';
  }
}
