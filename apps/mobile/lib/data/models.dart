class HealthReport {
  const HealthReport({
    required this.databaseOk,
    required this.authentication,
    required this.timeUtc,
  });

  final bool databaseOk;
  final String authentication;
  final DateTime? timeUtc;

  factory HealthReport.fromJson(Map<String, dynamic> json) {
    final rawTime = json['time_utc'];
    return HealthReport(
      databaseOk: json['database'] == 'ok',
      authentication: json['authentication'] as String? ?? 'not_implemented',
      timeUtc: rawTime is String ? DateTime.tryParse(rawTime) : null,
    );
  }
}

class ExerciseSession {
  const ExerciseSession({
    required this.id,
    required this.exercise,
    required this.startedAt,
    required this.endedAt,
    required this.repetitionCount,
    required this.repetitionCountSource,
    required this.notes,
    required this.createdAt,
  });

  final String id;
  final String exercise;
  final DateTime startedAt;
  final DateTime? endedAt;
  final int? repetitionCount;
  final String repetitionCountSource;
  final String? notes;
  final DateTime createdAt;

  factory ExerciseSession.fromJson(Map<String, dynamic> json) {
    return ExerciseSession(
      id: json['id'] as String,
      exercise: json['exercise'] as String,
      startedAt: DateTime.parse(json['started_at'] as String),
      endedAt: json['ended_at'] == null ? null : DateTime.parse(json['ended_at'] as String),
      repetitionCount: json['repetition_count'] as int?,
      repetitionCountSource: json['repetition_count_source'] as String,
      notes: json['notes'] as String?,
      createdAt: DateTime.parse(json['created_at'] as String),
    );
  }
}

class SessionDraft {
  const SessionDraft({
    required this.exercise,
    required this.startedAt,
    required this.endedAt,
    required this.repetitionCount,
    required this.notes,
  });

  final String exercise;
  final DateTime startedAt;
  final DateTime endedAt;
  final int repetitionCount;
  final String notes;

  Map<String, dynamic> toJson() {
    return {
      'exercise': exercise,
      'started_at': startedAt.toUtc().toIso8601String(),
      'ended_at': endedAt.toUtc().toIso8601String(),
      'repetition_count': repetitionCount,
      'repetition_count_source': 'manual',
      'notes': notes.trim().isEmpty ? null : notes.trim(),
    };
  }
}

class DietEntry {
  const DietEntry({
    required this.id,
    required this.recordedAt,
    required this.description,
    required this.kcal,
  });

  final String id;
  final DateTime recordedAt;
  final String description;
  final int? kcal;

  Map<String, dynamic> toJson() {
    return {
      'id': id,
      'recorded_at': recordedAt.toUtc().toIso8601String(),
      'description': description,
      'kcal': kcal,
    };
  }

  factory DietEntry.fromJson(Map<String, dynamic> json) {
    return DietEntry(
      id: json['id'] as String,
      recordedAt: DateTime.parse(json['recorded_at'] as String),
      description: json['description'] as String,
      kcal: json['kcal'] as int?,
    );
  }
}

class RecoveryEntry {
  const RecoveryEntry({
    required this.id,
    required this.recordedAt,
    required this.sleepHours,
    required this.soreness,
    required this.note,
  });

  final String id;
  final DateTime recordedAt;
  final double sleepHours;
  final int soreness;
  final String note;

  Map<String, dynamic> toJson() {
    return {
      'id': id,
      'recorded_at': recordedAt.toUtc().toIso8601String(),
      'sleep_hours': sleepHours,
      'soreness': soreness,
      'note': note,
    };
  }

  factory RecoveryEntry.fromJson(Map<String, dynamic> json) {
    return RecoveryEntry(
      id: json['id'] as String,
      recordedAt: DateTime.parse(json['recorded_at'] as String),
      sleepHours: (json['sleep_hours'] as num).toDouble(),
      soreness: json['soreness'] as int,
      note: json['note'] as String? ?? '',
    );
  }
}

class PoseAssessment {
  const PoseAssessment({
    required this.status,
    required this.score,
    required this.feedback,
  });

  factory PoseAssessment.fromJson(Map<String, dynamic> json) => PoseAssessment(
    status: json['status'] as String,
    score: json['score'] as int?,
    feedback: json['feedback'] as String,
  );

  final String status;
  final int? score;
  final String feedback;
}
