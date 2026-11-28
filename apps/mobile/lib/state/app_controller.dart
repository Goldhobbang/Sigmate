import 'package:flutter/foundation.dart';
import 'package:sigmate/data/local_store.dart';
import 'package:sigmate/data/models.dart';

class AppController extends ChangeNotifier {
  AppController({LocalStore? store}) : _store = store ?? LocalStore();

  final LocalStore _store;

  bool ready = false;
  String? initializationError;
  bool onboardingComplete = false;
  List<ExerciseSession> sessions = const [];
  List<DietEntry> dietEntries = const [];
  List<RecoveryEntry> recoveryEntries = const [];
  int tabIndex = 0;

  Future<void> initialize() async {
    ready = false;
    initializationError = null;
    notifyListeners();
    try {
      onboardingComplete = await _store.readOnboardingComplete();
      sessions = await _store.readSessions();
      dietEntries = await _store.readDiet();
      recoveryEntries = await _store.readRecovery();
    } catch (error) {
      initializationError =
          '기기 저장소의 기록을 불러오지 못했습니다. 저장 데이터 상태를 확인해 주세요. ($error)';
    } finally {
      ready = true;
      notifyListeners();
    }
  }

  Future<void> completeOnboarding() async {
    await _store.writeOnboardingComplete();
    onboardingComplete = true;
    notifyListeners();
  }

  void setTab(int index) {
    tabIndex = index;
    notifyListeners();
  }

  Future<ExerciseSession> saveSession(SessionDraft draft) async {
    final saved = ExerciseSession.fromDraft(_localId(), draft);
    final updated = [saved, ...sessions];
    await _store.writeSessions(updated);
    sessions = updated;
    notifyListeners();
    return saved;
  }

  Future<void> clearSessions() async {
    await _store.clearSessions();
    sessions = const [];
    notifyListeners();
  }

  Future<void> addDiet(String description, int? kcal) async {
    final entry = DietEntry(
      id: _localId(),
      recordedAt: DateTime.now().toUtc(),
      description: description.trim(),
      kcal: kcal,
    );
    final updated = [entry, ...dietEntries];
    await _store.writeDiet(updated);
    dietEntries = updated;
    notifyListeners();
  }

  Future<void> addRecovery({
    required double sleepHours,
    required int soreness,
    required String note,
  }) async {
    final entry = RecoveryEntry(
      id: _localId(),
      recordedAt: DateTime.now().toUtc(),
      sleepHours: sleepHours,
      soreness: soreness,
      note: note.trim(),
    );
    final updated = [entry, ...recoveryEntries];
    await _store.writeRecovery(updated);
    recoveryEntries = updated;
    notifyListeners();
  }

  String _localId() => DateTime.now().toUtc().microsecondsSinceEpoch.toString();
}
