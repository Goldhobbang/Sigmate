import 'package:flutter/foundation.dart';
import 'package:sigmate/data/api_client.dart';
import 'package:sigmate/data/local_store.dart';
import 'package:sigmate/data/models.dart';

class AppController extends ChangeNotifier {
  AppController({ApiClient? apiClient, LocalStore? store})
    : api = apiClient ?? ApiClient(),
      _store = store ?? LocalStore();

  final LocalStore _store;
  ApiClient api;

  bool ready = false;
  bool checkingApi = false;
  bool? apiReachable;
  bool databaseOk = false;
  String? apiMessage;
  bool loadingSessions = false;
  String? sessionsError;
  List<ExerciseSession> sessions = const [];
  List<DietEntry> dietEntries = const [];
  List<RecoveryEntry> recoveryEntries = const [];
  int tabIndex = 0;

  Future<void> initialize() async {
    final savedUrl = await _store.readApiBaseUrl();
    if (savedUrl != null && savedUrl.trim().isNotEmpty) {
      api.baseUrl = savedUrl.trim();
    }
    dietEntries = await _store.readDiet();
    recoveryEntries = await _store.readRecovery();
    ready = true;
    notifyListeners();
    await refresh();
  }

  void setTab(int index) {
    tabIndex = index;
    notifyListeners();
    if (index == 2) {
      refreshSessions();
    }
  }

  Future<void> refresh() async {
    await Future.wait([refreshHealth(), refreshSessions()]);
  }

  Future<void> refreshHealth() async {
    checkingApi = true;
    notifyListeners();
    try {
      final report = await api.health();
      apiReachable = true;
      databaseOk = report.databaseOk;
      apiMessage = report.databaseOk ? 'API와 데이터베이스에 연결되었습니다.' : 'API는 응답했지만 데이터베이스를 사용할 수 없습니다.';
    } on ApiException catch (error) {
      apiReachable = true;
      databaseOk = false;
      apiMessage = error.message;
    } catch (_) {
      apiReachable = false;
      databaseOk = false;
      apiMessage = 'API에 연결하지 못했습니다.';
    } finally {
      checkingApi = false;
      notifyListeners();
    }
  }

  Future<void> refreshSessions() async {
    loadingSessions = true;
    sessionsError = null;
    notifyListeners();
    try {
      sessions = await api.listSessions();
    } on ApiException catch (error) {
      sessionsError = error.message;
    } catch (_) {
      sessionsError = '운동 기록을 불러오지 못했습니다.';
    } finally {
      loadingSessions = false;
      notifyListeners();
    }
  }

  Future<void> saveApiBaseUrl(String value) async {
    api.baseUrl = value.trim();
    await _store.writeApiBaseUrl(api.baseUrl);
    notifyListeners();
    await refresh();
  }

  Future<ExerciseSession> saveSession(SessionDraft draft) async {
    final saved = await api.createSession(draft);
    sessions = [saved, ...sessions];
    notifyListeners();
    return saved;
  }

  Future<void> addDiet(String description, int? kcal) async {
    final entry = DietEntry(
      id: _localId(),
      recordedAt: DateTime.now().toUtc(),
      description: description.trim(),
      kcal: kcal,
    );
    dietEntries = [entry, ...dietEntries];
    await _store.writeDiet(dietEntries);
    notifyListeners();
  }

  Future<void> addRecovery({required double sleepHours, required int soreness, required String note}) async {
    final entry = RecoveryEntry(
      id: _localId(),
      recordedAt: DateTime.now().toUtc(),
      sleepHours: sleepHours,
      soreness: soreness,
      note: note.trim(),
    );
    recoveryEntries = [entry, ...recoveryEntries];
    await _store.writeRecovery(recoveryEntries);
    notifyListeners();
  }

  String _localId() => DateTime.now().toUtc().microsecondsSinceEpoch.toString();
}
