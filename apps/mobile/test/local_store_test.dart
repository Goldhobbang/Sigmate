import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:sigmate/data/local_store.dart';
import 'package:sigmate/data/models.dart';

const _key = 'sigmate.exercise_sessions';

void main() {
  test('session keeps rule_based source through save and reload', () async {
    SharedPreferences.setMockInitialValues({});
    final store = LocalStore();
    final draft = SessionDraft(
      exercise: 'push_up',
      startedAt: DateTime.utc(2026, 11, 28, 9),
      endedAt: DateTime.utc(2026, 11, 28, 9, 5),
      durationSeconds: 300,
      repetitionCount: 12,
      repetitionCountSource: 'rule_based',
      notes: '',
    );
    await store.writeSessions([ExerciseSession.fromDraft('1', draft)]);

    final loaded = await store.readSessions();
    expect(loaded.single.repetitionCount, 12);
    expect(loaded.single.repetitionCountSource, 'rule_based');
  });

  test('damaged entry is skipped and original text is backed up', () async {
    const good =
        '{"id":"1","exercise":"squat","started_at":"2026-11-28T09:00:00.000Z",'
        '"ended_at":null,"duration_seconds":60,"repetition_count":null,'
        '"repetition_count_source":"manual","notes":null,'
        '"created_at":"2026-11-28T09:01:00.000Z"}';
    const raw = '[$good, {"id": 2}, "junk"]';
    SharedPreferences.setMockInitialValues({_key: raw});

    final loaded = await LocalStore().readSessions();
    expect(loaded.map((session) => session.id), ['1']);
    final preferences = await SharedPreferences.getInstance();
    expect(preferences.getString('$_key.backup'), raw);
  });

  test('unparseable list does not throw', () async {
    SharedPreferences.setMockInitialValues({_key: '{not json'});
    expect(await LocalStore().readSessions(), isEmpty);
    final preferences = await SharedPreferences.getInstance();
    expect(preferences.getString('$_key.backup'), '{not json');
  });
}
