import 'dart:async';

import 'package:flutter/material.dart';
import 'package:sigmate/core/format.dart';
import 'package:sigmate/data/models.dart';
import 'package:sigmate/ui/session_result_screen.dart';
import 'package:sigmate/ui/widgets.dart';

class SessionScreen extends StatefulWidget {
  const SessionScreen({super.key, required this.exercise});

  final String exercise;

  @override
  State<SessionScreen> createState() => _SessionScreenState();
}

class _SessionScreenState extends State<SessionScreen> {
  Timer? _ticker;
  DateTime? _startedAt;
  Duration _elapsed = Duration.zero;
  int _repetitions = 0;
  final _notes = TextEditingController();

  @override
  void dispose() {
    _ticker?.cancel();
    _notes.dispose();
    super.dispose();
  }

  void _start() {
    _startedAt = DateTime.now().toUtc();
    _elapsed = Duration.zero;
    _ticker?.cancel();
    _ticker = Timer.periodic(const Duration(seconds: 1), (_) {
      if (!mounted || _startedAt == null) {
        return;
      }
      setState(() {
        _elapsed = DateTime.now().toUtc().difference(_startedAt!);
      });
    });
    setState(() {});
  }

  Future<void> _finish() async {
    final started = _startedAt;
    if (started == null) {
      return;
    }
    _ticker?.cancel();
    final draft = SessionDraft(
      exercise: widget.exercise,
      startedAt: started,
      endedAt: DateTime.now().toUtc(),
      repetitionCount: _repetitions,
      notes: _notes.text,
    );
    if (!mounted) {
      return;
    }
    await Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => SessionResultScreen(draft: draft)));
  }

  @override
  Widget build(BuildContext context) {
    final running = _startedAt != null;
    return Scaffold(
      appBar: SigmateAppBar(title: exerciseLabel(widget.exercise)),
      body: MobileFrame(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
          children: [
            const NoticeBanner(message: '카메라 자세 분석이 연결되어 있지 않습니다. 아래 횟수는 직접 센 값입니다.'),
            const SizedBox(height: 20),
            Text(formatDuration(_elapsed), style: Theme.of(context).textTheme.displaySmall, textAlign: TextAlign.center),
            const SizedBox(height: 16),
            Row(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                IconButton.filledTonal(
                  tooltip: '횟수 감소',
                  onPressed: _repetitions == 0 ? null : () => setState(() => _repetitions -= 1),
                  icon: const Icon(Icons.remove),
                ),
                Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 24),
                  child: Text('$_repetitions', style: Theme.of(context).textTheme.displayMedium),
                ),
                IconButton.filled(
                  tooltip: '횟수 증가',
                  onPressed: () => setState(() => _repetitions += 1),
                  icon: const Icon(Icons.add),
                ),
              ],
            ),
            const SizedBox(height: 8),
            const Text('직접 입력한 반복 횟수', textAlign: TextAlign.center),
            const SizedBox(height: 20),
            TextField(
              controller: _notes,
              maxLength: 2000,
              minLines: 2,
              maxLines: 4,
              decoration: const InputDecoration(
                labelText: '메모',
                border: OutlineInputBorder(),
                helperText: '선택 사항입니다. 서버에 저장하기 전에는 이 화면에만 있습니다.',
              ),
            ),
            const SizedBox(height: 12),
            if (!running)
              FilledButton(onPressed: _start, child: const Text('시작'))
            else
              FilledButton(onPressed: _finish, child: const Text('종료하고 결과 보기')),
          ],
        ),
      ),
    );
  }
}
