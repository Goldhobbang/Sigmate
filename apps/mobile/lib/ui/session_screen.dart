import 'dart:async';

import 'package:flutter/material.dart';
import 'package:sigmate/core/format.dart';
import 'package:sigmate/data/models.dart';
import 'package:sigmate/features/workout_session/exercise_analyzer.dart';
import 'package:sigmate/features/workout_session/mediapipe_pose_analyzer.dart';
import 'package:sigmate/ui/camera_preview_panel.dart';
import 'package:sigmate/ui/session_result_screen.dart';
import 'package:sigmate/ui/widgets.dart';

class SessionScreen extends StatefulWidget {
  const SessionScreen({super.key, required this.exercise});

  final String exercise;

  @override
  State<SessionScreen> createState() => _SessionScreenState();
}

class _SessionScreenState extends State<SessionScreen>
    with WidgetsBindingObserver {
  Timer? _ticker;
  final Stopwatch _stopwatch = Stopwatch();
  DateTime? _startedAt;
  Duration _elapsed = Duration.zero;
  int? _repetitions;
  int? _ruleRepetitions;
  String? _poseFeedback;
  bool _paused = false;
  bool _finished = false;
  final _notes = TextEditingController();

  bool get _active => _startedAt != null && !_finished;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _ticker?.cancel();
    _notes.dispose();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if ((state == AppLifecycleState.inactive ||
            state == AppLifecycleState.paused) &&
        _startedAt != null &&
        !_paused &&
        !_finished) {
      _pause();
    }
  }

  void _onPoseAnalysis(ExerciseAnalysis analysis) {
    if (!mounted || _paused || _finished || _startedAt == null) {
      return;
    }
    setState(() {
      _ruleRepetitions = analysis.repetitionCount ?? _ruleRepetitions;
      _poseFeedback = analysis.feedback;
    });
  }

  void _start() {
    if (_startedAt == null) {
      _startedAt = DateTime.now().toUtc();
      _elapsed = Duration.zero;
    }
    _paused = false;
    _stopwatch.start();
    _ticker?.cancel();
    _ticker = Timer.periodic(const Duration(seconds: 1), (_) {
      if (!mounted || _paused || !_stopwatch.isRunning) {
        return;
      }
      setState(() {
        _elapsed = _stopwatch.elapsed;
      });
    });
    setState(() {});
  }

  void _pause() {
    _ticker?.cancel();
    _stopwatch.stop();
    setState(() {
      _elapsed = _stopwatch.elapsed;
      _paused = true;
    });
  }

  Future<void> _finish() async {
    final started = _startedAt;
    if (started == null) {
      return;
    }
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('운동을 종료할까요?'),
        content: const Text('종료 후 결과를 확인하고 직접 저장할 수 있습니다.'),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('계속하기'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('종료'),
          ),
        ],
      ),
    );
    if (confirmed != true || !mounted) {
      return;
    }
    _ticker?.cancel();
    _stopwatch.stop();
    setState(() {
      _elapsed = _stopwatch.elapsed;
      _finished = true;
    });
    final draft = SessionDraft(
      exercise: widget.exercise,
      startedAt: started,
      endedAt: DateTime.now().toUtc(),
      durationSeconds: _elapsed.inSeconds,
      repetitionCount: _repetitions ?? _ruleRepetitions,
      repetitionCountSource: _repetitions == null && _ruleRepetitions != null
          ? 'rule_based'
          : 'manual',
      notes: _notes.text,
    );
    await Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (_) => SessionResultScreen(draft: draft),
      ),
    );
    // Result screen closed without "기록 보기" (which pops past this route):
    // the session is over, so leave instead of showing a dead screen.
    if (mounted && (ModalRoute.of(context)?.isCurrent ?? false)) {
      Navigator.of(context).pop();
    }
  }

  int get _shownCount => _repetitions ?? _ruleRepetitions ?? 0;

  Future<void> _confirmDiscard() async {
    final shouldDiscard = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('세션을 종료할까요?'),
        content: const Text('저장하지 않고 나가면 이번 세션은 기록되지 않습니다.'),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('계속 운동하기'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('나가기'),
          ),
        ],
      ),
    );
    if (shouldDiscard == true && mounted) {
      setState(() => _finished = true);
      Navigator.of(context).pop();
    }
  }

  @override
  Widget build(BuildContext context) {
    final canEditCount = _startedAt != null && !_paused && !_finished;
    return PopScope<Object?>(
      canPop: !_active,
      onPopInvokedWithResult: (didPop, result) {
        if (!didPop && _active) {
          unawaited(_confirmDiscard());
        }
      },
      child: Scaffold(
        appBar: SigmateAppBar(title: exerciseLabel(widget.exercise)),
        body: MobileFrame(
          child: ListView(
            padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
            children: [
              CameraPreviewPanel(
                key: ValueKey(widget.exercise),
                exercise: widget.exercise,
                counting: _active && !_paused,
                onAnalysis: _onPoseAnalysis,
              ),
              const SizedBox(height: 10),
              Text(
                MediaPipePoseAnalyzer.isSupported
                    ? 'MediaPipe로 관절을 읽고, 관절 각도 규칙으로만 횟수를 셉니다. 영상은 저장하지 않습니다. 학습된 자세 점수는 없습니다.'
                    : '이 플랫폼에는 MediaPipe가 연결되어 있지 않습니다. 미리보기만 표시하고 영상은 저장하지 않습니다.',
                textAlign: TextAlign.center,
              ),
              if (_poseFeedback != null) ...[
                const SizedBox(height: 8),
                Text(_poseFeedback!, textAlign: TextAlign.center),
              ],
              const SizedBox(height: 18),
              Text(
                formatDuration(_elapsed),
                style: Theme.of(context).textTheme.displaySmall,
                textAlign: TextAlign.center,
              ),
              const SizedBox(height: 14),
              Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  IconButton.filledTonal(
                    tooltip: '횟수 감소',
                    onPressed: !canEditCount || _shownCount == 0
                        ? null
                        : () => setState(() => _repetitions = _shownCount - 1),
                    icon: const Icon(Icons.remove),
                  ),
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 24),
                    child: Text(
                      _repetitions?.toString() ??
                          _ruleRepetitions?.toString() ??
                          '—',
                      style: Theme.of(context).textTheme.displayMedium,
                    ),
                  ),
                  IconButton.filled(
                    tooltip: '횟수 증가',
                    onPressed: !canEditCount || _shownCount >= 10000
                        ? null
                        : () => setState(() => _repetitions = _shownCount + 1),
                    icon: const Icon(Icons.add),
                  ),
                ],
              ),
              const SizedBox(height: 6),
              Text(
                _repetitions == null && _ruleRepetitions != null
                    ? '규칙 기반 자동 횟수입니다. +/-로 고치면 직접 입력으로 저장합니다.'
                    : _repetitions != null
                    ? '직접 입력한 횟수를 저장합니다.'
                    : '직접 센 횟수는 선택 입력',
                textAlign: TextAlign.center,
              ),
              const SizedBox(height: 18),
              TextField(
                controller: _notes,
                enabled: !_finished,
                maxLength: 2000,
                minLines: 2,
                maxLines: 4,
                decoration: const InputDecoration(
                  labelText: '메모 (선택)',
                  border: OutlineInputBorder(),
                  helperText: '메모는 기기 안의 운동 기록에 저장됩니다.',
                ),
              ),
              const SizedBox(height: 12),
              if (_startedAt == null)
                FilledButton(onPressed: _start, child: const Text('운동 시작'))
              else if (!_finished) ...[
                OutlinedButton.icon(
                  onPressed: _paused ? _start : _pause,
                  icon: Icon(_paused ? Icons.play_arrow : Icons.pause),
                  label: Text(_paused ? '운동 계속하기' : '일시정지'),
                ),
                const SizedBox(height: 8),
                FilledButton(onPressed: _finish, child: const Text('운동 종료')),
              ],
            ],
          ),
        ),
      ),
    );
  }
}
