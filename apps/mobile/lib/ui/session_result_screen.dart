import 'dart:async';

import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:sigmate/core/format.dart';
import 'package:sigmate/data/models.dart';
import 'package:sigmate/state/app_controller.dart';
import 'package:sigmate/ui/widgets.dart';

class SessionResultScreen extends StatefulWidget {
  const SessionResultScreen({super.key, required this.draft});

  final SessionDraft draft;

  @override
  State<SessionResultScreen> createState() => _SessionResultScreenState();
}

class _SessionResultScreenState extends State<SessionResultScreen> {
  bool _saving = false;
  String? _error;
  String? _savedId;

  Future<void> _save() async {
    setState(() {
      _saving = true;
      _error = null;
    });
    try {
      final saved = await context.read<AppController>().saveSession(
        widget.draft,
      );
      if (!mounted) {
        return;
      }
      setState(() => _savedId = saved.id);
    } catch (error) {
      if (mounted) {
        setState(
          () => _error = '기록을 이 기기에 저장하지 못했습니다. 저장 공간을 확인해 주세요. ($error)',
        );
      }
    } finally {
      if (mounted) {
        setState(() => _saving = false);
      }
    }
  }

  Future<void> _confirmLeave() async {
    final leave = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('저장하지 않고 나갈까요?'),
        content: const Text('이번 운동 기록은 저장되지 않습니다.'),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('취소'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('나가기'),
          ),
        ],
      ),
    );
    if (leave == true && mounted) {
      // Bypass PopScope: canPop is still false until saved.
      Navigator.of(context).pop();
    }
  }

  @override
  Widget build(BuildContext context) {
    final draft = widget.draft;
    return PopScope<Object?>(
      canPop: _savedId != null,
      onPopInvokedWithResult: (didPop, _) {
        if (!didPop && !_saving) {
          unawaited(_confirmLeave());
        }
      },
      child: Scaffold(
        appBar: const SigmateAppBar(title: '세션 결과'),
        body: MobileFrame(
          child: ListView(
            padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
            children: [
              SectionCard(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      exerciseLabel(draft.exercise),
                      style: Theme.of(context).textTheme.headlineSmall,
                    ),
                    const SizedBox(height: 8),
                    Text(
                      '운동 시간 ${formatDuration(Duration(seconds: draft.durationSeconds))}'
                      '${draft.repetitionCount == null ? '' : ' · 반복 ${draft.repetitionCount}회 (${sourceLabel(draft.repetitionCountSource)})'}',
                    ),
                    const SizedBox(height: 4),
                    Text('시작 ${formatLocal(draft.startedAt)}'),
                    Text('종료 ${formatLocal(draft.endedAt)}'),
                    if (draft.notes.trim().isNotEmpty) ...[
                      const SizedBox(height: 8),
                      Text(draft.notes.trim()),
                    ],
                  ],
                ),
              ),
              const SizedBox(height: 12),
              const NoticeBanner(
                message:
                    '자세 점수는 없습니다. 자동 횟수는 관절 각도 규칙으로 센 값이며 정확도는 검증되지 않았습니다.',
              ),
              const SizedBox(height: 16),
              if (_savedId != null) ...[
                const Text('이 기기에 운동 기록을 저장했습니다.'),
                const SizedBox(height: 12),
                FilledButton(
                  onPressed: () {
                    context.read<AppController>().setTab(2);
                    Navigator.of(context).popUntil((route) => route.isFirst);
                  },
                  child: const Text('운동 기록 보기'),
                ),
              ] else
                FilledButton(
                  onPressed: _saving ? null : _save,
                  child: Text(_saving ? '저장 중' : '이 기기에 기록 저장'),
                ),
              if (_error != null) ...[
                const SizedBox(height: 12),
                Text(
                  _error!,
                  style: TextStyle(color: Theme.of(context).colorScheme.error),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}
