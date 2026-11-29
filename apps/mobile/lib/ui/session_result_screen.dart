import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';
import 'package:sigmate/core/format.dart';
import 'package:sigmate/data/api_client.dart';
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
    } on ApiException catch (error) {
      setState(() => _error = error.message);
    } catch (_) {
      setState(() => _error = '세션을 저장하지 못했습니다.');
    } finally {
      if (mounted) {
        setState(() => _saving = false);
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final draft = widget.draft;
    return Scaffold(
      appBar: const SigmateAppBar(title: '세션 결과'),
      body: SafeArea(
        top: false,
        child: MobileFrame(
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
                      '반복 ${draft.repetitionCount}회 · 출처 ${draft.repetitionCountSource == 'manual' ? '직접 입력' : '온디바이스 관절 분석'}',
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
              const NoticeBanner(message: '이 결과는 자세 점수나 의학적 판단이 아닙니다.'),
              if (draft.summaryPath != null) ...[
                const SizedBox(height: 12),
                const Text('회차별 요약이 기기에 저장되었습니다. 영상은 저장하지 않습니다.'),
                SelectableText(draft.summaryPath!),
              ],
              for (final rep in draft.repSummaries)
                Card(
                  child: ListTile(
                    title: Text(
                      '${rep["rep"]}회 · DTW ${(rep["dtw_distance"] as num).toStringAsFixed(3)}',
                    ),
                    trailing:
                        rep['quality'] == null ||
                            (rep['quality'] as Map)['available'] == false
                        ? null
                        : Text(
                            'good ${(((rep["quality"] as Map)["good_probability"] as num) * 100).toStringAsFixed(0)}%\n'
                            'bad ${(((rep["quality"] as Map)["bad_probability"] as num) * 100).toStringAsFixed(0)}%',
                          ),
                    subtitle: Text(
                      (rep['errors'] as List).isEmpty
                          ? '검출된 오류 없음'
                          : (rep['errors'] as List)
                                .map((e) => e['cue'])
                                .join('\n'),
                    ),
                  ),
                ),
              const SizedBox(height: 16),
              if (_savedId != null)
                Text('저장되었습니다. 기록 ID $_savedId')
              else
                FilledButton(
                  onPressed: _saving ? null : _save,
                  child: Text(_saving ? '저장 중' : '서버에 저장'),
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
