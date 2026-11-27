import 'package:file_selector/file_selector.dart';
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:sigmate/data/api_client.dart';
import 'package:sigmate/data/models.dart';
import 'package:sigmate/state/app_controller.dart';
import 'package:sigmate/ui/widgets.dart';

class PoseAssessmentCard extends StatefulWidget {
  const PoseAssessmentCard({super.key, required this.exercise});

  final String exercise;

  @override
  State<PoseAssessmentCard> createState() => _PoseAssessmentCardState();
}

class _PoseAssessmentCardState extends State<PoseAssessmentCard> {
  static const _videoType = XTypeGroup(
    label: '운동 영상',
    extensions: ['mp4', 'mov', 'webm'],
    mimeTypes: ['video/mp4', 'video/quicktime', 'video/webm'],
    uniformTypeIdentifiers: ['public.movie'],
  );
  static const _maxBytes = 20 * 1024 * 1024;

  late final Future<bool?> _availability;
  bool _sideView = false;
  bool _busy = false;
  String? _error;
  PoseAssessment? _result;

  bool get _needsSideView => widget.exercise == 'push_up';

  @override
  void initState() {
    super.initState();
    _availability = _checkAvailability(context.read<AppController>().api);
  }

  Future<bool?> _checkAvailability(ApiClient api) async {
    try {
      return await api.poseAssessmentAvailable(widget.exercise);
    } catch (_) {
      return null;
    }
  }

  Future<void> _assess() async {
    final api = context.read<AppController>().api;
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final file = await openFile(acceptedTypeGroups: [_videoType]);
      if (!mounted || file == null) return;

      setState(() => _result = null);
      final length = await file.length();
      if (length == 0 || length > _maxBytes) {
        throw ApiException('비어 있지 않은 20 MB 이하 영상을 선택해 주세요.');
      }
      final format = file.name.split('.').last.toLowerCase();
      if (!const {'mp4', 'mov', 'webm'}.contains(format)) {
        throw ApiException('MP4, MOV, WebM 영상을 선택해 주세요.');
      }
      final result = await api.assessPose(
        exercise: widget.exercise,
        format: format,
        sideView: _sideView,
        video: await file.readAsBytes(),
      );
      if (mounted) setState(() => _result = result);
    } on ApiException catch (error) {
      if (mounted) setState(() => _error = error.message);
    } catch (_) {
      if (mounted) {
        setState(() => _error = '영상 분석에 실패했습니다. API 연결과 영상 파일을 확인해 주세요.');
      }
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final result = _result;
    final theme = Theme.of(context);
    return SectionCard(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text('영상 자세 평가', style: theme.textTheme.titleLarge),
          const SizedBox(height: 8),
          const Text('전신이 보이는 3~20초 운동 영상을 선택하세요. 영상은 분석 서버로 전송되며 처리 후 삭제됩니다.'),
          const Text('MP4 · MOV · WebM / 20 MB 이하 / 15 FPS 이상'),
          if (_needsSideView)
            CheckboxListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text('푸시업을 측면에서 촬영했어요'),
              value: _sideView,
              onChanged: _busy
                  ? null
                  : (value) => setState(() => _sideView = value ?? false),
            ),
          const SizedBox(height: 8),
          FutureBuilder<bool?>(
            future: _availability,
            builder: (context, snapshot) {
              if (snapshot.data == false) {
                return const Text('서버에 이 운동의 자세 평가 모델이 아직 설치되지 않았습니다.');
              }
              final disabled =
                  snapshot.connectionState != ConnectionState.done ||
                  _busy ||
                  (_needsSideView && !_sideView);
              return OutlinedButton.icon(
                onPressed: disabled ? null : _assess,
                icon: const Icon(Icons.video_file_outlined),
                label: Text(_busy ? '영상 처리 중…' : '영상 선택 및 분석'),
              );
            },
          ),
          if (_busy) ...[
            const SizedBox(height: 8),
            const LinearProgressIndicator(),
          ],
          if (_error != null) ...[
            const SizedBox(height: 8),
            Text(_error!, style: TextStyle(color: theme.colorScheme.error)),
          ],
          if (result != null) ...[
            const SizedBox(height: 12),
            Text(switch (result.status) {
              'correct' => '올바른 자세',
              'needs_correction' => '교정 필요',
              _ => '판정 보류',
            }, style: theme.textTheme.titleMedium),
            if (result.score != null)
              Text(
                '모델 점수 ${result.score} / 100',
                style: theme.textTheme.headlineSmall,
              ),
            Text(result.feedback),
            if (result.score != null)
              const Text('영상 전체가 올바른 자세에 얼마나 가까운지 나타내는 모델 분류 점수입니다.'),
          ],
        ],
      ),
    );
  }
}
