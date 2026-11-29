import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:file_picker/file_picker.dart';
import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';
import 'package:sigmate/core/format.dart';
import 'package:sigmate/data/models.dart';
import 'package:sigmate/pose/coach_engine.dart';
import 'package:sigmate/pose/quality_model.dart';
import 'package:sigmate/pose/pose_capture.dart';
import 'package:sigmate/ui/pose_assessment_card.dart';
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
  PoseCapture? _capture;
  PoseCoach? _coach;
  CoachFrame? _frame;
  List<PosePoint> _pose = List.filled(17, const PosePoint.missing());
  Size _imageSize = const Size(480, 640);
  Uint8List? _videoImage;
  String? _source, _error;
  bool _starting = false, _running = false, _finishing = false;
  DateTime? _startedAt;
  final _clock = Stopwatch();
  Timer? _ticker;
  final _notes = TextEditingController();
  int _runGeneration = 0, _videoMs = 0;
  bool _experimentalViewTemplates = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _runGeneration++;
    _ticker?.cancel();
    _capture?.close();
    _notes.dispose();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.inactive ||
        state == AppLifecycleState.paused) {
      _pause();
    }
  }

  Future<void> _pause() async {
    _runGeneration++;
    final old = _capture;
    _capture = null;
    if (mounted) setState(() => _running = false);
    await old?.close();
  }

  void _onPose(List<PosePoint> pose, Size size, int timestamp) {
    if (!mounted || !_running || _coach == null) return;
    setState(() {
      _pose = pose;
      _imageSize = size;
      _frame = _coach!.update(pose, timestamp);
      _error = null;
    });
  }

  Future<void> _chooseVideo() async {
    try {
      final picked = await FilePicker.platform.pickFiles(type: FileType.video);
      if (!mounted || picked == null) return;
      setState(() => _source = picked.files.single.path);
    } catch (e) {
      if (mounted) setState(() => _error = '영상 선택 실패: $e');
    }
  }

  Future<void> _start() async {
    if (_starting || _running) return;
    setState(() {
      _starting = true;
      _error = null;
    });
    final generation = ++_runGeneration;
    try {
      if (_coach == null) {
        final exercise = widget.exercise == 'pushup'
            ? 'push_up'
            : widget.exercise;
        final json = await rootBundle.loadString('assets/coach/$exercise.json');
        final baseReference = CoachReference(
          jsonDecode(json) as Map<String, dynamic>,
        );
        final qualityJson = await rootBundle.loadString(
          'assets/quality/quality-bundle.json',
        );
        final quality = QualityRuntime(
          jsonDecode(qualityJson) as Map<String, dynamic>,
        );
        final references = <String, CoachReference>{};
        for (final view in QualityRuntime.views) {
          final text = await rootBundle.loadString(
            'assets/quality/reference-$exercise-$view.json',
          );
          references[view] = CoachReference(
            jsonDecode(text) as Map<String, dynamic>,
          );
        }
        _coach = PoseCoach(
          baseReference,
          counterMinRange: (quality.bundle['counter_min_range'] as num? ?? 18)
              .toDouble(),
          qualityAssessor: (poses) => quality.predict(poses, exercise),
          referenceSelector: (poses) {
            final prediction = quality.predict(poses, exercise);
            if ((prediction['view_confidence'] as num) < .60) return null;
            final candidate = references[prediction['view']];
            if (candidate == null) return null;
            if (_experimentalViewTemplates) return candidate;
            baseReference.cuePriority
              ..clear()
              ..addAll(candidate.cuePriority);
            return null;
          },
        );
        _startedAt = DateTime.now().toUtc();
        _clock.start();
      }
      final capture = PoseCapture();
      _capture = capture;
      _ticker ??= Timer.periodic(const Duration(seconds: 1), (_) {
        if (mounted) setState(() {});
      });
      if (!mounted || generation != _runGeneration) {
        await capture.close();
        return;
      }
      setState(() => _running = true);
      if (_source != null) {
        int ms = _videoMs;
        while (mounted && _running && generation == _runGeneration) {
          final data = await capture.videoFrame(_source!, ms);
          if (!mounted || generation != _runGeneration) break;
          if (data == null) {
            await _pause();
            break;
          }
          _videoImage = data.$3;
          _onPose(data.$1, data.$2, ms);
          ms += 100;
          _videoMs =
              ms; // 10 source frames/second, independent of decoder speed.
          await Future<void>.delayed(const Duration(milliseconds: 10));
        }
      } else {
        await capture.startCamera(
          (p, size, _) => _onPose(p, size, _clock.elapsedMilliseconds),
          (e) {
            if (mounted) setState(() => _error = '자세 분석 오류: $e');
          },
        );
        if (mounted) setState(() {});
      }
    } catch (e) {
      await _pause();
      if (mounted) setState(() => _error = '시작하지 못했습니다: $e');
    } finally {
      if (mounted) setState(() => _starting = false);
    }
  }

  Future<void> _finish() async {
    if (_startedAt == null || _finishing) return;
    setState(() => _finishing = true);
    await _pause();
    _ticker?.cancel();
    try {
      final reports = _coach?.repetitions ?? <Map<String, dynamic>>[];
      final root = await getApplicationDocumentsDirectory();
      final path =
          '${root.path}/sigmate-session-${DateTime.now().microsecondsSinceEpoch}.json';
      await File(path).writeAsString(
        jsonEncode({
          'schema_version': 1,
          'exercise': widget.exercise,
          'count': _coach?.counter.count ?? 0,
          'started_at': _startedAt!.toIso8601String(),
          'repetitions': reports,
          'source': _source == null ? 'camera' : 'video',
          'unfinished_repetition': 'not counted',
        }),
        flush: true,
      );
      final draft = SessionDraft(
        exercise: widget.exercise,
        startedAt: _startedAt!,
        endedAt: DateTime.now().toUtc(),
        repetitionCount: _coach?.counter.count ?? 0,
        notes: _notes.text,
        repetitionCountSource: 'rule_based',
        repSummaries: reports,
        summaryPath: path,
      );
      if (!mounted) return;
      await Navigator.of(context).push(
        MaterialPageRoute<void>(
          builder: (_) => SessionResultScreen(draft: draft),
        ),
      );
    } catch (e) {
      if (mounted) setState(() => _error = '요약 저장 실패: $e');
    } finally {
      if (mounted) setState(() => _finishing = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final capture = _capture?.camera;
    return Scaffold(
      appBar: SigmateAppBar(title: exerciseLabel(widget.exercise)),
      body: SafeArea(
        top: false,
        child: MobileFrame(
          child: ListView(
            padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
            children: [
              Text(
                formatDuration(_clock.elapsed),
                textAlign: TextAlign.center,
                style: Theme.of(context).textTheme.headlineSmall,
              ),
              const SizedBox(height: 8),
              ClipRRect(
                borderRadius: BorderRadius.circular(16),
                child: AspectRatio(
                  aspectRatio: _imageSize.width / _imageSize.height,
                  child: ColoredBox(
                    color: Colors.black,
                    child: Stack(
                      fit: StackFit.expand,
                      children: [
                        if (_videoImage != null)
                          Image.memory(
                            _videoImage!,
                            fit: BoxFit.contain,
                            gaplessPlayback: true,
                          )
                        else if (capture != null && capture.value.isInitialized)
                          CameraPreview(capture)
                        else
                          const Center(
                            child: Icon(
                              Icons.videocam_outlined,
                              color: Colors.white,
                              size: 48,
                            ),
                          ),
                        CustomPaint(
                          painter: PoseOverlayPainter(
                            _pose,
                            _frame?.joints ?? {},
                            _imageSize,
                          ),
                        ),
                        Positioned(
                          top: 8,
                          left: 8,
                          right: 8,
                          child: Container(
                            padding: const EdgeInsets.all(10),
                            decoration: BoxDecoration(
                              color: Colors.black.withValues(alpha: .72),
                              borderRadius: BorderRadius.circular(8),
                            ),
                            child: Text(
                              '반복 ${_frame?.count ?? 0}회\n${_frame?.cues.join("\n") ?? "전신이 보이도록 촬영하세요."}',
                              style: const TextStyle(
                                color: Colors.white,
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
              PoseAssessmentCard(frame: _frame),
              if (_error != null)
                Text(
                  _error!,
                  style: TextStyle(color: Theme.of(context).colorScheme.error),
                ),
              if (!_running)
                FilledButton(
                  onPressed: _starting ? null : _start,
                  child: Text(
                    _starting
                        ? '준비 중'
                        : _startedAt == null
                        ? '시작'
                        : '카메라 재개',
                  ),
                ),
              if (_running)
                OutlinedButton(onPressed: _pause, child: const Text('일시정지')),
              if (kDebugMode && _startedAt == null)
                CheckboxListTile(
                  value: _experimentalViewTemplates,
                  onChanged: _starting
                      ? null
                      : (value) => setState(
                          () => _experimentalViewTemplates = value ?? false,
                        ),
                  title: const Text('시점별 모범 실험'),
                  subtitle: const Text('기존 모범보다 오탐이 늘 수 있어 기본으로 사용하지 않습니다.'),
                ),
              if (kDebugMode && _startedAt == null)
                TextButton.icon(
                  onPressed: _starting ? null : _chooseVideo,
                  icon: const Icon(Icons.video_file),
                  label: Text(
                    _source == null
                        ? '영상 파일 테스트 (Android)'
                        : _source!.split('/').last,
                  ),
                ),
              if (_startedAt == null && _source != null)
                TextButton(
                  onPressed: () => setState(() => _source = null),
                  child: const Text('카메라 입력으로 변경'),
                ),
              TextField(
                controller: _notes,
                maxLength: 2000,
                decoration: const InputDecoration(labelText: '메모'),
              ),
              if (_startedAt != null)
                FilledButton(
                  onPressed: _finishing ? null : _finish,
                  child: Text(_finishing ? '저장 중' : '종료하고 회차별 결과 보기'),
                ),
            ],
          ),
        ),
      ),
    );
  }
}
