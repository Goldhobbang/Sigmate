import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:permission_handler/permission_handler.dart';
import 'package:sigmate/features/workout_session/exercise_analyzer.dart';
import 'package:sigmate/features/workout_session/mediapipe_pose_analyzer.dart';
import 'package:sigmate/ui/pose_overlay.dart';

class CameraPreviewPanel extends StatefulWidget {
  const CameraPreviewPanel({
    super.key,
    this.exercise,
    this.counting = true,
    this.onAnalysis,
  });

  /// When set on Android/iOS, frames are sent to MediaPipe Pose Landmarker.
  final String? exercise;
  final bool counting;
  final ValueChanged<ExerciseAnalysis>? onAnalysis;

  @override
  State<CameraPreviewPanel> createState() => _CameraPreviewPanelState();
}

class _CameraPreviewPanelState extends State<CameraPreviewPanel>
    with WidgetsBindingObserver {
  CameraController? _controller;
  MediaPipePoseAnalyzer? _analyzer;
  StreamController<CameraImage>? _frames;
  StreamSubscription<ExerciseAnalysis>? _analysisSubscription;
  PoseSnapshot? _pose;
  bool _loading = true;
  String? _error;
  String? _analysisStatus;
  bool _processingFrame = false;
  Future<void> _lifecycleTask = Future<void>.value();

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    unawaited(_initializeCamera());
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _lifecycleTask = _lifecycleTask.then((_) => _releaseCamera());
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.inactive ||
        state == AppLifecycleState.paused) {
      _lifecycleTask = _lifecycleTask.then((_) => _releaseCamera());
    } else if (state == AppLifecycleState.resumed) {
      _lifecycleTask = _lifecycleTask.then((_) => _initializeCamera());
    }
  }

  Future<void> _releaseCamera() async {
    final controller = _controller;
    _controller = null;
    if (controller != null && controller.value.isStreamingImages) {
      try {
        await controller.stopImageStream();
      } catch (error) {
        debugPrint('Camera stopImageStream failed: $error');
      }
    }
    await _stopAnalysis();
    _processingFrame = false;
    await _disposeController(controller);
    if (mounted) {
      setState(() {
        _pose = null;
        _loading = true;
        _error = null;
      });
    }
  }

  Future<void> _initializeCamera() async {
    if (!mounted) {
      return;
    }
    setState(() {
      _loading = true;
      _error = null;
    });

    CameraController? controller;
    try {
      if (!await _ensureCameraPermission()) {
        return;
      }

      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        if (mounted) {
          setState(() {
            _loading = false;
            _error = '사용할 수 있는 카메라를 찾지 못했습니다. 카메라가 있는 기기에서 다시 시도해 주세요.';
          });
        }
        return;
      }

      var selectedCamera = cameras.first;
      for (final camera in cameras) {
        if (camera.lensDirection == CameraLensDirection.back) {
          selectedCamera = camera;
          break;
        }
      }

      controller = CameraController(
        selectedCamera,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: kIsWeb
            ? null
            : defaultTargetPlatform == TargetPlatform.android
            ? ImageFormatGroup.nv21
            : ImageFormatGroup.bgra8888,
      );
      _controller = controller;
      await controller.initialize();
      if (!mounted) {
        await controller.dispose();
        return;
      }
      await _startAnalysis(controller);
      setState(() => _loading = false);
    } on CameraException catch (error) {
      await _disposeController(controller);
      if (!mounted) {
        return;
      }
      debugPrint(
        'Camera initialization failed (${error.code}): ${error.description}',
      );
      _controller = null;
      setState(() {
        _loading = false;
        _error = _cameraErrorMessage(error);
      });
    } catch (error) {
      await _disposeController(controller);
      if (!mounted) {
        return;
      }
      debugPrint('Camera initialization failed: $error');
      _controller = null;
      setState(() {
        _loading = false;
        _error = '카메라를 시작하지 못했습니다. 권한과 기기 상태를 확인한 뒤 다시 시도해 주세요.';
      });
    }
  }

  Future<bool> _ensureCameraPermission() async {
    if (kIsWeb ||
        (defaultTargetPlatform != TargetPlatform.android &&
            defaultTargetPlatform != TargetPlatform.iOS)) {
      return true;
    }

    var status = await Permission.camera.status;
    if (!status.isGranted) {
      status = await Permission.camera.request();
    }
    if (status.isGranted) {
      return true;
    }
    if (!mounted) {
      return false;
    }

    setState(() {
      _loading = false;
      _error = status.isPermanentlyDenied
          ? '카메라 권한이 꺼져 있습니다. 설정에서 Sigmate의 카메라 권한을 켜 주세요.'
          : '카메라 권한이 필요합니다. 권한을 허용한 뒤 다시 시도해 주세요.';
    });
    return false;
  }

  Future<void> _disposeController(CameraController? controller) async {
    try {
      await controller?.dispose();
    } catch (error) {
      debugPrint('Camera dispose failed: $error');
    }
  }

  Future<bool> _deviceSupportsPoseAnalysis() async {
    if (!MediaPipePoseAnalyzer.isSupported) {
      return false;
    }
    if (defaultTargetPlatform != TargetPlatform.android) {
      return true;
    }
    try {
      final supported = await const MethodChannel(
        'app.sigmate/device',
      ).invokeMethod<bool>('supportsPoseAnalysis');
      return supported ?? false;
    } catch (error) {
      debugPrint('Pose ABI check failed: $error');
      return false;
    }
  }

  Future<void> _startAnalysis(CameraController controller) async {
    await _stopAnalysis();
    _processingFrame = false;
    final exercise = widget.exercise;
    if (exercise == null || !await _deviceSupportsPoseAnalysis()) {
      if (mounted && exercise != null) {
        setState(() {
          _analysisStatus =
              '이 에뮬레이터에서는 포즈 분석을 사용할 수 없어 미리보기만 표시합니다.';
        });
      }
      return;
    }
    final analyzer = MediaPipePoseAnalyzer();
    _analyzer = analyzer;
    await analyzer.initialize();
    if (!analyzer.isReady) {
      debugPrint('Pose analyzer unavailable: ${analyzer.initializationError}');
      await _stopAnalysis();
      if (mounted) {
        setState(() {
          _analysisStatus = '이 기기에서는 포즈 분석을 사용할 수 없어 미리보기만 표시합니다.';
        });
      }
      return;
    }
    final frames = StreamController<CameraImage>();
    _frames = frames;
    _analysisSubscription = analyzer
        .analyze(
          exercise: exercise,
          cameraFrames: frames.stream,
          sensorOrientation: controller.description.sensorOrientation,
          isCounting: () => widget.counting,
        )
        .listen((analysis) {
          _processingFrame = false;
          widget.onAnalysis?.call(analysis);
          if (!mounted) {
            return;
          }
          setState(() {
            _pose = analysis.pose;
            _analysisStatus = analysis.feedback;
          });
        }, onError: (Object error) {
          _processingFrame = false;
          debugPrint('Pose analysis failed: $error');
        });
    await controller.startImageStream((image) {
      if (_processingFrame || frames.isClosed) {
        return;
      }
      _processingFrame = true;
      frames.add(image);
    });
  }

  Future<void> _stopAnalysis() async {
    _processingFrame = false;
    await _analysisSubscription?.cancel();
    _analysisSubscription = null;
    await _frames?.close();
    _frames = null;
    await _analyzer?.dispose();
    _analyzer = null;
  }

  String _cameraErrorMessage(CameraException error) {
    final code = error.code.toLowerCase();
    if (code.contains('denied') || code.contains('permission')) {
      return '카메라 권한이 필요합니다. Android 설정 > 앱 > Sigmate > 권한에서 카메라 접근을 허용한 뒤 다시 시도해 주세요.';
    }
    return '카메라에 접근할 수 없습니다. 다른 앱이 카메라를 사용 중인지 확인한 뒤 다시 시도해 주세요.';
  }

  @override
  Widget build(BuildContext context) {
    final controller = _controller;
    return ClipRRect(
      borderRadius: BorderRadius.circular(18),
      child: SizedBox(
        width: double.infinity,
        height: 260,
        child: ColoredBox(
          color: Colors.black,
          child: _loading
              ? const Center(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      CircularProgressIndicator(),
                      SizedBox(height: 12),
                      Text(
                        '카메라를 준비하고 있습니다.',
                        style: TextStyle(color: Colors.white),
                      ),
                    ],
                  ),
                )
              : _error != null
              ? Padding(
                  padding: const EdgeInsets.all(20),
                  child: Column(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      const Icon(
                        Icons.videocam_off_outlined,
                        color: Colors.white,
                        size: 32,
                      ),
                      const SizedBox(height: 12),
                      Text(
                        _error!,
                        style: const TextStyle(color: Colors.white),
                        textAlign: TextAlign.center,
                      ),
                      const SizedBox(height: 12),
                      OutlinedButton(
                        onPressed: _initializeCamera,
                        child: const Text('다시 시도'),
                      ),
                      if (_error!.contains('설정에서'))
                        TextButton(
                          onPressed: openAppSettings,
                          child: const Text('설정 열기'),
                        ),
                    ],
                  ),
                )
              : controller != null && controller.value.isInitialized
              ? Stack(
                  fit: StackFit.expand,
                  children: [
                    Center(
                      child: CameraPreview(
                        controller,
                        child: _pose != null
                            ? CustomPaint(
                                painter: PoseOverlayPainter(
                                  pose: _pose,
                                  mirror:
                                      controller.description.lensDirection ==
                                      CameraLensDirection.front,
                                ),
                              )
                            : null,
                      ),
                    ),
                    if (_analysisStatus != null)
                      Align(
                        alignment: Alignment.bottomCenter,
                        child: Container(
                          width: double.infinity,
                          color: Colors.black54,
                          padding: const EdgeInsets.all(8),
                          child: Text(
                            _analysisStatus!,
                            style: const TextStyle(color: Colors.white),
                            textAlign: TextAlign.center,
                          ),
                        ),
                      ),
                  ],
                )
              : const Center(
                  child: Text(
                    '카메라 미리보기를 사용할 수 없습니다.',
                    style: TextStyle(color: Colors.white),
                  ),
                ),
        ),
      ),
    );
  }
}
