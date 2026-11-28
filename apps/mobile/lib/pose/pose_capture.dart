import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/services.dart';
import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';
import 'package:path_provider/path_provider.dart';

import 'coach_engine.dart';

class PoseCapture {
  final detector = PoseDetector(
    options: PoseDetectorOptions(mode: PoseDetectionMode.stream),
  );
  CameraController? camera;
  bool _busy = false, _closed = false;
  Future<dynamic>? _inFlight;
  final _clock = Stopwatch();
  Future<void> startCamera(
    void Function(List<PosePoint>, Size, int) onPose,
    void Function(Object) onError,
  ) async {
    final cameras = await availableCameras();
    if (cameras.isEmpty) throw StateError('카메라를 찾을 수 없습니다.');
    final selected = cameras.firstWhere(
      (c) => c.lensDirection == CameraLensDirection.back,
      orElse: () => cameras.first,
    );
    final controller = CameraController(
      selected,
      ResolutionPreset.medium,
      enableAudio: false,
      imageFormatGroup: Platform.isAndroid
          ? ImageFormatGroup.nv21
          : ImageFormatGroup.bgra8888,
    );
    camera = controller;
    await controller.initialize();
    if (_closed) {
      await controller.dispose();
      return;
    }
    await controller.lockCaptureOrientation(DeviceOrientation.portraitUp);
    _clock.start();
    await controller.startImageStream((image) {
      if (_busy || _closed) return;
      _busy = true;
      _inFlight = () async {
        try {
          final rotation = InputImageRotationValue.fromRawValue(
            selected.sensorOrientation,
          );
          if (rotation == null) throw StateError('지원하지 않는 카메라 회전입니다.');
          var format = InputImageFormatValue.fromRawValue(image.format.raw);
          Uint8List bytes;
          if (Platform.isAndroid && image.planes.length == 3) {
            bytes = packNv21(
              image.width,
              image.height,
              image.planes
                  .map(
                    (p) =>
                        YuvPlane(p.bytes, p.bytesPerRow, p.bytesPerPixel ?? 1),
                  )
                  .toList(),
            );
            format = InputImageFormat.nv21;
          } else if (image.planes.length == 1 &&
              ((Platform.isAndroid && format == InputImageFormat.nv21) ||
                  (Platform.isIOS && format == InputImageFormat.bgra8888))) {
            bytes = image.planes.first.bytes;
          } else {
            throw StateError('카메라 NV21/BGRA 프레임 형식을 사용할 수 없습니다.');
          }
          final input = InputImage.fromBytes(
            bytes: bytes,
            metadata: InputImageMetadata(
              size: Size(image.width.toDouble(), image.height.toDouble()),
              rotation: rotation,
              format: format!,
              bytesPerRow: image.planes.first.bytesPerRow,
            ),
          );
          final poses = await detector.processImage(input);
          final rotated =
              Platform.isAndroid &&
              (rotation == InputImageRotation.rotation90deg ||
                  rotation == InputImageRotation.rotation270deg);
          final size = Size(
            rotated ? image.height.toDouble() : image.width.toDouble(),
            rotated ? image.width.toDouble() : image.height.toDouble(),
          );
          if (!_closed) {
            onPose(_convert(poses), size, _clock.elapsedMilliseconds);
          }
        } catch (e) {
          if (!_closed) onError(e);
        } finally {
          _busy = false;
        }
      }();
    });
  }

  List<PosePoint> _convert(List<Pose> poses) {
    return List.generate(17, (i) {
      if (poses.isEmpty) return const PosePoint.missing();
      final point =
          poses.first.landmarks[PoseLandmarkType.values[coachMpIndices[i]]];
      return point == null || point.likelihood < .45
          ? const PosePoint.missing()
          : PosePoint(point.x, point.y);
    });
  }

  Future<(List<PosePoint>, Size, Uint8List)?> videoFrame(String path, int ms) {
    final operation = _readVideoFrame(path, ms);
    _inFlight = operation;
    return operation;
  }

  Future<(List<PosePoint>, Size, Uint8List)?> _readVideoFrame(
    String path,
    int ms,
  ) async {
    if (!Platform.isAndroid) {
      throw UnsupportedError('영상 파일 디버그는 Android에서 지원합니다.');
    }
    final frame = await const MethodChannel('sigmate/video_frames')
        .invokeMapMethod<String, dynamic>('frame', {'path': path, 'ms': ms});
    if (frame == null) return null;
    final bytes = frame['bytes'] as Uint8List;
    final dir = await getTemporaryDirectory();
    final file = File('${dir.path}/sigmate-debug-frame.jpg');
    await file.writeAsBytes(bytes, flush: true);
    final poses = await detector.processImage(
      InputImage.fromFilePath(file.path),
    );
    return (
      _convert(poses),
      Size(
        (frame['width'] as num).toDouble(),
        (frame['height'] as num).toDouble(),
      ),
      bytes,
    );
  }

  Future<void> close() async {
    if (_closed) return;
    _closed = true;
    final controller = camera;
    if (controller != null && controller.value.isStreamingImages) {
      await controller.stopImageStream();
    }
    await _inFlight;
    await detector.close();
    await controller?.dispose();
  }
}

class YuvPlane {
  const YuvPlane(this.bytes, this.rowStride, this.pixelStride);
  final Uint8List bytes;
  final int rowStride, pixelStride;
}

Uint8List packNv21(int width, int height, List<YuvPlane> planes) {
  if (planes.length != 3 || width.isOdd || height.isOdd) {
    throw ArgumentError('NV21 requires even image dimensions and Y/U/V planes');
  }
  final out = Uint8List(width * height * 3 ~/ 2);
  var offset = 0;
  for (var row = 0; row < height; row++) {
    for (var col = 0; col < width; col++) {
      out[offset++] = planes[0]
          .bytes[row * planes[0].rowStride + col * planes[0].pixelStride];
    }
  }
  for (var row = 0; row < height ~/ 2; row++) {
    for (var col = 0; col < width ~/ 2; col++) {
      out[offset++] = planes[2]
          .bytes[row * planes[2].rowStride + col * planes[2].pixelStride];
      out[offset++] = planes[1]
          .bytes[row * planes[1].rowStride + col * planes[1].pixelStride];
    }
  }
  return out;
}
