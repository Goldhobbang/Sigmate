import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:sigmate/pose/pose_capture.dart';

void main() {
  test('YUV row padding and chroma pixel stride become packed NV21 V/U', () {
    final result = packNv21(4, 2, [
      YuvPlane(
        Uint8List.fromList([1, 2, 3, 4, 99, 99, 5, 6, 7, 8, 99, 99]),
        6,
        1,
      ),
      YuvPlane(Uint8List.fromList([10, 99, 11, 99]), 4, 2),
      YuvPlane(Uint8List.fromList([20, 99, 21, 99]), 4, 2),
    ]);
    expect(result, [1, 2, 3, 4, 5, 6, 7, 8, 20, 10, 21, 11]);
  });
}
