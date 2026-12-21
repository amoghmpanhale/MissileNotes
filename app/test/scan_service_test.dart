import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:missilenotes/pipeline/pipeline.dart';
import 'package:missilenotes/pipeline/types.dart';
import 'package:missilenotes/scan_service.dart';
import 'package:opencv_dart/opencv.dart' as cv;

void main() {
  test('outcomeFromResult flattens the quad and passes the jpeg through', () {
    final scanMat = cv.Mat.zeros(2, 3, cv.MatType.CV_8UC1);
    final jpeg = Uint8List.fromList([1, 2, 3, 4]);
    final result = ScanResult(
      ok: true,
      reason: 'manual quad',
      scan: scanMat,
      flatRgb: null,
      quad: const [Pt(1, 2), Pt(3, 4), Pt(5, 6), Pt(7, 8)],
      rotation: 270,
      confidence: 1.0,
      timings: const {'warp': 1.0, 'binarize': 2.0},
    );
    try {
      final outcome = outcomeFromResult(result, jpeg, 100, 200);
      expect(outcome.ok, isTrue);
      expect(outcome.reason, 'manual quad');
      expect(outcome.quad, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
      expect(outcome.rotation, 270);
      expect(outcome.confidence, 1.0);
      expect(outcome.originalJpeg, same(jpeg));
      expect(outcome.originalWidth, 100);
      expect(outcome.originalHeight, 200);
      expect(outcome.scanPng, isNotNull);
      expect(outcome.timings, const {'warp': 1.0, 'binarize': 2.0});
    } finally {
      scanMat.dispose();
    }
  });

  test('outcomeFromResult carries a failed result with no scan', () {
    final jpeg = Uint8List.fromList([9]);
    final result = ScanResult(
      ok: false,
      reason: 'quad is not convex',
      scan: null,
      flatRgb: null,
      quad: null,
      rotation: 0,
      confidence: 0.0,
      timings: const {},
    );
    final outcome = outcomeFromResult(result, jpeg, 0, 0);
    expect(outcome.ok, isFalse);
    expect(outcome.reason, 'quad is not convex');
    expect(outcome.scanPng, isNull);
    expect(outcome.quad, isNull);
    expect(outcome.originalJpeg, same(jpeg));
  });
}
