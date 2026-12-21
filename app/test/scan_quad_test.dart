import 'package:flutter_test/flutter_test.dart';
import 'package:missilenotes/pipeline/pipeline.dart';
import 'package:missilenotes/pipeline/types.dart';
import 'package:opencv_dart/opencv.dart' as cv;

import 'fixture_utils.dart';

void main() {
  test('Dart and Python agree on manual_quad_1', () {
    final fixture = Fixture.loadManualQuad().single;
    final photo = readRgb(fixture.photo);
    final result = scanQuad(
      photo,
      fixture.inputQuad,
      rotation: fixture.inputRotation,
    );
    try {
      expect(result.ok, isTrue, reason: result.reason);
      expect(result.reason, 'manual quad');
      expect(result.rotation, fixture.rotation);
      expect(result.confidence, 1.0);
      expect(result.mask, isNull);
      expect(result.timings.keys, containsAll(['warp', 'binarize']));
      expect(result.timings.keys, isNot(contains('predict')));
      expect(result.quad, isNotNull);

      expect(
        worstCornerDistance(result.quad!, fixture.quad!),
        lessThanOrEqualTo(0.01 * quadDiagonal(fixture.quad!)),
      );
      expect(
        binaryAgreement(result.scan!, fixture.expectedScan!),
        greaterThanOrEqualTo(0.98),
      );
    } finally {
      photo.dispose();
      result.scan?.dispose();
      result.flatRgb?.dispose();
      result.mask?.dispose();
    }
  });

  test('scanQuad rejects a bow-tie, a tiny, and a far-outside quad', () {
    final image = cv.Mat.zeros(400, 300, cv.MatType.CV_8UC3);
    try {
      final bowtie = [
        const Pt(0, 0),
        const Pt(299, 0),
        const Pt(150, 40),
        const Pt(150, 399),
      ];
      final tiny = [
        const Pt(10, 10),
        const Pt(14, 10),
        const Pt(14, 14),
        const Pt(10, 14),
      ];
      final outside = [
        const Pt(-80, -80),
        const Pt(380, -80),
        const Pt(380, 480),
        const Pt(-80, 480),
      ];

      for (final quad in [bowtie, tiny, outside]) {
        final result = scanQuad(image, quad);
        expect(result.ok, isFalse, reason: result.reason);
        expect(result.reason, isNotEmpty);
        expect(result.scan, isNull);
        expect(result.flatRgb, isNull);
        expect(result.quad, isNull);
      }
    } finally {
      image.dispose();
    }
  });

  test('scanQuad rotation must be a multiple of 90', () {
    final image = cv.Mat.zeros(10, 10, cv.MatType.CV_8UC3);
    try {
      expect(
        () => scanQuad(image, const [
          Pt(0, 0),
          Pt(9, 0),
          Pt(9, 9),
          Pt(0, 9),
        ], rotation: 45),
        throwsArgumentError,
      );
    } finally {
      image.dispose();
    }
  });

  test('scanQuad needs exactly four corners', () {
    final image = cv.Mat.zeros(10, 10, cv.MatType.CV_8UC3);
    try {
      expect(
        () => scanQuad(image, const [Pt(0, 0), Pt(9, 0), Pt(9, 9)]),
        throwsArgumentError,
      );
    } finally {
      image.dispose();
    }
  });
}
