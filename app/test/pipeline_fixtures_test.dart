import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:missilenotes/pipeline/geometry.dart';
import 'package:missilenotes/pipeline/pipeline.dart';
import 'package:missilenotes/pipeline/types.dart';
import 'package:opencv_dart/opencv.dart' as cv;

import 'fixture_utils.dart';

void main() {
  final fixtures = Fixture.loadAll();

  test('fixture set is complete', () {
    expect(fixtures, hasLength(6));
    expect([for (final f in fixtures) f.index], [1, 2, 3, 4, 5, 6]);
  });

  test('binarizeOutput=false keeps the colour warp only', () async {
    final fixture = fixtures.first;
    final photo = readRgb(fixture.photo);
    final result = await scan(
      photo,
      FixtureSegmenter(readProb(fixture.probModel!)),
      binarizeOutput: false,
    );
    try {
      expect(result.ok, isTrue);
      expect(result.flatRgb, isNotNull);
      expect(result.scan, isNull);
      expect(result.timings.keys, isNot(contains('binarize')));
    } finally {
      photo.dispose();
      result.flatRgb?.dispose();
      result.mask?.dispose();
    }
  });

  for (final fixture in fixtures) {
    test('Dart and Python agree on ${fixture.name}', () async {
      final photo = readRgb(fixture.photo);
      final segmenter = fixture.probModel == null
          ? ExplodingSegmenter()
          : FixtureSegmenter(readProb(fixture.probModel!));

      final result = await scan(photo, segmenter);
      try {
        expect(result.ok, fixture.ok, reason: 'Dart: ${result.reason}');
        expect(result.rotation, fixture.rotation);

        if (!fixture.ok) {
          expect(result.scan, isNull);
          expect(result.quad, isNull);
          // Same failure class: both sides name the missing marker.
          expect(result.reason.toLowerCase(), contains('marker'));
          expect(result.timings.keys.toSet(), {'marker'});
          return;
        }

        expect(result.scan, isNotNull);
        expect(result.flatRgb, isNotNull);
        expect(result.quad, isNotNull);
        expect(
          result.timings.keys,
          containsAll(['marker', 'predict', 'geometry', 'warp', 'binarize']),
        );

        final actualQuad = orderCorners(result.quad!);
        final expectedQuad = orderCorners(fixture.quad!);
        final diagonal = Pt.distance(expectedQuad[0], expectedQuad[2]);
        var worst = 0.0;
        for (var i = 0; i < 4; i++) {
          worst = math.max(worst, Pt.distance(actualQuad[i], expectedQuad[i]));
        }
        expect(
          worst,
          lessThanOrEqualTo(0.01 * diagonal),
          reason:
              'worst corner ${worst.toStringAsFixed(2)} px '
              'vs diagonal ${diagonal.toStringAsFixed(2)} px',
        );

        final expectedScan = readGray(fixture.expectedScan!);
        try {
          final expectedShape = fixture.scanShape!;
          var actual = result.scan!;
          cv.Mat? resized;
          if (actual.rows != expectedShape[0] ||
              actual.cols != expectedShape[1]) {
            resized = cv.resize(actual, (
              expectedShape[1],
              expectedShape[0],
            ), interpolation: cv.INTER_NEAREST);
            actual = resized;
          }
          try {
            expect(actual.rows, expectedScan.rows);
            expect(actual.cols, expectedScan.cols);
            final a = actual.data;
            final b = expectedScan.data;
            var same = 0;
            for (var i = 0; i < a.length; i++) {
              if (a[i] == b[i]) same++;
            }
            final agreement = same / a.length;
            expect(
              agreement,
              greaterThanOrEqualTo(0.98),
              reason:
                  'binary scan agreement '
                  '${(agreement * 100).toStringAsFixed(2)}%',
            );
          } finally {
            resized?.dispose();
          }
        } finally {
          expectedScan.dispose();
        }
      } finally {
        photo.dispose();
        result.scan?.dispose();
        result.flatRgb?.dispose();
        result.mask?.dispose();
      }
    });
  }

  for (final fixture in Fixture.loadNomarker()) {
    test('Dart and Python agree on ${fixture.name} without a marker', () async {
      final photo = readRgb(fixture.photo);
      final result = await scan(
        photo,
        FixtureSegmenter(readProb(fixture.probModel!)),
        rotation: fixture.scanRotation,
      );
      try {
        expect(result.ok, fixture.ok, reason: 'Dart: ${result.reason}');
        expect(result.rotation, fixture.rotation);
        // A caller-supplied rotation skips detection entirely.
        expect(result.timings.keys, isNot(contains('marker')));
        expect(
          result.timings.keys,
          containsAll(['predict', 'geometry', 'warp', 'binarize']),
        );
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
  }

  for (final fixture in Fixture.loadAll().where((fixture) => fixture.ok)) {
    test('scanQuad round-trips ${fixture.name} through scan', () async {
      final photo = readRgb(fixture.photo);
      final reference = await scan(
        photo,
        FixtureSegmenter(readProb(fixture.probModel!)),
      );
      try {
        expect(reference.ok, isTrue, reason: reference.reason);
        final again = scanQuad(
          photo,
          reference.quad!,
          rotation: reference.rotation,
        );
        try {
          expect(again.ok, isTrue, reason: again.reason);
          expect(
            matAgreement(again.scan!, reference.scan!),
            greaterThanOrEqualTo(0.995),
          );
        } finally {
          again.scan?.dispose();
          again.flatRgb?.dispose();
          again.mask?.dispose();
        }
      } finally {
        photo.dispose();
        reference.scan?.dispose();
        reference.flatRgb?.dispose();
        reference.mask?.dispose();
      }
    });
  }

  test('scan with a given rotation has no marker timing', () async {
    final fixture = Fixture.loadAll().first;
    final photo = readRgb(fixture.photo);
    final result = await scan(
      photo,
      FixtureSegmenter(readProb(fixture.probModel!)),
      rotation: fixture.rotation,
    );
    try {
      expect(result.ok, isTrue, reason: result.reason);
      expect(result.timings.keys, isNot(contains('marker')));
    } finally {
      photo.dispose();
      result.scan?.dispose();
      result.flatRgb?.dispose();
      result.mask?.dispose();
    }
  });

  test('scan with a non-quarter-turn rotation throws', () async {
    final photo = cv.Mat.zeros(10, 10, cv.MatType.CV_8UC3);
    try {
      await expectLater(
        scan(photo, ExplodingSegmenter(), rotation: 45),
        throwsArgumentError,
      );
    } finally {
      photo.dispose();
    }
  });
}
