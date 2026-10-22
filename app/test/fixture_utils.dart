import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:missilenotes/pipeline/geometry.dart';
import 'package:missilenotes/pipeline/segmenter.dart';
import 'package:missilenotes/pipeline/types.dart';
import 'package:opencv_dart/opencv.dart' as cv;

final Directory fixtureDir = Directory('test/fixtures');

class Fixture {
  Fixture(this.payload, [String? name]) : _name = name;

  final Map<String, dynamic> payload;
  final String? _name;

  int get index => payload['index'] as int;
  String get name => _name ?? 'fixture_$index';

  File get photo => File('${fixtureDir.path}/${payload['photo']}');
  File? get probModel {
    final name = payload['prob_model'] as String?;
    return name == null ? null : File('${fixtureDir.path}/$name');
  }

  File? get expectedScan {
    final name = payload['expected_scan'] as String?;
    return name == null ? null : File('${fixtureDir.path}/$name');
  }

  bool get ok => payload['ok'] as bool;
  String get reason => payload['reason'] as String;
  int get rotation => payload['rotation'] as int;
  double get confidence => (payload['confidence'] as num).toDouble();
  List<Pt>? get quad {
    final raw = payload['quad'] as List<dynamic>?;
    if (raw == null) return null;
    return [
      for (final point in raw)
        Pt(
          ((point as List<dynamic>)[0] as num).toDouble(),
          (point[1] as num).toDouble(),
        ),
    ];
  }

  List<int>? get scanShape => (payload['scan_shape'] as List<dynamic>?)
      ?.map((value) => value as int)
      .toList();

  /// Which exporter group wrote the fixture: `nomarker` or `manual_quad`.
  String? get mode => payload['mode'] as String?;

  /// Rotation the `nomarker` group passed to [scan].
  int? get scanRotation => payload['scan_rotation'] as int?;

  /// Rotation the `manual_quad` group passed to `scanQuad`.
  int get inputRotation => payload['input_rotation'] as int;

  /// The caller-supplied quad the `manual_quad` group flattened.
  List<Pt> get inputQuad {
    final raw = payload['input_quad'] as List<dynamic>;
    return [
      for (final point in raw)
        Pt(
          ((point as List<dynamic>)[0] as num).toDouble(),
          (point[1] as num).toDouble(),
        ),
    ];
  }

  /// The marker-based `fixture_*` set, in index order.
  static List<Fixture> loadAll() => _load(RegExp(r'fixture_\d+\.json$'));

  /// The marker-free rotation-scan set.
  static List<Fixture> loadNomarker() => _load(RegExp(r'nomarker_\d+\.json$'));

  /// The user-supplied-quad set.
  static List<Fixture> loadManualQuad() =>
      _load(RegExp(r'manual_quad_\d+\.json$'));

  static List<Fixture> _load(RegExp pattern) {
    final files =
        fixtureDir
            .listSync()
            .whereType<File>()
            .where((file) => pattern.hasMatch(file.path))
            .toList()
          ..sort((a, b) => a.path.compareTo(b.path));
    return [
      for (final file in files)
        Fixture(
          jsonDecode(file.readAsStringSync()) as Map<String, dynamic>,
          file.uri.pathSegments.last.replaceAll('.json', ''),
        ),
    ];
  }
}

/// Worst-matched-corner distance after ordering both quads TL/TR/BR/BL.
double worstCornerDistance(List<Pt> actual, List<Pt> expected) {
  final a = orderCorners(actual);
  final e = orderCorners(expected);
  var worst = 0.0;
  for (var i = 0; i < 4; i++) {
    worst = math.max(worst, Pt.distance(a[i], e[i]));
  }
  return worst;
}

/// Length of the ordered quad's TL-to-BR diagonal.
double quadDiagonal(List<Pt> quad) {
  final ordered = orderCorners(quad);
  return Pt.distance(ordered[0], ordered[2]);
}

/// Fraction of identical pixels between [actual] and the expected scan PNG.
///
/// [actual] is resized to the expected shape with nearest-neighbour when the
/// warp sizes differ.
double binaryAgreement(cv.Mat actual, File expectedFile) {
  final expected = readGray(expectedFile);
  try {
    return matAgreement(actual, expected);
  } finally {
    expected.dispose();
  }
}

/// Fraction of identical pixels between two binarized scans.
///
/// [actual] is resized to [expected]'s shape with nearest-neighbour when the
/// warp sizes differ.
double matAgreement(cv.Mat actual, cv.Mat expected) {
  cv.Mat? resized;
  var used = actual;
  try {
    if (actual.rows != expected.rows || actual.cols != expected.cols) {
      resized = cv.resize(actual, (
        expected.cols,
        expected.rows,
      ), interpolation: cv.INTER_NEAREST);
      used = resized;
    }
    final a = used.data;
    final b = expected.data;
    var same = 0;
    for (var i = 0; i < a.length; i++) {
      if (a[i] == b[i]) same++;
    }
    return same / a.length;
  } finally {
    resized?.dispose();
  }
}

/// Decode a PNG as RGB, regardless of how it was encoded.
cv.Mat readRgb(File file) {
  final bgr = cv.imdecode(file.readAsBytesSync(), cv.IMREAD_COLOR);
  try {
    return cv.cvtColor(bgr, cv.COLOR_BGR2RGB);
  } finally {
    bgr.dispose();
  }
}

cv.Mat readGray(File file) {
  return cv.imdecode(file.readAsBytesSync(), cv.IMREAD_GRAYSCALE);
}

ProbMap readProb(File file) {
  final gray = readGray(file);
  try {
    final data = Float32List(gray.rows * gray.cols);
    final pixels = gray.data;
    for (var i = 0; i < pixels.length; i++) {
      data[i] = pixels[i] / 255.0;
    }
    return ProbMap(gray.cols, gray.rows, data);
  } finally {
    gray.dispose();
  }
}

/// Returns the saved Python probability map for the model-frame image.
class FixtureSegmenter implements Segmenter {
  FixtureSegmenter(this.map);

  final ProbMap map;

  @override
  Future<ProbMap> predict(cv.Mat imageRgb) async {
    if (imageRgb.rows != map.height || imageRgb.cols != map.width) {
      throw StateError(
        'fixture map is ${map.height}x${map.width}, '
        'pipeline asked for ${imageRgb.rows}x${imageRgb.cols}',
      );
    }
    return ProbMap(map.width, map.height, Float32List.fromList(map.data));
  }
}

class ExplodingSegmenter implements Segmenter {
  @override
  Future<ProbMap> predict(cv.Mat imageRgb) {
    throw StateError('segmenter must not run without a marker');
  }
}
