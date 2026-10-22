import 'package:opencv_dart/opencv.dart' as cv;

import 'enhance.dart';
import 'geometry.dart';
import 'marker.dart';
import 'segmenter.dart';
import 'types.dart';

/// Outcome of [scan] and [scanQuad].
///
/// [scan] is the binarized page (0 = ink, 255 = paper), [flatRgb] the upright
/// warped colour image, and [quad] is TL/TR/BR/BL in the original photo's
/// coordinates.  [rotation] is the CCW angle applied to make the page upright.
/// [timings] holds milliseconds per stage that actually ran.
class ScanResult {
  const ScanResult({
    required this.ok,
    required this.reason,
    required this.scan,
    required this.flatRgb,
    required this.quad,
    required this.rotation,
    required this.confidence,
    required this.timings,
    this.mask,
  });

  final bool ok;
  final String reason;
  final cv.Mat? scan;
  final cv.Mat? flatRgb;
  final List<Pt>? quad;
  final int rotation;
  final double confidence;
  final Map<String, double> timings;

  /// Thresholded page mask in the original photo frame; used for overlays.
  final cv.Mat? mask;
}

/// Scan one RGB photo.  Never throws for a bad photo.
///
/// Missing markers, pages the model cannot find, and unusable geometry return
/// `ok=false` with a human-readable reason.  Only programmer errors (wrong
/// Mat type/shape) throw.
///
/// [rotation] (CCW degrees, a multiple of 90) skips marker detection and uses
/// that rotation instead, so geometry runs without a marker.  It exists for
/// marker-free photos, whose orientation the caller already knows.  The
/// default keeps the marker required.
Future<ScanResult> scan(
  cv.Mat imageRgb,
  Segmenter segmenter, {
  double threshold = 0.5,
  bool binarizeOutput = true,
  int? rotation,
}) async {
  _validate(imageRgb);
  final timings = <String, double>{};

  Marker? uprightMarker;
  int appliedRotation;
  if (rotation == null) {
    final markerTimer = Stopwatch()..start();
    final gray = cv.cvtColor(imageRgb, cv.COLOR_RGB2GRAY);
    final marker = detectMarker(gray);
    gray.dispose();
    timings['marker'] = _elapsedMs(markerTimer);

    if (marker == null) {
      return ScanResult(
        ok: false,
        reason: 'no ArUco marker found',
        scan: null,
        flatRgb: null,
        quad: null,
        rotation: 0,
        confidence: 0.0,
        timings: timings,
      );
    }

    appliedRotation = uprightRotation(marker);
    uprightMarker = Marker(
      rotatePoints(
        marker.corners,
        appliedRotation.toDouble(),
        imageRgb.cols,
        imageRgb.rows,
      ),
      marker.id,
    );
  } else {
    if (rotation % 90 != 0) {
      throw ArgumentError('rotation must be a multiple of 90, got $rotation');
    }
    appliedRotation = rotation % 360;
    uprightMarker = null;
  }

  final upright = rotateImage(imageRgb, appliedRotation.toDouble());
  final uprightGray = cv.cvtColor(upright, cv.COLOR_RGB2GRAY);

  // The horizontal model expects the page turned 90 degrees clockwise from
  // upright; -90 is a clockwise quarter turn in rotateImage's CCW convention.
  final modelImage = rotateImage(upright, -90);

  final predictTimer = Stopwatch()..start();
  final probModel = await segmenter.predict(modelImage);
  timings['predict'] = _elapsedMs(predictTimer);
  if (probModel.width != modelImage.cols ||
      probModel.height != modelImage.rows) {
    throw ArgumentError(
      'segmenter.predict must return an HxW map matching its input; '
      'got ${probModel.height}x${probModel.width} for '
      '${modelImage.rows}x${modelImage.cols}',
    );
  }

  // Undo the clockwise turn: one CCW quarter turn returns to upright.
  final probUpright = probModel.rot90Ccw();
  final maskUpright = _threshold(probUpright, threshold);

  final geometryTimer = Stopwatch()..start();
  final quadResult = pageQuad(maskUpright, uprightMarker, uprightGray);
  timings['geometry'] = _elapsedMs(geometryTimer);

  // Keep a mask overlay in the frame of the photo the caller passed in.
  final maskOriginal = rotateImage(maskUpright, -appliedRotation.toDouble());

  if (quadResult.quad == null) {
    maskUpright.dispose();
    uprightGray.dispose();
    modelImage.dispose();
    upright.dispose();
    return ScanResult(
      ok: false,
      reason: quadResult.reason,
      scan: null,
      flatRgb: null,
      quad: null,
      rotation: appliedRotation,
      confidence: quadResult.confidence,
      timings: timings,
      mask: maskOriginal,
    );
  }

  final quadOriginal = rotatePoints(
    quadResult.quad!,
    -appliedRotation.toDouble(),
    upright.cols,
    upright.rows,
  );

  final (flatRgb, scanImage) = _warpAndBinarize(
    upright,
    quadResult.quad!,
    timings,
    binarizeOutput: binarizeOutput,
  );

  maskUpright.dispose();
  uprightGray.dispose();
  modelImage.dispose();
  upright.dispose();

  return ScanResult(
    ok: true,
    reason: quadResult.reason,
    scan: scanImage,
    flatRgb: flatRgb,
    quad: quadOriginal,
    rotation: appliedRotation,
    confidence: quadResult.confidence,
    timings: timings,
    mask: maskOriginal,
  );
}

/// Flatten a page from a caller-supplied quad, skipping detection.
///
/// This is the manual half of [scan]: it flattens the page described by [quad]
/// in the original photo's pixel coordinates without a segmenter or marker.
/// [quad] is four points in any order; [rotation] is the CCW multiple of 90
/// that makes the page upright, the same value [ScanResult.rotation] carries.
/// It exists so callers can flatten a quad the user dragged in an editor and
/// re-scan it after a re-orientation.
///
/// Never throws for a bad quad: a non-convex, too-small, or far-outside quad
/// returns `ok=false` with a human-readable reason.  Only programmer errors
/// (wrong Mat type/shape or [rotation]) throw.  On success [ScanResult.quad] is
/// the ordered quad mapped back into the original photo's coordinates, so it
/// round-trips through [scan].
ScanResult scanQuad(
  cv.Mat imageRgb,
  List<Pt> quad, {
  int rotation = 0,
  bool binarizeOutput = true,
}) {
  _validate(imageRgb);
  if (quad.length != 4) {
    throw ArgumentError('quad must be 4 points, got ${quad.length}');
  }
  if (rotation % 90 != 0) {
    throw ArgumentError('rotation must be a multiple of 90, got $rotation');
  }
  rotation %= 360;

  final timings = <String, double>{};
  final upright = rotateImage(imageRgb, rotation.toDouble());
  try {
    final uprightQuad = orderCorners(
      rotatePoints(quad, rotation.toDouble(), imageRgb.cols, imageRgb.rows),
    );

    final reason = _quadProblem(uprightQuad, upright.rows, upright.cols);
    if (reason != null) {
      return ScanResult(
        ok: false,
        reason: reason,
        scan: null,
        flatRgb: null,
        quad: null,
        rotation: rotation,
        confidence: 0.0,
        timings: timings,
      );
    }

    final (flatRgb, scanImage) = _warpAndBinarize(
      upright,
      uprightQuad,
      timings,
      binarizeOutput: binarizeOutput,
    );
    final quadOriginal = rotatePoints(
      uprightQuad,
      -rotation.toDouble(),
      upright.cols,
      upright.rows,
    );

    return ScanResult(
      ok: true,
      reason: 'manual quad',
      scan: scanImage,
      flatRgb: flatRgb,
      quad: quadOriginal,
      rotation: rotation,
      confidence: 1.0,
      timings: timings,
    );
  } finally {
    upright.dispose();
  }
}

/// Warp an ordered upright quad flat and optionally binarize it.
///
/// Shared by [scan] and [scanQuad] so detected and manual quads go through
/// exactly the same warp and threshold.  [timings] is updated in place.
(cv.Mat, cv.Mat?) _warpAndBinarize(
  cv.Mat upright,
  List<Pt> quad,
  Map<String, double> timings, {
  bool binarizeOutput = true,
}) {
  final warpTimer = Stopwatch()..start();
  final flatRgb = warp(upright, quad);
  timings['warp'] = _elapsedMs(warpTimer);

  cv.Mat? scanImage;
  if (binarizeOutput) {
    final binarizeTimer = Stopwatch()..start();
    final flatGray = cv.cvtColor(flatRgb, cv.COLOR_RGB2GRAY);
    scanImage = binarize(flatGray);
    flatGray.dispose();
    timings['binarize'] = _elapsedMs(binarizeTimer);
  }

  return (flatRgb, scanImage);
}

/// Reason an ordered quad cannot be flattened, or null if it can.
///
/// [height]/[width] are the image the quad lives in.  A quad is unusable when
/// it is not convex, covers under 1% of the image, or has a corner more than
/// one pixel outside the image bounds.
String? _quadProblem(List<Pt> quad, int height, int width) {
  final points = cv.VecPoint2f.generate(
    4,
    (i) => cv.Point2f(quad[i].x, quad[i].y),
  );
  try {
    if (!cv.isContourConvex2f(points)) return 'quad is not convex';
    final area = cv.contourArea2f(points).abs();
    if (area < 0.01 * height * width) {
      return 'quad area ${area.toStringAsFixed(0)}px is under 1% of the image';
    }
  } finally {
    points.dispose();
  }

  const tolerance = 1.0;
  for (final point in quad) {
    if (point.x < -tolerance ||
        point.x > width - 1 + tolerance ||
        point.y < -tolerance ||
        point.y > height - 1 + tolerance) {
      return 'quad extends more than 1px outside the image';
    }
  }
  return null;
}

cv.Mat _threshold(ProbMap prob, double threshold) {
  final mask = cv.Mat.zeros(prob.height, prob.width, cv.MatType.CV_8UC1);
  final data = mask.data;
  for (var i = 0; i < prob.data.length; i++) {
    if (prob.data[i] > threshold) data[i] = 1;
  }
  return mask;
}

void _validate(cv.Mat image) {
  if (image.isEmpty) {
    throw ArgumentError('imageRgb must be non-empty');
  }
  if (image.channels != 3 || image.type.value != cv.MatType.CV_8UC3.value) {
    throw ArgumentError(
      'imageRgb must be HxWx3 uint8 RGB, got '
      '${image.rows}x${image.cols} channels=${image.channels} '
      'type=${image.type.value}',
    );
  }
}

double _elapsedMs(Stopwatch timer) {
  timer.stop();
  return timer.elapsedMicroseconds / 1000.0;
}
