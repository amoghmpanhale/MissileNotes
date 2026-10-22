import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:missilenotes/result_screen.dart';
import 'package:missilenotes/scan_outcome.dart';

Uint8List _png(int width, int height) =>
    Uint8List.fromList(img.encodePng(img.Image(width: width, height: height)));

Uint8List _jpeg(int width, int height) =>
    Uint8List.fromList(img.encodeJpg(img.Image(width: width, height: height)));

const List<double> _quad = [10, 10, 90, 10, 90, 90, 10, 90];

ScanOutcome _success({
  List<double> quad = _quad,
  int rotation = 0,
  int width = 100,
  int height = 100,
}) => ScanOutcome(
  ok: true,
  reason: 'page found',
  scanPng: _png(8, 8),
  originalJpeg: _jpeg(width, height),
  originalWidth: width,
  originalHeight: height,
  quad: quad,
  rotation: rotation,
  confidence: 0.9,
);

/// Pin the surface so the drag maths in [QuadEditor] is deterministic.
void _fixSurface(WidgetTester tester) {
  tester.view.physicalSize = const Size(800, 1200);
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.resetPhysicalSize);
  addTearDown(tester.view.resetDevicePixelRatio);
}

void main() {
  testWidgets('success shows the scan, share, and a debug toggle', (
    tester,
  ) async {
    final outcome = ScanOutcome(
      ok: true,
      reason: 'page found',
      scanPng: _png(8, 8),
      originalJpeg: _jpeg(8, 8),
      originalWidth: 8,
      originalHeight: 8,
      quad: const [0, 0, 8, 0, 8, 8, 0, 8],
      confidence: 0.93,
    );

    await tester.pumpWidget(MaterialApp(home: ResultScreen(outcome: outcome)));
    await tester.pumpAndSettle();

    expect(find.text('Share'), findsOneWidget);
    expect(find.text('Show original'), findsOneWidget);
    expect(find.byType(Image), findsOneWidget);

    await tester.tap(find.text('Show original'));
    await tester.pumpAndSettle();

    expect(find.text('Show scan'), findsOneWidget);
    expect(find.byKey(const Key('debug-quad')), findsOneWidget);
  });

  testWidgets('failure shows the reason and a retry action', (tester) async {
    const outcome = ScanOutcome(ok: false, reason: 'no ArUco marker found');

    await tester.pumpWidget(
      const MaterialApp(home: ResultScreen(outcome: outcome)),
    );

    expect(find.text('no ArUco marker found'), findsOneWidget);
    expect(find.text('Try again'), findsOneWidget);
    expect(find.text('Share'), findsNothing);
  });

  testWidgets('dragging a handle changes the quad Apply sends', (tester) async {
    _fixSurface(tester);
    final outcome = _success();
    List<double>? applied;

    await tester.pumpWidget(
      MaterialApp(
        home: ResultScreen(
          outcome: outcome,
          onRescan: (jpeg, quad, rotation) async {
            applied = quad;
            return _success(quad: quad, rotation: rotation);
          },
        ),
      ),
    );
    await tester.pumpAndSettle();

    await tester.tap(find.text('Show original'));
    await tester.pumpAndSettle();

    await tester.drag(
      find.byKey(const Key('quad-handle-0')),
      const Offset(60, 40),
    );
    await tester.pumpAndSettle();

    await tester.tap(find.byKey(const Key('quad-apply')));
    await tester.pumpAndSettle();

    expect(applied, isNotNull);
    expect(applied![0], greaterThan(outcome.quad![0]));
    expect(applied![1], greaterThan(outcome.quad![1]));
  });

  testWidgets('Reset restores the original quad and hides the controls', (
    tester,
  ) async {
    _fixSurface(tester);
    final outcome = _success();

    await tester.pumpWidget(
      MaterialApp(
        home: ResultScreen(
          outcome: outcome,
          onRescan: (jpeg, quad, rotation) async => _success(),
        ),
      ),
    );
    await tester.pumpAndSettle();

    await tester.tap(find.text('Show original'));
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('quad-apply')), findsNothing);

    await tester.drag(
      find.byKey(const Key('quad-handle-0')),
      const Offset(60, 40),
    );
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('quad-apply')), findsOneWidget);
    expect(find.byKey(const Key('quad-reset')), findsOneWidget);

    await tester.tap(find.byKey(const Key('quad-reset')));
    await tester.pumpAndSettle();

    expect(find.byKey(const Key('quad-apply')), findsNothing);
    expect(find.byKey(const Key('quad-reset')), findsNothing);
  });

  testWidgets('Rotate re-scans with the unchanged quad and rotation - 90', (
    tester,
  ) async {
    _fixSurface(tester);
    final outcome = _success(rotation: 90);
    List<double>? applied;
    int? appliedRotation;

    await tester.pumpWidget(
      MaterialApp(
        home: ResultScreen(
          outcome: outcome,
          onRescan: (jpeg, quad, rotation) async {
            applied = quad;
            appliedRotation = rotation;
            return _success(rotation: rotation);
          },
        ),
      ),
    );
    await tester.pumpAndSettle();

    await tester.tap(find.byKey(const Key('rotate-button')));
    await tester.pumpAndSettle();

    expect(appliedRotation, 0);
    expect(applied, equals(outcome.quad));
  });

  testWidgets('failure lets you set corners manually from a 10% inset', (
    tester,
  ) async {
    _fixSurface(tester);
    final outcome = ScanOutcome(
      ok: false,
      reason: 'no ArUco marker found',
      originalJpeg: _jpeg(100, 100),
      originalWidth: 100,
      originalHeight: 100,
    );
    List<double>? applied;

    await tester.pumpWidget(
      MaterialApp(
        home: ResultScreen(
          outcome: outcome,
          onRescan: (jpeg, quad, rotation) async {
            applied = quad;
            return _success();
          },
        ),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.text('Set corners manually'), findsOneWidget);
    await tester.tap(find.byKey(const Key('set-corners-manually')));
    await tester.pumpAndSettle();

    await tester.tap(find.byKey(const Key('quad-apply')));
    await tester.pumpAndSettle();

    const expected = [10.0, 10.0, 90.0, 10.0, 90.0, 90.0, 10.0, 90.0];
    expect(applied, isNotNull);
    for (var i = 0; i < expected.length; i++) {
      expect(applied![i], closeTo(expected[i], 1));
    }
    expect(find.text('Share'), findsOneWidget);
  });

  testWidgets('a rejected rescan shows a SnackBar and keeps the editor', (
    tester,
  ) async {
    _fixSurface(tester);
    final outcome = _success();

    await tester.pumpWidget(
      MaterialApp(
        home: ResultScreen(
          outcome: outcome,
          onRescan: (jpeg, quad, rotation) async =>
              ScanOutcome.failure('the corners cross over'),
        ),
      ),
    );
    await tester.pumpAndSettle();

    await tester.tap(find.text('Show original'));
    await tester.pumpAndSettle();

    await tester.drag(
      find.byKey(const Key('quad-handle-0')),
      const Offset(60, 40),
    );
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('quad-apply')));
    await tester.pumpAndSettle();

    expect(find.text('the corners cross over'), findsOneWidget);
    expect(find.byKey(const Key('quad-handle-0')), findsOneWidget);
    expect(find.byKey(const Key('quad-apply')), findsOneWidget);
  });

  testWidgets('without onRescan the success edit controls are hidden', (
    tester,
  ) async {
    _fixSurface(tester);
    final success = _success();

    await tester.pumpWidget(MaterialApp(home: ResultScreen(outcome: success)));
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('rotate-button')), findsNothing);

    await tester.tap(find.text('Show original'));
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('quad-handle-0')), findsNothing);
    expect(find.byKey(const Key('debug-quad')), findsOneWidget);
  });

  testWidgets('without onRescan the failure screen offers no manual corners', (
    tester,
  ) async {
    _fixSurface(tester);
    final failure = ScanOutcome(
      ok: false,
      reason: 'no page',
      originalJpeg: _jpeg(100, 100),
      originalWidth: 100,
      originalHeight: 100,
    );

    await tester.pumpWidget(MaterialApp(home: ResultScreen(outcome: failure)));
    await tester.pumpAndSettle();
    expect(find.text('Set corners manually'), findsNothing);
    expect(find.text('Try again'), findsOneWidget);
  });
}
