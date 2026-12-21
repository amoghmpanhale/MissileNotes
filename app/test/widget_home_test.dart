import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:missilenotes/home_screen.dart';
import 'package:missilenotes/main.dart';
import 'package:missilenotes/scan_outcome.dart';

void main() {
  testWidgets('home screen offers camera and library', (tester) async {
    await tester.pumpWidget(const MissileNotesApp());

    expect(find.text('Take photo'), findsOneWidget);
    expect(find.text('Choose from library'), findsOneWidget);
  });

  testWidgets('marker toggle defaults to Marker', (tester) async {
    await tester.pumpWidget(const MissileNotesApp());

    expect(find.byType(SegmentedButton<bool>), findsOneWidget);
    expect(find.text('Marker'), findsOneWidget);
    expect(find.text('No marker'), findsOneWidget);
    expect(find.textContaining('stick it on a page corner'), findsOneWidget);
  });

  testWidgets('selecting No marker changes the description', (tester) async {
    await tester.pumpWidget(const MissileNotesApp());

    await tester.tap(find.text('No marker'));
    await tester.pumpAndSettle();

    expect(find.textContaining('flat and upright'), findsOneWidget);
    expect(find.textContaining('stick it on a page corner'), findsNothing);
  });

  testWidgets('default mode scans with useMarker true', (tester) async {
    bool? seen;
    await tester.pumpWidget(
      MaterialApp(
        home: HomeScreen(
          pickPhoto: (_) async => Uint8List.fromList([1, 2, 3]),
          scanPhoto: (bytes, {required useMarker}) async {
            seen = useMarker;
            return ScanOutcome.failure('x');
          },
        ),
      ),
    );

    await tester.tap(find.text('Choose from library'));
    await tester.pumpAndSettle();

    expect(seen, isTrue);
  });

  testWidgets('no-marker mode scans with useMarker false', (tester) async {
    bool? seen;
    await tester.pumpWidget(
      MaterialApp(
        home: HomeScreen(
          pickPhoto: (_) async => Uint8List.fromList([1, 2, 3]),
          scanPhoto: (bytes, {required useMarker}) async {
            seen = useMarker;
            return ScanOutcome.failure('x');
          },
        ),
      ),
    );

    await tester.tap(find.text('No marker'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Choose from library'));
    await tester.pumpAndSettle();

    expect(seen, isFalse);
  });
}
