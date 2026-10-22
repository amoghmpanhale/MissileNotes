import 'dart:typed_data';

import 'package:flutter/material.dart';

/// Drag the four page corners of the original photo and re-flatten it.
///
/// The photo is laid out with [BoxFit.contain], exactly like the debug overlay
/// in `result_screen.dart`, and the quad is kept in the photo's pixel
/// coordinates (TL, TR, BR, BL as x/y pairs).  Applying is delegated to
/// [onApply]; the widget stays mounted — keeping the user's edits — until the
/// parent removes it, which it does once a re-scan succeeds.
class QuadEditor extends StatefulWidget {
  const QuadEditor({
    super.key,
    required this.imageBytes,
    required this.imageSize,
    required this.initialQuad,
    required this.onApply,
    this.busy = false,
    this.showApplyWhenClean = false,
  });

  /// The photo the quad lives in.
  final Uint8List imageBytes;

  /// The photo's pixel dimensions.
  final Size imageSize;

  /// The quad Apply/Reset compare against and that Reset restores.
  final List<double> initialQuad;

  /// Called with the edited quad when Apply is tapped.
  final ValueChanged<List<double>> onApply;

  /// True while the parent is re-scanning: disables the controls.
  final bool busy;

  /// Keep Apply visible even when the quad still equals [initialQuad].  Used
  /// when there is no automatic quad to compare against (the failure screen).
  final bool showApplyWhenClean;

  @override
  State<QuadEditor> createState() => _QuadEditorState();
}

class _QuadEditorState extends State<QuadEditor> {
  static const double _handleSize = 44;
  static const double _dotSize = 12;

  late List<double> _quad = List<double>.of(widget.initialQuad);

  bool get _dirty => !_sameList(_quad, widget.initialQuad);

  void _drag(int corner, Offset delta, Size size) {
    if (widget.busy) {
      return;
    }
    final width = widget.imageSize.width;
    final height = widget.imageSize.height;
    final dx = delta.dx / size.width * width;
    final dy = delta.dy / size.height * height;
    setState(() {
      _quad[corner * 2] = (_quad[corner * 2] + dx).clamp(0.0, width).toDouble();
      _quad[corner * 2 + 1] = (_quad[corner * 2 + 1] + dy)
          .clamp(0.0, height)
          .toDouble();
    });
  }

  void _reset() {
    setState(() => _quad = List<double>.of(widget.initialQuad));
  }

  void _apply() => widget.onApply(List<double>.of(_quad));

  @override
  Widget build(BuildContext context) {
    return Column(
      children: [
        Expanded(
          child: LayoutBuilder(
            builder: (context, constraints) {
              final fitted = applyBoxFit(
                BoxFit.contain,
                widget.imageSize,
                constraints.biggest,
              );
              final destination = Alignment.center.inscribe(
                fitted.destination,
                Offset.zero & constraints.biggest,
              );
              return Stack(
                fit: StackFit.expand,
                children: [
                  Image.memory(
                    widget.imageBytes,
                    fit: BoxFit.contain,
                    gaplessPlayback: true,
                  ),
                  Positioned.fromRect(
                    rect: destination,
                    child: _buildHandles(destination.size),
                  ),
                ],
              );
            },
          ),
        ),
        _buildControls(),
      ],
    );
  }

  Widget _buildHandles(Size size) {
    final points = [
      for (var i = 0; i < 4; i++)
        Offset(
          _quad[i * 2] / widget.imageSize.width * size.width,
          _quad[i * 2 + 1] / widget.imageSize.height * size.height,
        ),
    ];
    return Stack(
      clipBehavior: Clip.none,
      children: [
        Positioned.fill(child: CustomPaint(painter: _QuadPainter(points))),
        for (var i = 0; i < 4; i++)
          Positioned(
            left: points[i].dx - _handleSize / 2,
            top: points[i].dy - _handleSize / 2,
            width: _handleSize,
            height: _handleSize,
            child: GestureDetector(
              key: Key('quad-handle-$i'),
              behavior: HitTestBehavior.opaque,
              onPanUpdate: (details) => _drag(i, details.delta, size),
              child: Center(
                child: Container(
                  width: _dotSize,
                  height: _dotSize,
                  decoration: BoxDecoration(
                    color: Colors.redAccent,
                    shape: BoxShape.circle,
                    border: Border.all(color: Colors.white, width: 2),
                  ),
                ),
              ),
            ),
          ),
      ],
    );
  }

  Widget _buildControls() {
    if (!_dirty && !widget.showApplyWhenClean) {
      return const SizedBox.shrink();
    }
    return Padding(
      padding: const EdgeInsets.only(top: 8),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          if (_dirty)
            TextButton(
              key: const Key('quad-reset'),
              onPressed: widget.busy ? null : _reset,
              child: const Text('Reset'),
            ),
          if (_dirty) const SizedBox(width: 8),
          FilledButton(
            key: const Key('quad-apply'),
            onPressed: widget.busy ? null : _apply,
            child: widget.busy
                ? const SizedBox(
                    width: 18,
                    height: 18,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  )
                : const Text('Apply'),
          ),
        ],
      ),
    );
  }
}

class _QuadPainter extends CustomPainter {
  const _QuadPainter(this.points);

  final List<Offset> points;

  @override
  void paint(Canvas canvas, Size size) {
    final stroke = Paint()
      ..color = Colors.redAccent
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3;
    canvas.drawPath(Path()..addPolygon(points, true), stroke);
  }

  @override
  bool shouldRepaint(_QuadPainter oldDelegate) =>
      !_sameList(oldDelegate.points, points);
}

bool _sameList<T>(List<T> a, List<T> b) {
  if (a.length != b.length) {
    return false;
  }
  for (var i = 0; i < a.length; i++) {
    if (a[i] != b[i]) {
      return false;
    }
  }
  return true;
}
