import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:path_provider/path_provider.dart';
import 'package:share_plus/share_plus.dart';

import 'quad_editor.dart';
import 'scan_outcome.dart';

/// Re-flatten [originalJpeg] from [quad], which is 8 doubles (TL, TR, BR, BL
/// as x/y pairs) in the photo's pixel coordinates, applying a counter-clockwise
/// [rotation].  Returns a fresh [ScanOutcome].
typedef RescanCallback = Future<ScanOutcome> Function(
  Uint8List originalJpeg,
  List<double> quad,
  int rotation,
);

class ResultScreen extends StatefulWidget {
  const ResultScreen({
    super.key,
    required this.outcome,
    this.onRetry,
    this.onRescan,
  });

  final ScanOutcome outcome;

  /// Called by "Try again".  When absent the screen simply pops.
  final VoidCallback? onRetry;

  /// Re-flattens the original photo from a caller-supplied quad.  When absent
  /// the corner editing and rotate controls are hidden.
  final RescanCallback? onRescan;

  @override
  State<ResultScreen> createState() => _ResultScreenState();
}

class _ResultScreenState extends State<ResultScreen> {
  late ScanOutcome _outcome = widget.outcome;
  bool _showOriginal = false;
  bool _busy = false;
  bool _manualEdit = false;

  bool get _canShowOriginal =>
      _outcome.originalJpeg != null && _outcome.quad != null;

  bool get _canRescan =>
      widget.onRescan != null && _outcome.originalJpeg != null;

  void _retry() {
    final onRetry = widget.onRetry;
    if (onRetry != null) {
      onRetry();
    } else {
      Navigator.of(context).maybePop();
    }
  }

  Future<void> _share() async {
    final bytes = _outcome.scanPng;
    if (bytes == null) {
      return;
    }
    try {
      final directory = await getTemporaryDirectory();
      final file = File(
        '${directory.path}/missilenotes-'
        '${DateTime.now().millisecondsSinceEpoch}.png',
      );
      await file.writeAsBytes(bytes, flush: true);
      await SharePlus.instance.share(
        ShareParams(
          files: [XFile(file.path, mimeType: 'image/png')],
          subject: 'MissileNotes scan',
        ),
      );
    } catch (error) {
      if (!mounted) {
        return;
      }
      _showSnack('Could not share the scan: $error');
    }
  }

  /// Re-flatten the photo from [quad] and [rotation], swapping in the result.
  ///
  /// On failure the edits stay on screen and the reason is surfaced in a
  /// SnackBar; on success the screen switches to the new scan.
  Future<void> _rescanWith(List<double> quad, int rotation) async {
    final onRescan = widget.onRescan;
    final jpeg = _outcome.originalJpeg;
    if (onRescan == null || jpeg == null || _busy) {
      return;
    }
    setState(() => _busy = true);
    try {
      final result = await onRescan(jpeg, quad, rotation);
      if (!mounted) {
        return;
      }
      if (result.ok) {
        setState(() {
          _outcome = result;
          _busy = false;
          _showOriginal = false;
          _manualEdit = false;
        });
      } else {
        setState(() => _busy = false);
        _showSnack(result.reason);
      }
    } catch (error) {
      if (!mounted) {
        return;
      }
      setState(() => _busy = false);
      _showSnack('$error');
    }
  }

  void _rotate() {
    final quad = _outcome.quad;
    if (quad == null) {
      return;
    }
    _rescanWith(List<double>.of(quad), (_outcome.rotation + 270) % 360);
  }

  void _showSnack(String message) {
    ScaffoldMessenger.of(context)
        .showSnackBar(SnackBar(content: Text(message)));
  }

  /// A quad inset 10% from each edge, for a page with no detected corners.
  List<double> _insetQuad() {
    final width = _outcome.originalWidth.toDouble();
    final height = _outcome.originalHeight.toDouble();
    final dx = width * 0.1;
    final dy = height * 0.1;
    return [dx, dy, width - dx, dy, width - dx, height - dy, dx, height - dy];
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: Text(_outcome.ok ? 'Scan' : 'Scan failed')),
      body: SafeArea(
        child: _outcome.ok ? _buildSuccess(context) : _buildFailure(context),
      ),
    );
  }

  Widget _buildSuccess(BuildContext context) {
    final outcome = _outcome;
    final textTheme = Theme.of(context).textTheme;
    final editing = _showOriginal && _canRescan;
    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(20, 12, 20, 0),
          child: Row(
            children: [
              Icon(Icons.check_circle, color: Colors.green.shade600),
              const SizedBox(width: 8),
              Expanded(
                child: Text(
                  outcome.confidence > 0
                      ? 'Page found · ${(outcome.confidence * 100).round()}% '
                            'confidence'
                      : 'Page found',
                  style: textTheme.bodyMedium,
                ),
              ),
            ],
          ),
        ),
        Expanded(
          child: Padding(
            padding: const EdgeInsets.all(20),
            child: Container(
              clipBehavior: Clip.antiAlias,
              decoration: BoxDecoration(
                color: Colors.white,
                borderRadius: BorderRadius.circular(12),
                border: Border.all(color: Theme.of(context).dividerColor),
              ),
              child: editing
                  ? _buildEditor(outcome)
                  : _showOriginal
                  ? _DebugOverlay(outcome: outcome)
                  : Image.memory(
                      outcome.scanPng!,
                      fit: BoxFit.contain,
                      gaplessPlayback: true,
                    ),
            ),
          ),
        ),
        Padding(
          padding: const EdgeInsets.fromLTRB(20, 0, 20, 20),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              SizedBox(
                width: double.infinity,
                child: FilledButton.icon(
                  onPressed: _share,
                  icon: const Icon(Icons.ios_share),
                  label: const Text('Share'),
                ),
              ),
              Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  if (_canShowOriginal)
                    TextButton.icon(
                      onPressed: () =>
                          setState(() => _showOriginal = !_showOriginal),
                      icon: Icon(
                        _showOriginal
                            ? Icons.description
                            : Icons.photo_outlined,
                      ),
                      label: Text(
                        _showOriginal ? 'Show scan' : 'Show original',
                      ),
                    ),
                  if (_canRescan && outcome.quad != null)
                    IconButton(
                      key: const Key('rotate-button'),
                      tooltip: 'Rotate 90°',
                      onPressed: _busy ? null : _rotate,
                      icon: const Icon(Icons.rotate_right),
                    ),
                ],
              ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _buildEditor(ScanOutcome outcome) {
    return QuadEditor(
      imageBytes: outcome.originalJpeg!,
      imageSize: Size(
        outcome.originalWidth.toDouble(),
        outcome.originalHeight.toDouble(),
      ),
      initialQuad: outcome.quad!,
      busy: _busy,
      onApply: (quad) => _rescanWith(quad, outcome.rotation),
    );
  }

  Widget _buildFailure(BuildContext context) {
    if (_manualEdit && _canRescan) {
      return _buildFailureEditor();
    }
    final textTheme = Theme.of(context).textTheme;
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(32),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(
              Icons.find_in_page_outlined,
              size: 56,
              color: Theme.of(context).colorScheme.primary,
            ),
            const SizedBox(height: 16),
            Text(
              "Couldn't find the page",
              style: textTheme.titleLarge,
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: 8),
            Text(
              _outcome.reason,
              style: textTheme.bodyMedium,
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: 24),
            Wrap(
              spacing: 12,
              runSpacing: 8,
              alignment: WrapAlignment.center,
              children: [
                FilledButton.icon(
                  onPressed: _retry,
                  icon: const Icon(Icons.refresh),
                  label: const Text('Try again'),
                ),
                if (_canRescan)
                  OutlinedButton.icon(
                    key: const Key('set-corners-manually'),
                    onPressed: _busy
                        ? null
                        : () => setState(() => _manualEdit = true),
                    icon: const Icon(Icons.crop_free),
                    label: const Text('Set corners manually'),
                  ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildFailureEditor() {
    return Column(
      children: [
        Expanded(
          child: Padding(
            padding: const EdgeInsets.all(20),
            child: Container(
              clipBehavior: Clip.antiAlias,
              decoration: BoxDecoration(
                color: Colors.white,
                borderRadius: BorderRadius.circular(12),
                border: Border.all(color: Theme.of(context).dividerColor),
              ),
              child: QuadEditor(
                imageBytes: _outcome.originalJpeg!,
                imageSize: Size(
                  _outcome.originalWidth.toDouble(),
                  _outcome.originalHeight.toDouble(),
                ),
                initialQuad: _insetQuad(),
                busy: _busy,
                showApplyWhenClean: true,
                onApply: (quad) => _rescanWith(quad, _outcome.rotation),
              ),
            ),
          ),
        ),
      ],
    );
  }
}

class _DebugOverlay extends StatelessWidget {
  const _DebugOverlay({required this.outcome});

  final ScanOutcome outcome;

  @override
  Widget build(BuildContext context) {
    final jpeg = outcome.originalJpeg!;
    final quad = outcome.quad!;
    final imageSize = Size(
      outcome.originalWidth.toDouble(),
      outcome.originalHeight.toDouble(),
    );

    return LayoutBuilder(
      builder: (context, constraints) {
        final fitted = applyBoxFit(
          BoxFit.contain,
          imageSize,
          constraints.biggest,
        );
        final destination = Alignment.center.inscribe(
          fitted.destination,
          Offset.zero & constraints.biggest,
        );
        return Stack(
          fit: StackFit.expand,
          children: [
            Image.memory(jpeg, fit: BoxFit.contain, gaplessPlayback: true),
            Positioned.fromRect(
              rect: destination,
              child: CustomPaint(
                key: const Key('debug-quad'),
                painter: _PageQuadPainter(quad: quad, imageSize: imageSize),
              ),
            ),
          ],
        );
      },
    );
  }
}

class _PageQuadPainter extends CustomPainter {
  const _PageQuadPainter({required this.quad, required this.imageSize});

  final List<double> quad;
  final Size imageSize;

  @override
  void paint(Canvas canvas, Size size) {
    if (quad.length < 8) {
      return;
    }
    final points = [
      for (var i = 0; i < 8; i += 2)
        Offset(
          quad[i] / imageSize.width * size.width,
          quad[i + 1] / imageSize.height * size.height,
        ),
    ];
    final stroke = Paint()
      ..color = Colors.redAccent
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3;
    canvas.drawPath(Path()..addPolygon(points, true), stroke);
    for (final point in points) {
      canvas.drawCircle(point, 6, Paint()..color = Colors.redAccent);
    }
  }

  @override
  bool shouldRepaint(_PageQuadPainter oldDelegate) =>
      oldDelegate.quad != quad || oldDelegate.imageSize != imageSize;
}
