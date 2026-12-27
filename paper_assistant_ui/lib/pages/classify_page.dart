import 'package:flutter/material.dart';

import '../api_client.dart';
import '../ui_helpers.dart';

const String _exampleAbstract =
    'Deep learning is a class of machine learning which performs much better on '
    'unstructured data. Deep learning techniques are outperforming current machine '
    'learning techniques. It enables computational models to learn features '
    'progressively from data at multiple levels. This article comprises the '
    'evolution of deep learning, various approaches, architectures, methods, and '
    'applications.';

class ClassifyPage extends StatefulWidget {
  final ApiClient api;

  const ClassifyPage({super.key, required this.api});

  @override
  State<ClassifyPage> createState() => _ClassifyPageState();
}

class _ClassifyPageState extends State<ClassifyPage>
    with AutomaticKeepAliveClientMixin {
  final TextEditingController _text = TextEditingController();
  double _threshold = 0.5;
  bool _loading = false;
  String? _error;
  Map<String, dynamic>? _result;

  @override
  bool get wantKeepAlive => true;

  @override
  void dispose() {
    _text.dispose();
    super.dispose();
  }

  Future<void> _run() async {
    final text = _text.text.trim();
    if (text.length < 20) {
      setState(() => _error = 'Please paste an abstract (at least 20 characters).');
      return;
    }
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final data = await widget.api.classify(text, _threshold);
      if (!mounted) return;
      setState(() => _result = data);
    } on ApiException catch (e) {
      if (mounted) setState(() => _error = e.toString());
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  Widget _resultView() {
    final labels = (_result!['labels'] as List? ?? []).map((e) => '$e').toList();
    final top = asMapList(_result!['top_predictions']);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text('Predicted categories',
            style: Theme.of(context).textTheme.titleMedium),
        const SizedBox(height: 8),
        Wrap(
          spacing: 8,
          runSpacing: 8,
          children: labels.map((l) => Chip(label: Text(l))).toList(),
        ),
        const SizedBox(height: 16),
        Text('Top predictions', style: Theme.of(context).textTheme.titleMedium),
        const SizedBox(height: 8),
        ...top.map((m) {
          final p = (m['probability'] as num? ?? 0).toDouble();
          return Padding(
            padding: const EdgeInsets.symmetric(vertical: 4),
            child: Row(
              children: [
                Expanded(flex: 3, child: Text('${m['label']}')),
                Expanded(
                  flex: 5,
                  child: LinearProgressIndicator(value: p.clamp(0.0, 1.0).toDouble()),
                ),
                SizedBox(
                  width: 64,
                  child: Text('${(p * 100).toStringAsFixed(1)}%',
                      textAlign: TextAlign.right),
                ),
              ],
            ),
          );
        }),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    super.build(context);
    return PageBody(
      children: [
        const SectionTitle('Classify an abstract',
            'Predicts arXiv subject categories (multi-label) from a paper abstract.'),
        TextField(
          controller: _text,
          minLines: 6,
          maxLines: 12,
          decoration: const InputDecoration(
            border: OutlineInputBorder(),
            labelText: 'Paper abstract',
            alignLabelWithHint: true,
          ),
        ),
        const SizedBox(height: 8),
        Row(
          children: [
            const Text('Threshold'),
            Expanded(
              child: Slider(
                value: _threshold,
                min: 0.05,
                max: 0.95,
                divisions: 18,
                label: _threshold.toStringAsFixed(2),
                onChanged: (v) => setState(() => _threshold = v),
              ),
            ),
            SizedBox(width: 40, child: Text(_threshold.toStringAsFixed(2))),
          ],
        ),
        Wrap(
          spacing: 12,
          runSpacing: 8,
          children: [
            FilledButton.icon(
              onPressed: _loading ? null : _run,
              icon: const Icon(Icons.label_outline),
              label: const Text('Classify'),
            ),
            OutlinedButton(
              onPressed: _loading
                  ? null
                  : () => setState(() => _text.text = _exampleAbstract),
              child: const Text('Use example abstract'),
            ),
          ],
        ),
        BusyBar(_loading),
        if (_error != null) ErrorBanner(_error!),
        if (_result != null) _resultView(),
      ],
    );
  }
}
