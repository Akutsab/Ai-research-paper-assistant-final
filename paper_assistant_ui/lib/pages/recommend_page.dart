import 'package:flutter/material.dart';

import '../api_client.dart';
import '../ui_helpers.dart';

class RecommendPage extends StatefulWidget {
  final ApiClient api;

  const RecommendPage({super.key, required this.api});

  @override
  State<RecommendPage> createState() => _RecommendPageState();
}

class _RecommendPageState extends State<RecommendPage>
    with AutomaticKeepAliveClientMixin {
  final TextEditingController _query = TextEditingController();
  int _k = 5;
  bool _loading = false;
  String? _error;
  List<Map<String, dynamic>>? _items;

  @override
  bool get wantKeepAlive => true;

  @override
  void dispose() {
    _query.dispose();
    super.dispose();
  }

  Future<void> _run() async {
    final q = _query.text.trim();
    if (q.length < 3) {
      setState(() => _error = 'Please type a paper title or abstract.');
      return;
    }
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final data = await widget.api.recommend(q, _k);
      if (!mounted) return;
      setState(() => _items = asMapList(data['recommendations']));
    } on ApiException catch (e) {
      if (mounted) setState(() => _error = e.toString());
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    super.build(context);
    return PageBody(
      children: [
        const SectionTitle('Recommend similar papers',
            'Finds the most similar papers in the arXiv corpus using sentence embeddings.'),
        TextField(
          controller: _query,
          minLines: 2,
          maxLines: 6,
          decoration: const InputDecoration(
            border: OutlineInputBorder(),
            labelText: 'Paper title or abstract',
            hintText: 'Attention Is All You Need',
            alignLabelWithHint: true,
          ),
        ),
        const SizedBox(height: 12),
        Wrap(
          spacing: 12,
          runSpacing: 8,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: [
            const Text('How many'),
            DropdownButton<int>(
              value: _k,
              items: const [3, 5, 10]
                  .map((n) => DropdownMenuItem<int>(value: n, child: Text('$n')))
                  .toList(),
              onChanged: (v) => setState(() => _k = v ?? 5),
            ),
            FilledButton.icon(
              onPressed: _loading ? null : _run,
              icon: const Icon(Icons.recommend_outlined),
              label: const Text('Recommend'),
            ),
          ],
        ),
        BusyBar(_loading),
        if (_error != null) ErrorBanner(_error!),
        if (_items != null)
          ...List.generate(_items!.length, (i) {
            final m = _items![i];
            final score = (m['score'] as num? ?? 0).toDouble();
            return Card(
              child: ListTile(
                leading: CircleAvatar(child: Text('${i + 1}')),
                title: SelectableText('${m['title']}'),
                trailing: Text(score.toStringAsFixed(3)),
              ),
            );
          }),
      ],
    );
  }
}
