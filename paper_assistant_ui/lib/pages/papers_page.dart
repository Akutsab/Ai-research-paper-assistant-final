import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';

import '../api_client.dart';
import '../ui_helpers.dart';

class PapersPage extends StatefulWidget {
  final ApiClient api;

  const PapersPage({super.key, required this.api});

  @override
  State<PapersPage> createState() => _PapersPageState();
}

class _PapersPageState extends State<PapersPage>
    with AutomaticKeepAliveClientMixin {
  bool _loading = false;
  String? _busyText;
  String? _error;
  List<Map<String, dynamic>> _papers = [];
  List<Map<String, dynamic>> _analyses = [];

  @override
  bool get wantKeepAlive => true;

  Future<void> _refresh() async {
    setState(() {
      _loading = true;
      _busyText = null;
      _error = null;
    });
    try {
      final data = await widget.api.listPapers();
      if (!mounted) return;
      setState(() => _papers = asMapList(data['papers']));
    } on ApiException catch (e) {
      if (mounted) setState(() => _error = e.toString());
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  Future<void> _upload() async {
    final picked = await FilePicker.platform.pickFiles(
      type: FileType.custom,
      allowedExtensions: ['pdf'],
      allowMultiple: true,
      withData: true,
    );
    if (picked == null || picked.files.isEmpty) return;
    if (!mounted) return;

    setState(() {
      _loading = true;
      _busyText =
          'Uploading and analysing ${picked.files.length} file(s). This can take a minute...';
      _error = null;
    });
    try {
      final data = await widget.api.uploadPapers(picked.files);
      if (!mounted) return;
      setState(() => _analyses = [...asMapList(data['papers']), ..._analyses]);
      final list = await widget.api.listPapers();
      if (!mounted) return;
      setState(() => _papers = asMapList(list['papers']));
    } on ApiException catch (e) {
      if (mounted) setState(() => _error = e.toString());
    } finally {
      if (mounted) {
        setState(() {
          _loading = false;
          _busyText = null;
        });
      }
    }
  }

  Future<void> _delete(String name) async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      await widget.api.deletePaper(name);
      if (!mounted) return;
      final list = await widget.api.listPapers();
      if (!mounted) return;
      setState(() => _papers = asMapList(list['papers']));
    } on ApiException catch (e) {
      if (mounted) setState(() => _error = e.toString());
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  Widget _analysisCard(Map<String, dynamic> a) {
    final cls = asMap(a['classification']);
    final labels = (cls['labels'] as List? ?? []).map((e) => '$e').toList();
    final similar = asMapList(a['similar_papers']);
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('${a['title']}', style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 4),
            Text('${a['paper']}  •  ${a['pages']} pages  •  ${a['chunks']} chunks'),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: labels.map((l) => Chip(label: Text(l))).toList(),
            ),
            ExpansionTile(
              tilePadding: EdgeInsets.zero,
              title: const Text('Abstract'),
              children: [
                Align(
                  alignment: Alignment.centerLeft,
                  child: SelectableText('${a['abstract']}'),
                ),
                const SizedBox(height: 8),
              ],
            ),
            ExpansionTile(
              tilePadding: EdgeInsets.zero,
              title: const Text('Similar papers'),
              children: similar
                  .map((s) => ListTile(
                        dense: true,
                        title: SelectableText('${s['title']}'),
                        trailing: Text(
                            ((s['score'] as num? ?? 0).toDouble()).toStringAsFixed(3)),
                      ))
                  .toList(),
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    super.build(context);
    return PageBody(
      children: [
        const SectionTitle('Papers',
            'Upload PDFs: each one is indexed for chat, classified, and matched with similar papers.'),
        Wrap(
          spacing: 12,
          runSpacing: 8,
          children: [
            FilledButton.icon(
              onPressed: _loading ? null : _upload,
              icon: const Icon(Icons.upload_file),
              label: const Text('Upload PDF(s)'),
            ),
            OutlinedButton.icon(
              onPressed: _loading ? null : _refresh,
              icon: const Icon(Icons.refresh),
              label: const Text('Refresh list'),
            ),
          ],
        ),
        BusyBar(_loading),
        if (_busyText != null) Text(_busyText!),
        if (_error != null) ErrorBanner(_error!),
        const SizedBox(height: 8),
        Text('Indexed papers', style: Theme.of(context).textTheme.titleMedium),
        if (_papers.isEmpty)
          const Padding(
            padding: EdgeInsets.symmetric(vertical: 12),
            child: Text('Nothing to show yet. Upload a PDF, or press "Refresh list".'),
          ),
        ..._papers.map((p) => Card(
              child: ListTile(
                leading: const Icon(Icons.description_outlined),
                title: Text('${p['paper']}'),
                subtitle: Text('${p['chunks']} chunks'),
                trailing: IconButton(
                  tooltip: 'Remove from index',
                  icon: const Icon(Icons.delete_outline),
                  onPressed: _loading ? null : () => _delete('${p['paper']}'),
                ),
              ),
            )),
        if (_analyses.isNotEmpty) ...[
          const SizedBox(height: 16),
          Text('Analysis of uploaded papers',
              style: Theme.of(context).textTheme.titleMedium),
          const SizedBox(height: 8),
          ..._analyses.map(_analysisCard),
        ],
      ],
    );
  }
}
