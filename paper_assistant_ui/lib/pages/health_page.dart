import 'package:flutter/material.dart';

import '../api_client.dart';
import '../ui_helpers.dart';

class HealthPage extends StatefulWidget {
  final ApiClient api;

  const HealthPage({super.key, required this.api});

  @override
  State<HealthPage> createState() => _HealthPageState();
}

class _HealthPageState extends State<HealthPage>
    with AutomaticKeepAliveClientMixin {
  bool _loading = false;
  String? _error;
  Map<String, dynamic>? _data;

  @override
  bool get wantKeepAlive => true;

  Future<void> _check() async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final data = await widget.api.health();
      if (!mounted) return;
      setState(() => _data = data);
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
        const SectionTitle('Health',
            'Checks that the server is up and shows how many papers are indexed.'),
        Align(
          alignment: Alignment.centerLeft,
          child: FilledButton.icon(
            onPressed: _loading ? null : _check,
            icon: const Icon(Icons.favorite_outline),
            label: const Text('Check health'),
          ),
        ),
        BusyBar(_loading),
        if (_error != null) ErrorBanner(_error!),
        if (_data != null)
          Card(
            child: Column(
              children: _data!.entries
                  .map((e) => ListTile(
                        dense: true,
                        title: Text(e.key),
                        trailing: Text('${e.value}'),
                      ))
                  .toList(),
            ),
          ),
      ],
    );
  }
}
