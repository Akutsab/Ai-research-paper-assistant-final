import 'package:flutter/material.dart';

import '../api_client.dart';
import '../ui_helpers.dart';

class _Msg {
  final bool isUser;
  final String text;
  final bool isError;
  final List<String> sources;
  final List<String> tools;
  final String? rewritten;

  _Msg({
    required this.isUser,
    required this.text,
    this.isError = false,
    this.sources = const [],
    this.tools = const [],
    this.rewritten,
  });
}

class ChatPage extends StatefulWidget {
  final ApiClient api;

  const ChatPage({super.key, required this.api});

  @override
  State<ChatPage> createState() => _ChatPageState();
}

class _ChatPageState extends State<ChatPage>
    with AutomaticKeepAliveClientMixin {
  final TextEditingController _input = TextEditingController();
  final TextEditingController _session = TextEditingController(text: 'web');
  final ScrollController _scroll = ScrollController();
  final List<_Msg> _messages = [];
  String _mode = 'hybrid';
  bool _useTools = false;
  bool _loading = false;

  @override
  bool get wantKeepAlive => true;

  @override
  void dispose() {
    _input.dispose();
    _session.dispose();
    _scroll.dispose();
    super.dispose();
  }

  String get _sessionId {
    final s = _session.text.trim();
    return s.isEmpty ? 'web' : s;
  }

  void _scrollToEnd() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scroll.hasClients) {
        _scroll.animateTo(
          _scroll.position.maxScrollExtent,
          duration: const Duration(milliseconds: 250),
          curve: Curves.easeOut,
        );
      }
    });
  }

  Future<void> _send() async {
    final q = _input.text.trim();
    if (q.isEmpty || _loading) return;
    setState(() {
      _messages.add(_Msg(isUser: true, text: q));
      _input.clear();
      _loading = true;
    });
    _scrollToEnd();
    try {
      final data = await widget.api.chat(
        question: q,
        sessionId: _sessionId,
        mode: _mode,
        useTools: _useTools,
      );
      if (!mounted) return;
      final sources = asMapList(data['sources'])
          .map((s) => '[${s['id']}] ${s['paper']}, p.${s['page']}')
          .toList();
      final tools = (data['tools_used'] as List? ?? []).map((e) => '$e').toList();
      final rewritten = data['rewritten_query']?.toString();
      setState(() => _messages.add(_Msg(
            isUser: false,
            text: '${data['answer']}',
            sources: sources,
            tools: tools,
            rewritten: (rewritten != null && rewritten != q) ? rewritten : null,
          )));
    } on ApiException catch (e) {
      if (mounted) {
        setState(() =>
            _messages.add(_Msg(isUser: false, text: e.toString(), isError: true)));
      }
    } finally {
      if (mounted) setState(() => _loading = false);
      _scrollToEnd();
    }
  }

  Future<void> _reset() async {
    try {
      await widget.api.resetChat(_sessionId);
      if (!mounted) return;
      setState(() => _messages.clear());
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Chat memory cleared.')),
      );
    } on ApiException catch (e) {
      if (mounted) {
        setState(() =>
            _messages.add(_Msg(isUser: false, text: e.toString(), isError: true)));
      }
    }
  }

  Widget _bubble(_Msg m) {
    final scheme = Theme.of(context).colorScheme;
    Color bg = scheme.secondaryContainer;
    Color fg = scheme.onSecondaryContainer;
    if (m.isUser) {
      bg = scheme.primaryContainer;
      fg = scheme.onPrimaryContainer;
    } else if (m.isError) {
      bg = scheme.errorContainer;
      fg = scheme.onErrorContainer;
    }
    return Align(
      alignment: m.isUser ? Alignment.centerRight : Alignment.centerLeft,
      child: Container(
        constraints: const BoxConstraints(maxWidth: 680),
        margin: const EdgeInsets.symmetric(vertical: 4),
        padding: const EdgeInsets.all(12),
        decoration: BoxDecoration(
          color: bg,
          borderRadius: BorderRadius.circular(12),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            SelectableText(m.text, style: TextStyle(color: fg)),
            if (m.rewritten != null) ...[
              const SizedBox(height: 6),
              Text('Searched for: ${m.rewritten}',
                  style: TextStyle(color: fg, fontStyle: FontStyle.italic)),
            ],
            if (m.sources.isNotEmpty) ...[
              const SizedBox(height: 8),
              Text('Sources', style: TextStyle(color: fg, fontWeight: FontWeight.bold)),
              ...m.sources.map((s) => Text(s, style: TextStyle(color: fg))),
            ],
            if (m.tools.isNotEmpty) ...[
              const SizedBox(height: 8),
              Wrap(
                spacing: 6,
                runSpacing: 6,
                children: m.tools
                    .map((t) => Chip(
                          avatar: const Icon(Icons.build_outlined, size: 16),
                          label: Text(t),
                          visualDensity: VisualDensity.compact,
                        ))
                    .toList(),
              ),
            ],
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    super.build(context);
    final noKey = widget.api.config.geminiKey.trim().isEmpty;
    return Align(
      alignment: Alignment.topCenter,
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 900),
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            children: [
              if (noKey)
                const InfoBanner(
                    'Chat uses your own Gemini key. Add it under Settings (top right). '
                    'Free keys: aistudio.google.com/apikey'),
              Wrap(
                spacing: 16,
                runSpacing: 8,
                crossAxisAlignment: WrapCrossAlignment.center,
                children: [
                  SizedBox(
                    width: 140,
                    child: TextField(
                      controller: _session,
                      decoration: const InputDecoration(
                        isDense: true,
                        border: OutlineInputBorder(),
                        labelText: 'Session id',
                      ),
                    ),
                  ),
                  DropdownButton<String>(
                    value: _mode,
                    items: const [
                      DropdownMenuItem(value: 'hybrid', child: Text('Hybrid search')),
                      DropdownMenuItem(value: 'mmr', child: Text('MMR search')),
                    ],
                    onChanged: (v) => setState(() => _mode = v ?? 'hybrid'),
                  ),
                  Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Switch(
                        value: _useTools,
                        onChanged: (v) => setState(() => _useTools = v),
                      ),
                      const Text('Let the AI use tools'),
                    ],
                  ),
                  OutlinedButton.icon(
                    onPressed: _loading ? null : _reset,
                    icon: const Icon(Icons.delete_sweep_outlined),
                    label: const Text('Reset memory'),
                  ),
                ],
              ),
              const Divider(),
              Expanded(
                child: _messages.isEmpty
                    ? const Center(
                        child: Text(
                          'Ask a question about your uploaded papers.\n'
                          'Upload PDFs on the Papers tab first.',
                          textAlign: TextAlign.center,
                        ),
                      )
                    : ListView(
                        controller: _scroll,
                        children: _messages.map(_bubble).toList(),
                      ),
              ),
              BusyBar(_loading),
              Row(
                children: [
                  Expanded(
                    child: TextField(
                      controller: _input,
                      textInputAction: TextInputAction.send,
                      onSubmitted: (_) => _send(),
                      decoration: const InputDecoration(
                        border: OutlineInputBorder(),
                        hintText: 'Ask about your papers...',
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  FilledButton.icon(
                    onPressed: _loading ? null : _send,
                    icon: const Icon(Icons.send),
                    label: const Text('Send'),
                  ),
                ],
              ),
            ],
          ),
        ),
      ),
    );
  }
}
