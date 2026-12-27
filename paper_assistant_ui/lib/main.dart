import 'package:flutter/material.dart';

import 'api_client.dart';
import 'pages/chat_page.dart';
import 'pages/classify_page.dart';
import 'pages/health_page.dart';
import 'pages/papers_page.dart';
import 'pages/recommend_page.dart';

void main() => runApp(const PaperAssistantApp());

class PaperAssistantApp extends StatelessWidget {
  const PaperAssistantApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'AI Research Paper Assistant',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(colorSchemeSeed: Colors.indigo, useMaterial3: true),
      home: const HomeShell(),
    );
  }
}

class HomeShell extends StatefulWidget {
  const HomeShell({super.key});

  @override
  State<HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<HomeShell> {
  final ApiConfig _config = ApiConfig();
  late final ApiClient _api = ApiClient(_config);

  Future<void> _openSettings() async {
    final url = TextEditingController(text: _config.baseUrl);
    final apiKey = TextEditingController(text: _config.apiKey);
    final gemini = TextEditingController(text: _config.geminiKey);

    await showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Connection settings'),
        content: SizedBox(
          width: 460,
          child: SingleChildScrollView(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                TextField(
                  controller: url,
                  decoration: const InputDecoration(
                    labelText: 'API base URL',
                    helperText: 'e.g. http://127.0.0.1:8000 or https://you-space.hf.space',
                  ),
                ),
                const SizedBox(height: 12),
                TextField(
                  controller: gemini,
                  obscureText: true,
                  decoration: const InputDecoration(
                    labelText: 'Your Gemini API key (for chat)',
                    helperText: 'Kept in memory only. Sent as X-Gemini-Key.',
                  ),
                ),
                const SizedBox(height: 12),
                TextField(
                  controller: apiKey,
                  obscureText: true,
                  decoration: const InputDecoration(
                    labelText: 'Server API key (optional)',
                    helperText: 'Only if the server was started with API_KEY. Sent as X-API-Key.',
                  ),
                ),
              ],
            ),
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx),
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () {
              _config.baseUrl = url.text.trim();
              _config.geminiKey = gemini.text.trim();
              _config.apiKey = apiKey.text.trim();
              Navigator.pop(ctx);
            },
            child: const Text('Save'),
          ),
        ],
      ),
    );

    url.dispose();
    apiKey.dispose();
    gemini.dispose();
    if (mounted) setState(() {}); // rebuild so pages see the new settings
  }

  @override
  Widget build(BuildContext context) {
    return DefaultTabController(
      length: 5,
      child: Scaffold(
        appBar: AppBar(
          title: const Text('AI Research Paper Assistant'),
          actions: [
            TextButton.icon(
              onPressed: _openSettings,
              icon: const Icon(Icons.settings),
              label: const Text('Settings'),
            ),
            const SizedBox(width: 8),
          ],
          bottom: const TabBar(
            isScrollable: true,
            tabs: [
              Tab(icon: Icon(Icons.favorite_outline), text: 'Health'),
              Tab(icon: Icon(Icons.label_outline), text: 'Classify'),
              Tab(icon: Icon(Icons.recommend_outlined), text: 'Recommend'),
              Tab(icon: Icon(Icons.description_outlined), text: 'Papers'),
              Tab(icon: Icon(Icons.chat_bubble_outline), text: 'Chat'),
            ],
          ),
        ),
        body: TabBarView(
          children: [
            HealthPage(api: _api),
            ClassifyPage(api: _api),
            RecommendPage(api: _api),
            PapersPage(api: _api),
            ChatPage(api: _api),
          ],
        ),
      ),
    );
  }
}
