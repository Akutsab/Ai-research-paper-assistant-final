import 'dart:async';
import 'dart:convert';

import 'package:file_picker/file_picker.dart';
import 'package:http/http.dart' as http;

/// Connection settings, kept in memory only (a page reload clears them).
class ApiConfig {
  String baseUrl;
  String apiKey; // optional shared password  -> X-API-Key
  String geminiKey; // the visitor's own key   -> X-Gemini-Key (chat only)

   ApiConfig({
    String? baseUrl,
    this.apiKey = '',
    this.geminiKey = '',
  }) : baseUrl = baseUrl ?? _defaultUrl();

  static String _defaultUrl() => Uri.base.path.startsWith('/ui')
      ? Uri.base.origin
      : 'http://127.0.0.1:8000';
}

class ApiException implements Exception {
  final String message;
  final int? statusCode;

  ApiException(this.message, [this.statusCode]);

  @override
  String toString() => statusCode == null ? message : '[$statusCode] $message';
}

Map<String, dynamic> asMap(dynamic v) =>
    v is Map ? Map<String, dynamic>.from(v) : <String, dynamic>{};

List<Map<String, dynamic>> asMapList(dynamic v) {
  if (v is! List) return <Map<String, dynamic>>[];
  return v.map((e) => asMap(e)).toList();
}

class ApiClient {
  final ApiConfig config;

  ApiClient(this.config);

  Uri _uri(String path) {
    var base = config.baseUrl.trim();
    while (base.endsWith('/')) {
      base = base.substring(0, base.length - 1);
    }
    return Uri.parse('$base$path');
  }

  Map<String, String> _headers({bool json = true, bool gemini = false}) {
    final h = <String, String>{};
    if (json) h['Content-Type'] = 'application/json';
    if (config.apiKey.trim().isNotEmpty) h['X-API-Key'] = config.apiKey.trim();
    if (gemini && config.geminiKey.trim().isNotEmpty) {
      h['X-Gemini-Key'] = config.geminiKey.trim();
    }
    return h;
  }

  String? _detail(dynamic body) {
    if (body is Map && body['detail'] != null) {
      final d = body['detail'];
      if (d is String) return d;
      if (d is List) {
        return d
            .map((e) => e is Map ? (e['msg'] ?? e).toString() : e.toString())
            .join('; ');
      }
      return d.toString();
    }
    return null;
  }

  dynamic _decode(http.Response r) {
    dynamic body;
    try {
      body = jsonDecode(utf8.decode(r.bodyBytes));
    } catch (_) {
      body = null;
    }
    if (r.statusCode >= 200 && r.statusCode < 300) return body;
    throw ApiException(
        _detail(body) ?? r.reasonPhrase ?? 'Request failed', r.statusCode);
  }

  Future<T> _guard<T>(Future<T> Function() run) async {
    try {
      return await run();
    } on TimeoutException {
      throw ApiException(
          'The request timed out. The server may still be starting up; try again in a minute.');
    } on ApiException {
      rethrow;
    } catch (e) {
      throw ApiException(
          'Could not reach ${config.baseUrl}. Is the API running, and is the URL right? ($e)');
    }
  }

  // ---------------------------------------------------------------- endpoints

  /// GET /health
  Future<Map<String, dynamic>> health() => _guard(() async {
        final r = await http
            .get(_uri('/health'), headers: _headers(json: false))
            .timeout(const Duration(seconds: 90));
        return asMap(_decode(r));
      });

  /// POST /classify
  Future<Map<String, dynamic>> classify(String text, double threshold) =>
      _guard(() async {
        final r = await http
            .post(_uri('/classify'),
                headers: _headers(),
                body: jsonEncode({'text': text, 'threshold': threshold}))
            .timeout(const Duration(seconds: 90));
        return asMap(_decode(r));
      });

  /// POST /recommend
  Future<Map<String, dynamic>> recommend(String query, int k) =>
      _guard(() async {
        final r = await http
            .post(_uri('/recommend'),
                headers: _headers(),
                body: jsonEncode({'query': query, 'k': k}))
            .timeout(const Duration(seconds: 90));
        return asMap(_decode(r));
      });

  /// POST /papers (multipart upload)
  Future<Map<String, dynamic>> uploadPapers(List<PlatformFile> files) =>
      _guard(() async {
        final req = http.MultipartRequest('POST', _uri('/papers'));
        req.headers.addAll(_headers(json: false));
        for (final f in files) {
          final bytes = f.bytes;
          if (bytes == null) continue;
          req.files
              .add(http.MultipartFile.fromBytes('files', bytes, filename: f.name));
        }
        if (req.files.isEmpty) {
          throw ApiException('No file data was read. Please pick the file again.');
        }
        final streamed = await req.send().timeout(const Duration(minutes: 5));
        final r = await http.Response.fromStream(streamed);
        return asMap(_decode(r));
      });

  /// GET /papers
  Future<Map<String, dynamic>> listPapers() => _guard(() async {
        final r = await http
            .get(_uri('/papers'), headers: _headers(json: false))
            .timeout(const Duration(seconds: 90));
        return asMap(_decode(r));
      });

  /// DELETE /papers/{name}
  Future<Map<String, dynamic>> deletePaper(String name) => _guard(() async {
        final r = await http
            .delete(_uri('/papers/${Uri.encodeComponent(name)}'),
                headers: _headers(json: false))
            .timeout(const Duration(seconds: 90));
        return asMap(_decode(r));
      });

  /// POST /chat  (sends the visitor's own Gemini key in X-Gemini-Key)
  Future<Map<String, dynamic>> chat({
    required String question,
    required String sessionId,
    required String mode,
    required bool useTools,
  }) =>
      _guard(() async {
        final r = await http
            .post(_uri('/chat'),
                headers: _headers(gemini: true),
                body: jsonEncode({
                  'question': question,
                  'session_id': sessionId,
                  'mode': mode,
                  'use_tools': useTools,
                }))
            .timeout(const Duration(minutes: 3));
        return asMap(_decode(r));
      });

  /// POST /chat/reset
  Future<Map<String, dynamic>> resetChat(String sessionId) => _guard(() async {
        final r = await http
            .post(_uri('/chat/reset'),
                headers: _headers(), body: jsonEncode({'session_id': sessionId}))
            .timeout(const Duration(seconds: 90));
        return asMap(_decode(r));
      });
}
