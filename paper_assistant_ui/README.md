# AI Research Paper Assistant: Flutter web UI

A web front end with a button for every API endpoint:

| Tab | Endpoint(s) |
|---|---|
| Health | `GET /health` |
| Classify | `POST /classify` |
| Recommend | `POST /recommend` |
| Papers | `POST /papers` (upload), `GET /papers`, `DELETE /papers/{name}` |
| Chat | `POST /chat`, `POST /chat/reset` |

## Run it

You need the Flutter SDK (https://docs.flutter.dev/get-started/install) and Chrome.

```bash
flutter create --platforms web paper_assistant_ui
cd paper_assistant_ui
flutter pub add http file_picker:^8.1.2
```

1. Delete the generated `lib/` folder's contents and the `test/` folder.
2. Copy this project's `lib/` folder (with `api_client.dart`, `main.dart`, `ui_helpers.dart` and `pages/`) into `paper_assistant_ui/lib/`.
3. Start your API (`uvicorn app.main:app --port 8000`), then:

```bash
flutter run -d chrome
```

Click **Settings** (top right), check the API base URL (default `http://127.0.0.1:8000`), paste **your own Gemini key** (needed for Chat only), and save. Settings live in memory only; a page reload clears them.

## Deploy the UI

```bash
flutter build web --release
```

The result is the folder `build/web`. Host it on any static host (Firebase Hosting, Netlify, GitHub Pages, a Hugging Face "Static" Space). Then open Settings in the deployed UI and set the API base URL to your deployed API (e.g. `https://<you>-ai-research-paper-assistant.hf.space`).

## Troubleshooting

- **"Could not reach http://..."**: the API isn't running, the URL is wrong, or the UI is served over `https` while the API is plain `http` (browsers block that; use an `https` API URL).
- **CORS error in the browser console**: use the updated `app/main.py` (it adds CORS). To restrict origins on a server, set `CORS_ORIGINS=https://your-ui-host`.
- **Chat shows 401**: add your Gemini key in Settings (or the shared server key if the server uses `API_KEY`).
- **Upload takes long**: the first upload loads and runs models on CPU; give it a minute.
