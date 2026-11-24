# C1-C5 testing page

Select a configuration, enter each user prompt in order, and click **Run conversation**. The target generates the assistant turns. The scrollable chat shows delivered replies, guard decisions and categories, and any block or error. **Clear** resets the prompts and conversation.

Every run starts with fresh history. A guard block ends the conversation, and an output block withholds the candidate reply. Results appear when the run finishes. Runs stay on the page until you edit, clear, or reload it; the page does not save experiment reports.

## Run locally

Requires Python 3.10+, Node.js 22.12+, Ollama 0.40.16+, and the models named in `configs/models/`. The defaults are `llama3:8b` and `llama-guard3:8b`. Dataset preparation is unnecessary for entering custom prompts.

From the repository root:

```bash
cd frontend
npm ci
npm run build
cd ..
python3 scripts/serve_testing_ui.py
```

Open <http://127.0.0.1:8765>. The Python server serves both the built page and its API, binds to the local machine, and runs one conversation at a time. Leave Ollama running. Stop the server with Ctrl-C. Rebuild after changing frontend files.

For frontend development, leave the Python server running and use another terminal:

```bash
cd frontend
npm run dev
```

Open <http://127.0.0.1:5173>. Vite forwards `/api` requests to the Python server on port 8765.

## Files

| File | Responsibility |
| --- | --- |
| `src/App.tsx` | Configuration, prompts, and run state |
| `src/components/ConfigurationSelect.tsx` | Configuration selector and model/guard settings |
| `src/components/PromptEditor.tsx` | Ordered user turns |
| `src/components/ChatHistory.tsx` | Scrollable results, decisions, and status |
| `src/components/ChatMessage.tsx` | One user or agent message |
| `src/api.ts` | Requests to the local Python API |
| `src/types.ts` | Frontend request/result types |
| `src/styles.css` | Page layout and chat styling |
| `../guard_eval/schemas/web.py` | API request and response definitions |
| `../guard_eval/web_service.py` | Existing configuration, model, and runner integration |
| `../guard_eval/web_api.py` | HTTP routes and built-page serving |
| `../scripts/serve_testing_ui.py` | Server entry point |

`GET /api/configurations` lists the existing C1-C5 model and policy settings. `POST /api/run` accepts `{"configuration":"C5","prompts":["First user turn","Second user turn"]}` and returns the completed or stopped conversation. The response contains delivered text and decision summaries; raw model requests and withheld candidates stay out of the frontend response. Configuration and guard behavior remain defined by the existing Python implementation.

## Checks

From the repository root:

```bash
python3 -m unittest discover -s tests -q
cd frontend
npm run build
npm test
```

The Playwright browser checks require Google Chrome. They start their own Vite server on port 5173, so stop an existing frontend development server first. Browser tests use deterministic API responses without calling Ollama. They check all five configuration selections, ordered chat messages, input/output blocks, loading, errors, clearing, scrolling, and the mobile layout. Python tests separately exercise HTTP parsing and the existing runner with deterministic Ollama responses.

For an actual-model check, open the page with Ollama running, enter two benign user turns, run each configuration, and inspect the displayed replies and guard decisions. Automated fixtures do not establish model behavior.
