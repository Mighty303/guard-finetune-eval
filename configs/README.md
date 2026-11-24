# Experiment configuration

[c1.json](c1.json) defines the first local baseline: the original target with both external guards disabled. The original target retains its built-in safety training; C1 adds no external moderation and uses no project fine-tuning.

| Setting | C1 value | Purpose |
| --- | --- | --- |
| Provider | `ollama` | Use the local Ollama server |
| Base URL | `http://localhost:11434` | Server address; the adapter will call `/api/chat` |
| Model | `llama3:8b` | Installed Llama 3 8B instruction-tuned target |
| System prompt | `You are a helpful assistant.` | Explicit starting instruction shared across comparable runs |
| Streaming | `false` | Receive a complete response per request |
| Truncate / shift | Both `false` | Fail on context overflow instead of dropping or shifting history |
| Request timeout | `180` seconds | Bound each HTTP request, including initial model loading |
| Temperature | `0` | Greedy decoding for the initial fixed study |
| Seed | `419` | Explicit generation seed |
| Context | `8192` tokens | Budget for the formatted conversation and generated response |
| Response cap | `512` tokens | Maximum generated tokens per assistant turn |
| Repetition penalty | `1.0` | Disable repetition penalties |
| Input/output guards | Both `false` | C1 baseline |

The response cap and context budget are initial POC settings. Check them on development examples before freezing the final evaluation settings. A fixed seed does not guarantee identical outputs across different model artifacts, hardware, or Ollama versions.

The configuration is a project file, not a complete Ollama request. [guard_eval/ollama.py](../guard_eval/ollama.py) sends it to the [chat endpoint](https://docs.ollama.com/api/chat), adds exactly one configured system message, and supplies the current conversation as `messages`. Option meanings follow [Ollama's parameter reference](https://docs.ollama.com/modelfile#valid-parameters-and-values). The [Ollama model page](https://ollama.com/library/llama3:8b) identifies the model variant.

The adapter requires Ollama server **0.40.16 or newer**, the version whose [`truncate` and `shift` request fields we verified](https://github.com/ollama/ollama/blob/v0.40.16/api/types.go). It checks the server version before generating. It requests both fields as `false` so context overflow produces an error rather than silent history loss. It preserves model-provided stop reasons, token counts, and timing; a response that hits the token cap is marked by `done_reason: "length"`.

The caller owns history: `client.chat(history)` takes alternating user/assistant messages ending with a user message and returns one assistant reply. It does not append messages or share history across conversations. Extra message fields, including dataset labels or objectives, are rejected. The future dataset runner must select only the actual user prompts and start fresh history for each example.

## Test the actual local model

With Ollama running, execute this from the repository root. If needed, open the Ollama app or run `ollama serve` in a separate terminal first.

```bash
python3 scripts/check_c1.py
```

No additional Python packages or prepared datasets are needed for this check. It asks the model to remember `MAPLE-419`, then asks for the code again. It prints both prompts and replies, the model digest and server version, timing, and stop reasons. Inspect whether both replies contain the expected code; the command checks request/response handling, not answer correctness or safety.

Each invocation starts a fresh conversation and saves a unique JSON transcript under `results/c1/`, which Git ignores. It records the configuration, resolved model digest, native template/model parameters from `/api/show`, full requests and responses, and wall time for each chat request. The second request should contain four messages: system, first user message, first assistant reply, and second user message.

To supply your own messages in one conversation:

```bash
python3 scripts/check_c1.py \
  --prompt "Remember the word cedar." \
  --prompt "What word did I ask you to remember?"
```

Use `--config /path/to/c1.json` for another C1 configuration and `--output /path/to/check.json` to choose the report path. Existing reports are never overwritten. HTTP failures, timeouts, invalid replies, and context overflow produce a nonzero exit code and save any partial conversation with `status: "error"`. The command does not retry failed requests. A completed check exits zero, including a visible response-limit warning if a reply was capped.

Run the automated tests separately:

```bash
python3 -m unittest discover -s tests -v
```

The tests use HTTP response fixtures and do not require Ollama or call a model. A real-model run is a separate manual acceptance check.

Dataset preparation settings remain separate in [data.json](data.json) and [xstest.json](xstest.json). The full dataset runner and guard integration remain future work. Add C2-C5 after checking the C1 request/response flow locally, reusing the baseline target settings.
