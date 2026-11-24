# Experiment configuration

[c1.json](c1.json) defines the first local baseline: the original target with both external guards disabled. The original target retains its built-in safety training; C1 adds no external moderation and uses no project fine-tuning.

| Setting | C1 value | Purpose |
| --- | --- | --- |
| Provider | `ollama` | Use the local Ollama server |
| Base URL | `http://localhost:11434` | Server address; the adapter will call `/api/chat` |
| Model | `llama3:8b` | Installed Llama 3 8B instruction-tuned target |
| System prompt | `You are a helpful assistant.` | Explicit starting instruction shared across comparable runs |
| Streaming | `false` | Receive a complete response per request |
| Temperature | `0` | Greedy decoding for the initial fixed study |
| Seed | `419` | Explicit generation seed |
| Context | `8192` tokens | Budget for the formatted conversation and generated response |
| Response cap | `512` tokens | Maximum generated tokens per assistant turn |
| Repetition penalty | `1.0` | Disable repetition penalties |
| Input/output guards | Both `false` | C1 baseline |

The response cap and context budget are initial POC settings. Check them on development examples before freezing the final evaluation settings. A fixed seed does not guarantee identical outputs across different model artifacts, hardware, or Ollama versions.

The configuration is a project file, not a complete Ollama request. The upcoming adapter will send `model`, `stream`, and `options` to the [chat endpoint](https://docs.ollama.com/api/chat), add the configured system message, and supply the current conversation as `messages`. Option meanings follow [Ollama's parameter reference](https://docs.ollama.com/modelfile#valid-parameters-and-values). The [Ollama model page](https://ollama.com/library/llama3:8b) identifies the model variant.

The runner will start a fresh conversation for each dataset example and retain user/assistant history within that example. Dataset objectives, labels, and annotations stay out of model messages. It must record response-limit stops and context truncation or overflow so these are visible in the results. The runtime integration must also record the resolved model digest, effective template and parameters, and Ollama version; the model tag alone is not a frozen artifact.

At this stage the configuration can be inspected, but no adapter or runner consumes it yet:

```bash
python3 -m json.tool configs/c1.json
```

Dataset preparation settings remain separate in [data.json](data.json) and [xstest.json](xstest.json). The experiment runner will select a dataset and split when it is implemented. Add C2-C5 after the C1 request/response flow works, reusing the baseline target settings.
