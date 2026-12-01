# Shared data definitions

This package groups dataclasses, TypedDicts, and type aliases by domain. Each definition has one canonical location.

| Module | Definitions |
| --- | --- |
| [dataset.py](dataset.py) | Shared `Dataset` container and evaluation `Trajectory` |
| [attack600.py](attack600.py) | Attack_600 source records, preparation config, summaries, manifests, and split aliases |
| [xstest.py](xstest.py) | XSTest source prompts, preparation config, summaries, manifests, and split aliases |
| [configuration.py](configuration.py) | Model profiles, experiment policies, resolved settings, and legacy C1 configuration |
| [conversation.py](conversation.py) | Chat messages, Ollama requests, runtime metadata, and generation results |
| [run.py](run.py) | Selected inputs, dataset provenance, and legacy C1 reports |
| [guard.py](guard.py) | Parsed guard decisions with raw classification generations |
| [experiment.py](experiment.py) | Per-turn moderation, delivered conversations, runtime metadata, and experiment reports |
| [web.py](web.py) | Conversation testing API requests, dataset choices, and delivered reply summaries |
| [benchmark.py](benchmark.py) | Benchmark split selections, requests, dataset choices, and progress |

Import definitions from their domain module:

```python
from guard_eval.schemas.configuration import TargetConfig
from guard_eval.schemas.conversation import Message, ChatResult
```

Schema modules depend on the standard library and other schema modules. Data loading, validation, network calls, and command-line handling belong in the implementation modules. Simple container methods such as dataset iteration remain with their dataclass.

The public `from guard_eval.data import Dataset, Trajectory` imports still work and expose the same classes defined in `schemas/dataset.py`.
