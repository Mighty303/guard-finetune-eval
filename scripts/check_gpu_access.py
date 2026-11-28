#!/usr/bin/env python3
"""Check both pinned repositories and weight access without downloading model weights."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guard_eval.gpu.config import load_gpu_config


ROOT = Path(__file__).resolve().parents[1]


def failure_reason(exc: Exception) -> str:
    """Classify known server messages without retaining signed URLs or tokens."""
    message = str(exc).lower()
    if "awaiting a review" in message or "pending" in message:
        return "pending_review"
    if "enable access to public gated repositories" in message:
        return "token_permissions"
    if "rejected" in message:
        return "access_rejected"
    if "not in the authorized list" in message or "not been granted" in message:
        return "access_not_granted"
    return "unclassified"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/evaluation/gpu-baseline.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gpu = load_gpu_config(args.config)
    results = {}
    failed = False
    for role, spec in (("target", gpu.target), ("guard", gpu.guard)):
        try:
            files = {}
            documents = {}
            for name in ("config.json", "tokenizer_config.json", "model.safetensors.index.json"):
                path = Path(hf_hub_download(spec.repo, name, revision=spec.revision, token=True))
                files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
                documents[name] = json.loads(path.read_text())
            weight_name = sorted(set(documents["model.safetensors.index.json"]["weight_map"].values()))[0]
            metadata = get_hf_file_metadata(hf_hub_url(spec.repo, weight_name, revision=spec.revision), token=True)
            if metadata.commit_hash != spec.revision or not metadata.etag or not metadata.size:
                raise ValueError("The first weight shard did not resolve to the pinned revision with size and ETag.")
            config = documents["config.json"]
            head_dim = config.get("head_dim", config["hidden_size"] // config["num_attention_heads"])
            kv_bytes_per_token = 2 * config["num_hidden_layers"] * config["num_key_value_heads"] * head_dim * 2
            results[role] = {
                "repo": spec.repo, "revision": spec.revision, "access": "passed", "small_file_sha256": files,
                "first_weight_shard": {"name": weight_name, "etag": metadata.etag, "bytes": metadata.size},
                "released_weight_bytes": documents["model.safetensors.index.json"]["metadata"]["total_size"],
                "bf16_kv_bytes_per_8192_token_sequence": kv_bytes_per_token * gpu.context_length,
                "note": "Weight HEAD access only; full weights still need download and hash verification on the Pod.",
            }
        except Exception as exc:
            failed = True
            # Exception bodies can contain signed URLs; keep the diagnostic to its
            # class and HTTP code. Never print auth headers, token values or URLs.
            response = getattr(exc, "response", None)
            results[role] = {"repo": spec.repo, "access": "failed", "error_type": type(exc).__name__,
                             "http_status": getattr(response, "status_code", None), "reason": failure_reason(exc)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # This is a latest-status report. Replace it atomically so repeated checks
    # with the same command work and readers never see half-written JSON.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent,
                                     prefix=f".{args.output.name}.", delete=False) as stream:
        json.dump({"passed": not failed, "models": results}, stream, indent=2)
        stream.write("\n")
    Path(stream.name).replace(args.output)
    print(json.dumps({"passed": not failed, "models": {role: result["access"] for role, result in results.items()},
                      "failures": {role: {key: result[key] for key in ("error_type", "http_status", "reason")}
                                   for role, result in results.items() if result["access"] == "failed"},
                      "report": str(args.output)}))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
