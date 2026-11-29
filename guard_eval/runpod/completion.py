"""Recover a stopped training run from an explicitly verified completion record."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re


def build_completion(proof: dict, smoke: dict, pod_id: str, results_dir: str) -> dict:
    """Validate the downloaded verification evidence before publishing a summary."""
    state, run, verification = proof['pipeline-state.json'], proof['full/run.json'], proof['verification']
    manifest = proof['adapter-manifest.json']
    total = run['tokenization']['packed_sequences'] * run['config']['epochs']
    if (state.get('stage') != 'complete' or run.get('status') != 'complete'
            or proof['watchdog-state.json'].get('target') != pod_id
            or run.get('adapter_path') != results_dir + '/full/adapter'
            or verification.get('passed') is not True or verification.get('adapter_hash_mismatches') != []
            or verification.get('micro_iterations') != total or run.get('training_micro_iterations') != total
            or state.get('planned_micro_iterations') != total or total <= 0
            or verification.get('adapter_files_verified') != len(manifest)
            or not {'adapter_model.safetensors', 'adapter_config.json'} <= manifest.keys()
            or run.get('checks', {}).get('save_reload_logits_match') is not True
            or not math.isfinite(run['final_loss']) or not math.isfinite(run['checks']['adapter_logit_max_change'])
            or run['checks']['adapter_logit_max_change'] <= 0
            or not proof['source-verification.json'].get('passed')
            or smoke.get('status') != 'complete' or smoke.get('training_micro_iterations') != 3
            or smoke.get('smoke_sequence_lengths') != [8192] * 3
            or smoke.get('checks', {}).get('save_reload_logits_match') is not True
            or not math.isfinite(smoke['final_loss']) or not math.isfinite(smoke['checks']['adapter_logit_max_change'])
            or smoke['checks']['adapter_logit_max_change'] <= 0):
        raise ValueError('Training completion evidence is incomplete or belongs to another run.')
    for item in manifest.values():
        if (not isinstance(item.get('bytes'), int) or item['bytes'] <= 0
                or not re.fullmatch('[0-9a-f]{64}', item.get('sha256', ''))):
            raise ValueError('Invalid adapter file checksum record.')
    finished = datetime.fromisoformat(state['finished_at'].replace('Z', '+00:00'))
    elapsed = run['elapsed_seconds']
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError('Invalid completed training duration.')
    checks = [('source', 'Source and dataset checksums'), ('context', 'Three updates at 8,192 tokens'),
              ('loss', 'Finite training losses'), ('effect', 'Adapter changes model outputs'),
              ('reload', 'Saved adapter reloads correctly')]
    job_id = f"{Path(results_dir).name}:{state['pid']}"
    return {
        'schema_version': 1, 'pod_id': pod_id, 'results_dir': results_dir, 'job_id': job_id,
        'verified_at': datetime.now(timezone.utc).isoformat(),
        'adapter_files_verified': len(manifest), 'adapter_sha256': manifest['adapter_model.safetensors']['sha256'],
        'training': {'id': job_id, 'stage': 'complete', 'completion_source': 'verified_record',
                     'smoke': {'status': 'passed', 'completed_steps': 3, 'total_steps': 3,
                               'checks': [{'id': key, 'label': label, 'status': 'passed'} for key, label in checks],
                               'peak_reserved_gib': smoke.get('peak_reserved_bytes', 0) / 1024 ** 3 or None},
                     'fine_tuning': {'status': 'complete', 'completed_steps': total, 'total_steps': total,
                                     'epochs': run['config']['epochs'], 'steps_per_epoch': run['tokenization']['packed_sequences'],
                                     'gradient_accumulation': run['config']['gradient_accumulation_steps'],
                                     'latest_loss': run['final_loss'], 'started_at': (finished - timedelta(seconds=elapsed)).isoformat(),
                                     'finished_at': finished.isoformat(), 'progress_updated_at': finished.isoformat(),
                                     'seconds_per_step': None, 'smoke_estimated_seconds': None,
                                     'latest_checkpoint': None, 'adapter_verified': True}},
    }


def recover_completion(snapshot: dict, path: Path) -> dict:
    """Never overwrite a live run, another Pod, or another run's identity."""
    try:
        record = json.loads(path.read_text())
        if not isinstance(record, dict):
            return snapshot
        training, target = record['training'], snapshot.get('target', {})
        run = training['fine_tuning']
        existing = snapshot.get('training')
        if ((snapshot.get('pod') or {}).get('status') not in ('EXITED', 'STOPPED')
                or record.get('schema_version') != 1 or record['pod_id'] != target.get('pod_id')
                or record['pod_id'] != snapshot['pod']['id'] or record['results_dir'] != target.get('results_dir')
                or record['job_id'] != training['id'] or (existing and existing['id'] != record['job_id'])
                or training.get('completion_source') != 'verified_record' or run.get('status') != 'complete'
                or run.get('adapter_verified') is not True or run['completed_steps'] != run['total_steps']
                or run['total_steps'] <= 0 or record['adapter_files_verified'] < 2
                or re.fullmatch('[0-9a-f]{64}', record['adapter_sha256']) is None):
            return snapshot
        datetime.fromisoformat(record['verified_at'].replace('Z', '+00:00'))
        datetime.fromisoformat(run['finished_at'].replace('Z', '+00:00'))
        result = deepcopy(snapshot)
        result['training'] = training
        return result
    except (OSError, AttributeError, KeyError, TypeError, ValueError):
        return snapshot
