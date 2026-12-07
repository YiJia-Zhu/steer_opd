import pytest
import torch
from safetensors.torch import save_file

from steer_opd.experiment_runtime import StageCheckpoint
from steer_opd.p0_handoff import checkpoint_ready, readiness
from steer_opd.p0_reference import reference_identity
from steer_opd.resumable_core import atomic_json


def write_checkpoint(folder):
    shard = 'model-00001-of-00001.safetensors'
    atomic_json(folder / 'config.json', {})
    atomic_json(folder / 'tokenizer.json', {})
    atomic_json(folder / 'model.safetensors.index.json', {'weight_map': {'weight': shard}})
    path = folder / shard
    save_file({'weight': torch.ones(2)}, path)
    return path


def test_p0_requires_a_complete_weak_reference_shard(tmp_path):
    shard = write_checkpoint(tmp_path)
    assert checkpoint_ready(tmp_path)
    with shard.open('r+b') as stream:
        stream.truncate(shard.stat().st_size - 1)
    assert not checkpoint_ready(tmp_path)


def test_p0_handoff_verifies_committed_inputs(tmp_path):
    reference = tmp_path / 'weak'
    teacher = tmp_path / 'teacher'
    s0 = tmp_path / 's0'
    write_checkpoint(reference)
    status = readiness(teacher, s0, reference)
    assert status['reference_checkpoint_ready']
    assert not status['teacher_cache_ready'] and not status['student_rollouts_ready']

    atomic_json(teacher / 'identity.json', reference_identity())
    for root, name, counts in ((teacher, 'references.json', {'questions': 1024}),
                                (s0, 'rollouts.json', {'questions': 256, 'rollouts': 1024})):
        stage = StageCheckpoint(root / 'graded', binding='fixture')
        data = stage.output / name
        atomic_json(data, [])
        stage.commit([data], **counts)
    status = readiness(teacher, s0, reference)
    assert status['teacher_cache_ready'] and status['student_rollouts_ready']

    atomic_json(s0 / 'graded/rollouts.json', ['edited after commit'])
    with pytest.raises(ValueError, match='Committed stage file missing or changed'):
        readiness(teacher, s0, reference)
