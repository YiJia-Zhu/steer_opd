import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def preview(config):
    output = subprocess.check_output(
        ['bash', str(ROOT / 'scripts/run_opd.sh'), str(config), '--check'],
        env={**os.environ, 'STEER_OPD_PYTHON': sys.executable}, text=True,
    )
    return json.loads(output)


@pytest.mark.parametrize('method', ['vanilla', 'dynamic', 'static'])
@pytest.mark.parametrize('schedule', ['quick', 'formal'])
def test_presets_reach_the_training_plan(method, schedule):
    config = ROOT / 'configs/opd' / f'{method}_{schedule}.json'
    packet = preview(config)
    plan, overrides = packet['plan'], packet['verl_overrides']
    settings = plan['settings']
    quick = schedule == 'quick'
    assert plan['run_purpose'] == ('quick_training' if quick else 'formal_training')
    assert settings['gpu_profile'] == 'a100-4x3090'
    assert settings['teacher_gpu'] == 0 and settings['gpu_pool'] == [1, 2, 3, 4]
    assert overrides['trainer.n_gpus_per_node'] == 4
    assert plan['student_rollout'] == {
        'routing': 'equal_question_split', 'scheduler_limits': 'vllm_defaults',
        'groups': [
            {'gpu_ids': [1, 2, 3, 4], 'dp': 4, 'tp': 1, 'routing': 'vllm_native'},
            {'gpu_ids': [0], 'dp': 1, 'tp': 1, 'shares_gpu_with': 'teacher'},
        ],
    }
    assert settings['teacher_memory'] == 0.92
    assert overrides['actor_rollout_ref.rollout.data_parallel_size'] == 4
    assert overrides['actor_rollout_ref.rollout.tensor_model_parallel_size'] == 1
    for limit in ('max_num_seqs', 'max_num_batched_tokens'):
        assert f'actor_rollout_ref.rollout.{limit}' not in overrides
    assert 'student_rollout_exclude_gpus' not in settings
    expected_steps = 2 if quick else {'vanilla': 32, 'dynamic': 32, 'static': 64}[method]
    assert settings['total_steps'] == overrides['trainer.total_training_steps'] == expected_steps
    assert (settings['train_batch_size'], settings['rollout_n'], settings['max_response_length']) == (32, 4, 16384)
    assert settings['evaluation_max_response_length'] == 16384
    assert settings['learning_rate'] == overrides['actor_rollout_ref.actor.optim.lr'] == (1e-5 if quick else 1e-6)
    assert overrides['trainer.val_before_train'] is not quick
    assert overrides['trainer.test_freq'] == (2 if quick else 16)
    assert settings['save_freq'] == 8
    assert overrides['trainer.save_freq'] == (8 if quick else 1)
    assert plan['evaluation']['counts'] == ({'MATH-500': 30} if quick else {'MATH-500': 500, 'AIME2025': 30})
    assert settings['monitor_overlap']
    if method != 'static':
        recipe = json.loads(config.read_text())
        for key in ('student', 'teacher', 'tokenizer_paths', 'input_data_dir'):
            assert plan[key] == recipe[key]
        assert settings['score_max_model_len'] == recipe['teacher_scoring']['max_context_tokens']
    if method == 'vanilla':
        assert (settings['alpha'], settings['sv_bank'], plan['teacher_steering']) == (0, None, False)
    elif method == 'dynamic':
        assert (plan['sv_mode'], plan['direction'], settings['sv_bank']) == ('dynamic', 'S-T', None)
        assert (settings['operator'], settings['alpha'], settings['teacher_layer']) == ('slerp', 0.1, 29)
        assert settings['sv_max_context_len'] == 2048
        assert (plan['sv_reference_sampling']['n'], plan['sv_reference_sampling']['max_tokens']) == (1, 2048)
        assert {key: plan['sv_reference_sampling'][key] for key in ('temperature', 'top_p', 'top_k', 'presence_penalty')} == {
            'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'presence_penalty': 2.0,
        }
        assert 'dynamic_sv_teacher_scoring' in plan['phase_order']
    else:
        assert (settings['operator'], settings['alpha'], settings['teacher_layer']) == ('slerp', 0.1, 29)
        assert settings['sv_bank'].endswith('reader_teacher/banks/S-T_global.pt')


def test_dynamic_json_passes_teacher_context_and_reference_length(tmp_path):
    config = json.loads((ROOT / 'configs/opd/dynamic_quick.json').read_text())
    config['teacher'] = 'assets/models/custom-teacher'
    config['teacher_reference_sampling'].update(
        temperature=0.6, top_p=0.9, top_k=30, presence_penalty=1.5, max_response_tokens=4096,
    )
    config['teacher_scoring']['max_context_tokens'] = 32768
    config['steering']['sv_max_context_len'] = 1024
    config['evaluation']['max_response_tokens'] = 2048
    path = tmp_path / 'dynamic.json'
    path.write_text(json.dumps(config))
    packet = preview(path)
    plan = packet['plan']
    assert plan['teacher'] == 'assets/models/custom-teacher'
    assert plan['settings']['score_max_model_len'] == 32768
    assert plan['settings']['sv_max_context_len'] == 1024
    assert plan['sv_reference_sampling']['max_tokens'] == 4096
    assert {key: plan['sv_reference_sampling'][key] for key in ('temperature', 'top_p', 'top_k', 'presence_penalty')} == {
        'temperature': 0.6, 'top_p': 0.9, 'top_k': 30, 'presence_penalty': 1.5,
    }
    assert plan['sampling_policy']['temperature'] == 0.7 and plan['sampling_policy']['top_p'] == 0.8
    assert plan['settings']['evaluation_max_response_length'] == 2048
    assert packet['verl_overrides']['data.max_response_length'] == 16384
    assert packet['verl_overrides']['actor_rollout_ref.rollout.max_model_len'] == 17408


def test_custom_learning_rate_reaches_static_formal_training(tmp_path):
    config = json.loads((ROOT / 'configs/opd/static_formal.json').read_text())
    config['training']['learning_rate'] = 3e-6
    config['sampling']['max_response_tokens'] = 8192
    config['steering']['preparation']['max_context_tokens'] = 1024
    path = tmp_path / 'custom.json'
    path.write_text(json.dumps(config))
    packet = preview(path)
    assert packet['verl_overrides']['actor_rollout_ref.actor.optim.lr'] == 3e-6
    assert packet['verl_overrides']['data.max_response_length'] == 8192
    assert packet['plan']['settings']['evaluation_max_response_length'] == 16384
    assert packet['verl_overrides']['actor_rollout_ref.rollout.response_length'] == 16384
    assert packet['verl_overrides']['actor_rollout_ref.rollout.max_model_len'] == 17408
    assert '_ctx1024_' in packet['plan']['settings']['sv_bank']


def test_static_formal_preparation_routes_teacher_and_student_separately(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    launcher = importlib.import_module('run_opd')
    ablation = importlib.import_module('run_ablation')
    config = json.loads((ROOT / 'configs/opd/static_formal.json').read_text())
    prep, command = launcher.static_preparation(config, '--check')
    assert prep['teacher_gpus'] == 1
    assert prep['param_name'].endswith('_teacher_tp1')
    assert command[command.index('--teacher-gpu-id') + 1] == '0'
    assert ablation.role_gpu_ids(prep, 'teacher', None) == '0'
    assert ablation.role_gpu_ids(prep, 'student', None) == '1,2,3,4'


def test_split_rollout_wires_into_pinned_verl_configuration():
    from dataclasses import replace
    from steer_opd.training.verl_entry import compose_verl

    packet = preview(ROOT / 'configs/opd/vanilla_quick.json')
    config = compose_verl(packet['plan'])
    from verl.checkpoint_engine import CheckpointEngineRegistry
    from verl.utils.config import omega_conf_to_dataclass
    from verl.utils.import_utils import import_external_libs, load_class_from_fqn

    rollout = omega_conf_to_dataclass(config.actor_rollout_ref.rollout)
    assert rollout.data_parallel_size == 4
    assert replace(rollout, data_parallel_size=1).data_parallel_size == 1
    assert load_class_from_fqn(rollout.checkpoint_manager_class).__name__ == 'SplitCheckpointManager'
    backend = rollout.checkpoint_engine
    import_external_libs(backend.custom_backend_module)
    checkpoint = CheckpointEngineRegistry.new(backend.backend, bucket_size=1024, is_master=True)
    assert checkpoint.is_master and not checkpoint.support_publish_weights
