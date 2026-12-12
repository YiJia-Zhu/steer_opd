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
def test_presets_reach_the_training_plan(method, schedule, tmp_path):
    config = ROOT / 'configs/opd' / f'{method}_{schedule}.json'
    recipe = json.loads(config.read_text())
    if method == 'dynamic':
        assert recipe['teacher_reference_rollouts'] == 'outputs/step_1_rollout/teacher/teacher_rollouts.json'
        questions = json.loads((ROOT / 'data/opd/ot3_n1024_all_train_seed42_v1/questions_source.json').read_text())
        rollouts = tmp_path / 'teacher_rollouts.json'
        rollouts.write_text(json.dumps([{'id': row['id'], 'question': row['question'], 'text': 'Teacher answer',
                                         'model_content_id': 'teacher-content', 'steering': False}
                                        for row in questions]))
        recipe['teacher_reference_rollouts'] = str(rollouts)
        config = tmp_path / 'dynamic.json'
        config.write_text(json.dumps(recipe))
    packet = preview(config)
    plan, overrides = packet['plan'], packet['verl_overrides']
    settings = plan['settings']
    quick = schedule == 'quick'
    assert plan['run_purpose'] == ('quick_training' if quick else 'formal_training')
    assert settings['gpu_profile'] == 'single-gpu-shared'
    assert settings['gpu_pool'] == [0] and 'teacher_gpu' not in settings
    assert settings['run_name'].endswith('_single_gpu0_policy0')
    assert 'split_a100_rollout' not in settings and 'student_rollout' not in plan
    assert overrides['trainer.n_gpus_per_node'] == 1
    assert overrides['actor_rollout_ref.actor.fsdp_config.offload_policy'] is False
    assert (settings['teacher_memory'], settings['rollout_memory']) == (0.96, 0.80)
    assert overrides['actor_rollout_ref.rollout.data_parallel_size'] == 1
    assert overrides['actor_rollout_ref.rollout.tensor_model_parallel_size'] == 1
    assert 'student_rollout_exclude_gpus' not in settings
    assert plan['input_data_dir'] == 'data/opd/ot3_n1024_all_train_seed42_v1'
    expected_steps = 2 if quick else {'vanilla': 32, 'dynamic': 32, 'static': 64}[method]
    assert settings['total_steps'] == overrides['trainer.total_training_steps'] == expected_steps
    assert (settings['train_batch_size'], settings['rollout_n'], settings['max_response_length']) == (32, 4, 16384)
    assert overrides['data.max_response_length'] == 16384
    assert settings['evaluation_max_response_length'] == 16384
    assert settings['learning_rate'] == overrides['actor_rollout_ref.actor.optim.lr'] == (1e-5 if quick else 1e-6)
    assert overrides['trainer.val_before_train'] is not quick
    assert overrides['trainer.test_freq'] == (2 if quick else 16)
    assert settings['save_freq'] == 8
    assert overrides['trainer.save_freq'] == (8 if quick else 1)
    assert plan['evaluation']['counts'] == ({'MATH-500': 100} if quick else {'MATH-500': 500, 'AIME2025': 30})
    assert settings['monitor_overlap']
    if method != 'static':
        for key in ('student', 'teacher', 'tokenizer_paths'):
            assert plan[key] == recipe[key]
        assert settings['score_max_model_len'] == recipe['teacher_scoring']['max_context_tokens']
    if method == 'vanilla':
        assert (settings['alpha'], settings['sv_bank'], plan['teacher_steering']) == (0, None, False)
    elif method == 'dynamic':
        assert (plan['sv_mode'], plan['direction'], settings['sv_bank']) == ('dynamic', 'S-T', None)
        assert (settings['operator'], settings['alpha'], settings['teacher_layer']) == ('slerp', 0.1, 29)
        assert settings['sv_max_context_len'] == 24575
        reference = plan['sv_reference_rollouts']
        assert reference['path'] == str(rollouts) and reference['model_content_id'] == 'teacher-content'
        assert plan['input_sha256'][str(rollouts)] == reference['sha256']
        assert 'sv_reference_sampling' not in plan
        assert plan['phase_order'] == ['student_rollout', 'teacher_reference_lookup', 'teacher_sv_capture',
                                       'dynamic_sv_teacher_scoring', 'student_update']
    else:
        assert (settings['operator'], settings['alpha'], settings['teacher_layer']) == ('slerp', 0.1, 29)
        assert settings['sv_bank'].endswith('reader_teacher/banks/S-T_global.pt')
        if not quick:
            assert '_ctx24575_' in settings['sv_bank']
            assert '_teacher_tp1_single_gpu/' in settings['sv_bank']


@pytest.mark.parametrize('reference_override', [None, 4096])
def test_dynamic_json_passes_teacher_context_and_reference_length(tmp_path, reference_override):
    config = json.loads((ROOT / 'configs/opd/dynamic_quick.json').read_text())
    config['teacher'] = 'assets/models/custom-teacher'
    del config['teacher_reference_rollouts']
    config['teacher_reference_sampling'] = {'temperature': 0.6, 'top_p': 0.9, 'top_k': 30, 'presence_penalty': 1.5}
    if reference_override is not None:
        config['teacher_reference_sampling']['max_response_tokens'] = reference_override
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
    assert plan['sv_reference_sampling']['max_tokens'] == (reference_override or 1024)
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


@pytest.mark.parametrize('single_gpu', [True, False])
def test_static_formal_preparation_routes_teacher_and_student(monkeypatch, single_gpu):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    launcher = importlib.import_module('run_opd')
    ablation = importlib.import_module('run_ablation')
    suffix = '' if single_gpu else '_5gpu'
    config = json.loads((ROOT / f'configs/opd/static_formal{suffix}.json').read_text())
    prep, command = launcher.static_preparation(config, '--check')
    assert prep['teacher_gpus'] == 1
    fallback = command[command.index('--gpu-ids') + 1]
    assert ablation.role_gpu_ids(prep, 'teacher', fallback) == '0'
    assert ablation.role_gpu_ids(prep, 'student', fallback) == ('0' if single_gpu else '1,2,3,4')
    if single_gpu:
        assert '--teacher-gpu-id' not in command
        assert prep['param_name'].endswith('_teacher_tp1_single_gpu')
        assert prep['input_data_dir'] == 'data/opd/ot3_n1024_all_train_seed42_v1'
    else:
        assert command[command.index('--teacher-gpu-id') + 1] == '0'
        assert prep['param_name'].endswith('_teacher_tp1')


@pytest.mark.parametrize('rollout_memory', [None, '0.92'])
@pytest.mark.parametrize('preset_suffix', ['', '_5gpu'])
def test_single_gpu_switch_isolates_run_and_disables_split_rollout(monkeypatch, rollout_memory, preset_suffix):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    launcher = importlib.import_module('run_opd')
    config = ROOT / f'configs/opd/dynamic_quick{preset_suffix}.json'
    run_name = json.loads(config.read_text())['run_name']
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    memory_args = ['--rollout-memory', rollout_memory] if rollout_memory is not None else []
    monkeypatch.setattr(sys, 'argv', ['run_opd', str(config), '--single-gpu', '0', '--check', *memory_args])
    monkeypatch.setattr(launcher, 'prepare', lambda **options: ROOT / 'src')
    captured = []
    monkeypatch.setattr(os, 'execve', lambda executable, command, env: captured.extend(command))

    launcher.main()

    assert captured[captured.index('--gpu-ids') + 1] == '0'
    assert captured[captured.index('--gpu-profile') + 1] == 'single-gpu-shared'
    if preset_suffix:
        run_name += '_single_gpu0_policy0'
    if rollout_memory is not None:
        run_name += f'_rollout{rollout_memory}'
        assert captured[captured.index('--rollout-memory') + 1] == rollout_memory
    else:
        assert '--rollout-memory' not in captured
    assert captured[captured.index('--run-name') + 1] == run_name
    assert '--split-a100-rollout' not in captured
    assert '--keep-teacher-resident' not in captured
    assert '--plan-only' in captured


def test_split_rollout_wires_into_pinned_verl_configuration(tmp_path):
    from dataclasses import replace
    from steer_opd.training.verl_entry import compose_verl

    preset = json.loads((ROOT / 'configs/opd/vanilla_quick_5gpu.json').read_text())
    preset['input_data_dir'] = 'data/opd/ot3_n1024_all_train_seed42_v1'
    path = tmp_path / 'vanilla_quick_5gpu.json'
    path.write_text(json.dumps(preset))
    packet = preview(path)
    plan, overrides = packet['plan'], packet['verl_overrides']
    settings = plan['settings']
    assert settings['gpu_profile'] == 'a100-4x3090'
    assert settings['teacher_gpu'] == 0 and settings['gpu_pool'] == [1, 2, 3, 4]
    assert settings['teacher_memory'] == 0.92
    assert overrides['trainer.n_gpus_per_node'] == 4
    assert overrides['actor_rollout_ref.actor.fsdp_config.offload_policy'] is True
    assert plan['student_rollout'] == {
        'routing': 'equal_question_split', 'scheduler_limits': 'vllm_defaults',
        'groups': [
            {'gpu_ids': [1, 2, 3, 4], 'dp': 4, 'tp': 1, 'routing': 'vllm_native'},
            {'gpu_ids': [0], 'dp': 1, 'tp': 1, 'shares_gpu_with': 'teacher'},
        ],
    }
    for limit in ('max_num_seqs', 'max_num_batched_tokens'):
        assert f'actor_rollout_ref.rollout.{limit}' not in overrides
    config = compose_verl(plan)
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
