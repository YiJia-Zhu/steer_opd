"""The online reference, teacher-space direction and batch routing of dynamic SV."""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch
from safetensors.torch import save_file

from steer_opd.resumable_core import ROOT
from test_scoring_request_arrays import packet


@pytest.fixture(scope='module')
def dynamic_src():
    return Path(subprocess.check_output(
        [sys.executable, 'scripts/prepare_training_runtime.py', '--dynamic-sv'],
        cwd=ROOT, text=True).strip())


def module(src, name):
    spec = importlib.util.spec_from_file_location(name, src / 'steer_opd/training' / f'{name}.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def fake_module(monkeypatch, name, **values):
    item = ModuleType(name)
    item.__dict__.update(values)
    monkeypatch.setitem(sys.modules, name, item)


@pytest.mark.parametrize('output_mask', [(True, True, True), (True, False, False), (False, True, False)])
def test_dense_linear_backward_matches_autograd(dynamic_src, output_mask):
    linear = module(dynamic_src, 'actor_linear_backward')
    rng = torch.Generator().manual_seed(42)
    inputs = torch.randn(2, 3, 4, generator=rng, dtype=torch.float64).transpose(0, 1).requires_grad_()
    weight = torch.randn(5, 4, generator=rng, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(5, generator=rng, dtype=torch.float64, requires_grad=True)
    grad_output = torch.randn(3, 2, 5, generator=rng, dtype=torch.float64)
    expected = torch.autograd.grad(torch.nn.functional.linear(inputs, weight, bias),
                                  (inputs, weight, bias), grad_output)
    actual = linear.dense_linear_backward(inputs, grad_output, weight, output_mask)
    for enabled, result, reference in zip(output_mask, actual, expected, strict=True):
        if enabled:
            torch.testing.assert_close(result, reference)
        else:
            assert result is None


def test_reference_generation_deduplicates_questions_and_preserves_order(dynamic_src, monkeypatch):
    dynamic = module(dynamic_src, 'dynamic_sv')
    rows = [{'question_id': q, 'question': q, 'prompt_token_ids': [token]}
            for q, token in [('b', 6), ('a', 5)] for _ in range(4)]
    groups = dynamic.group_rollouts(rows, batch_size=2, rollout_n=4)
    fake_module(monkeypatch, 'vllm', SamplingParams=NS)
    fake_module(monkeypatch, 'vllm.sampling_params', RequestOutputKind=NS(FINAL_ONLY='final'),
                RepetitionDetectionParams=NS)
    sampling = {'n': 1, 'temperature': 1., 'top_p': 1., 'top_k': -1,
                'presence_penalty': 2., 'seed': 42, 'max_tokens': 16}
    calls = []

    def generate(prompts, params, **opts):
        calls.append(prompts)
        assert opts['steering'] is False
        assert all(getattr(params, k) == v for k, v in sampling.items())
        assert params.repetition_detection.min_count == 8
        assert params.stop_token_ids == [1] and params.allowed_token_ids == [0, 1, 3]
        return [NS(prompt_token_ids=r['prompt_token_ids'],
                   outputs=[NS(text=f"Teacher {r['prompt_token_ids'][0]}")]) for r in prompts]

    codec = NS(eos={1}, valid_ids=[0, 1, 3], support_size=4)
    assert dynamic.generate_references(NS(generate=generate), codec, groups, sampling,
                                       max_model_len=40) == ['Teacher 6', 'Teacher 5']
    assert calls == [[{'prompt_token_ids': [6]}, {'prompt_token_ids': [5]}]]
    with pytest.raises(ValueError, match='rollouts'):
        dynamic.group_rollouts(rows[:-1], batch_size=2, rollout_n=4)
    rows[1] = dict(rows[1], prompt_token_ids=[5])
    with pytest.raises(ValueError, match='different prompts'):
        dynamic.group_rollouts(rows, batch_size=2, rollout_n=4)


def test_cached_teacher_rollouts_bind_question_and_content(dynamic_src, tmp_path):
    dynamic = module(dynamic_src, 'dynamic_sv')
    path = tmp_path / 'teacher_rollouts.json'
    rows = [{'id': qid, 'question': f'Question {qid}', 'text': f'Teacher {qid}',
             'model_content_id': 'teacher-content', 'steering': False} for qid in ('a', 'b')]
    path.write_text(json.dumps(rows))
    rollouts, sha256, model_id = dynamic.load_reference_rollouts(path)
    assert model_id == 'teacher-content'
    assert [dynamic.reference_text(rollouts, qid, f'Question {qid}') for qid in ('b', 'a')] == ['Teacher b', 'Teacher a']
    with pytest.raises(ValueError, match='Missing teacher rollout'):
        dynamic.reference_text(rollouts, 'c', 'Question c')
    with pytest.raises(ValueError, match='question text differs'):
        dynamic.reference_text(rollouts, 'b', 'Changed question')

    path.write_text(json.dumps([*rows, rows[0]]))
    with pytest.raises(ValueError, match='changed'):
        dynamic.load_reference_rollouts(path, expected_sha256=sha256)
    with pytest.raises(ValueError, match='Duplicate'):
        dynamic.load_reference_rollouts(path)


def test_directions_average_teacher_space_differences_per_question(dynamic_src):
    dynamic = module(dynamic_src, 'dynamic_sv')
    vectors = [torch.tensor([float(v), 6.]) for v in (2, 4, 6, 8, 1, 2, 4, 6, 8, 9)]
    # Student means are 5 and 5. Teacher means are 1 and 9, so differences cancel.
    tied = [vectors[:5], None, vectors[5:]]
    kwargs = dict(layer=29, alpha=.1)
    assert dynamic.direction_from_batch(tied, operator='slerp', **kwargs)[0] == {}
    paired = [vectors[:5], None, [*vectors[5:9], torch.tensor([3., 6.])]]
    result, summary = dynamic.direction_from_batch(paired, operator='slerp', **kwargs)
    assert summary == {'usable_questions': 2, 'raw_direction_norm': 3., 'injected': True}
    torch.testing.assert_close(result[29], torch.tensor([1., 0.]))
    result, _ = dynamic.direction_from_batch(paired, operator='additive', **kwargs)
    torch.testing.assert_close(result[29], torch.tensor([.3, 0.]))
    result_def, _ = dynamic.direction_from_batch(paired, operator='deficit_slerp', **kwargs)
    mu_t_b, mu_s_b = result_def[29]
    torch.testing.assert_close(mu_t_b, torch.tensor([2., 6.]))
    torch.testing.assert_close(mu_s_b, torch.tensor([5., 6.]))
    probe_def, ema_def, _ = dynamic.direction_from_probe(
        {'q1': torch.tensor([5., 6.]), 'q2': torch.tensor([5., 6.])},
        {'q1': torch.tensor([1., 6.]), 'q2': torch.tensor([3., 6.])},
        layer=35, operator='deficit_slerp', alpha=0.08,
    )
    torch.testing.assert_close(probe_def[35][0], torch.tensor([2., 6.]))
    torch.testing.assert_close(probe_def[35][1], torch.tensor([5., 6.]))
    torch.testing.assert_close(probe_def[35][1] - probe_def[35][0], ema_def)


def test_static_answer_pooling_reads_both_sets_in_one_teacher_call(dynamic_src, monkeypatch):
    dynamic = module(dynamic_src, 'dynamic_sv')
    group = [{'question': '题', 'source_token_ids': [i]} for i in (1, 2, 3, 4)]
    empty = [{'question': '空', 'source_token_ids': [0]}] * 4

    class TeacherTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == {'tokenize': False, 'add_generation_prompt': True, 'enable_thinking': False}
            return 'P:'

        def __call__(self, text, **kwargs):
            return {'input_ids': [ord(c) for c in text], 'offset_mapping': [(i, i+1) for i in range(len(text))]}

    def batch_decode(rows, **kwargs):
        assert kwargs == {'skip_special_tokens': True, 'clean_up_tokenization_spaces': False}
        return [f' {r[0]}xyz ' if r[0] else ' ' for r in rows]

    student = NS(batch_decode=batch_decode)
    engine = NS(llm_engine=NS(vllm_config=NS(scheduler_config=NS(max_num_batched_tokens=100))))
    calls = []

    def capture(llm, prompts, **opts):
        calls.append(prompts)
        assert llm is engine and 'prompt_logprobs' not in opts and opts['steering'] is False
        expected = ['P:1x', 'P:2x', 'P:3x', 'P:4x', 'P:Ta']
        assert prompts == [{'prompt_token_ids': [ord(c) for c in s]} for s in expected]
        assert all(spec.prompt_positions == [2, 3] for spec in opts['per_prompt_selects'])
        tokens = [p['prompt_token_ids'] for p in prompts]
        return NS(layer_ids=[29], outputs=[NS(prompt_token_ids=p) for p in tokens],
                  sample_positions=lambda _: [2, 3], sample_token_ids=lambda i: tokens[i][2:],
                  sample=lambda i: {29: torch.tensor([[i, 3.], [i + 2., 5.]], dtype=torch.bfloat16)})

    fake_module(monkeypatch, 'easysteer.capture', capture=capture)
    fake_module(monkeypatch, 'vllm.capture', SelectSpec=NS)
    reads = dynamic.capture_answer_means(engine, TeacherTokenizer(), student, [group, empty],
                                         [' Target ', 'yes'], layer=29, hidden_size=2, max_context_len=4)
    assert len(calls) == 1 and reads[1] is None
    torch.testing.assert_close(torch.stack(reads[0]), torch.tensor([[i, 4.] for i in range(1, 6)]))


def test_request_binds_dynamic_sv_to_the_current_step(dynamic_src, tmp_path):
    wire = module(dynamic_src, 'scoring_request')
    request = packet()
    for item in request['rows']:
        item['source']['dynamic_sv_step'] = 1
    first = wire.write_request(tmp_path, request)
    _, rows = wire.read_native_request(tmp_path, first['request_id'], 'plan42', 'teacher')
    assert [(r['question_id'], r['source_token_ids']) for r in rows] == [
        ('q1', item['source']['token_ids']) for item in request['rows']]
    assert all(r['question'] == '中文题目' for r in rows)
    second_request = deepcopy(request)
    for item in second_request['rows']:
        item['source']['dynamic_sv_step'] = 2
    second = wire.write_request(tmp_path, second_request)
    assert first['request_id'] != second['request_id']
    second_request['rows'][0]['source']['dynamic_sv_step'] = 1
    bad = wire.write_request(tmp_path, second_request)
    with pytest.raises(ValueError, match='mixes training steps'):
        wire.read_native_request(tmp_path, bad['request_id'], 'plan42', 'teacher')


@pytest.mark.parametrize('reference_override, expected_limit', [(None, 16384), (2048, 2048)])
def test_dynamic_preview_uses_step_zero_and_online_teacher_references(
        dynamic_src, reference_override, expected_limit, tmp_path):
    config = json.loads((ROOT / 'configs/ablation.json').read_text())
    config['training_input_data_dir'] = 'data/opd/ot3_n1024_all_train_seed42_v1'
    config['teacher_reference_sampling'] = {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'presence_penalty': 2.0}
    for role in ('student', 'teacher'):
        model = tmp_path / role
        model.mkdir()
        save_file({'weight': torch.zeros(1)}, model / 'model.safetensors')
        config[role] = str(model)
    config_path = tmp_path / 'ablation.json'
    config_path.write_text(json.dumps(config))
    command = [sys.executable, '-m', 'steer_opd.training.verl_entry', '--check', '--config', str(config_path)]
    if reference_override is not None:
        command += ['--reference-max-tokens', str(reference_override)]
    output = subprocess.check_output(command, cwd=ROOT, text=True,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(dynamic_src)})
    start = output.index('{\n  "plan"')
    plan = json.JSONDecoder().raw_decode(output[start:])[0]['plan']
    assert (plan['sv_mode'], plan['direction']) == ('dynamic', 'S-T')
    assert plan['sv_protocol'] == module(dynamic_src, 'dynamic_sv').PROTOCOL
    assert plan['phase_order'] == ['student_rollout', 'teacher_reference_generation', 'teacher_sv_capture',
                                   'dynamic_sv_teacher_scoring', 'student_update']
    assert plan['sv_reference_sampling'] == {'n': 1, 'temperature': 1., 'top_p': 1., 'top_k': -1,
                                               'presence_penalty': 2., 'seed': 42, 'max_tokens': expected_limit,
                                               'repetition_detection': {'min_pattern_size': 1, 'max_pattern_size': 64, 'min_count': 8}}
    assert f'_Tref{expected_limit}_' in plan['settings']['run_name']
    assert (plan['settings']['max_response_length'], plan['settings']['sv_max_context_len']) == (16384, 24575)
    assert plan['settings']['evaluation_max_response_length'] == 16384
    assert plan['settings']['sv_bank'] is None and plan['assets']['sv_bank_sha256'] is None
    assert (plan['settings']['train_batch_size'], plan['settings']['rollout_n']) == (32, 4)
    assert all(p.startswith(('data/opd/', 'assets/datasets/')) for p in plan['input_sha256'])
    assert plan['evaluation_response_format']


def test_probe_loaders_and_ema_direction(dynamic_src, tmp_path):
    dynamic = module(dynamic_src, 'dynamic_sv')
    probe_file = tmp_path / 'probe.json'
    probe_file.write_text(json.dumps({
        'items': [
            {'id': 'q1', 'question': '1+1?', 'gold': '2'},
            {'id': 'q2', 'question': '2+2?', 'gold': '4'},
        ]
    }))
    items, sha = dynamic.load_probe_set(probe_file)
    assert len(items) == 2 and items[0]['id'] == 'q1'
    with pytest.raises(ValueError, match='changed'):
        dynamic.load_probe_set(probe_file, expected_sha256='0' * 64)

    pool_file = tmp_path / 'pools.pt'
    torch.save({'teacher': {
        'q1': {33: torch.tensor([1.0, 0.0])},
        'q2': {'33': torch.tensor([1.0, 2.0])},
    }}, pool_file)
    pools, _ = dynamic.load_probe_teacher_pools(pool_file, layer=33)
    assert set(pools) == {'q1', 'q2'}

    stu1 = {'q1': torch.tensor([3.0, 0.0]), 'q2': torch.tensor([5.0, 2.0])}
    # diffs: [2, 0] and [4, 0] -> mean [3, 0]
    vecs1, d1, sum1 = dynamic.direction_from_probe(stu1, pools, layer=33, operator='slerp', alpha=0.05, ema_beta=0.85)
    assert sum1['usable_questions'] == 2 and sum1['injected'] is True and sum1['cos_raw_vs_prev'] is None
    torch.testing.assert_close(d1, torch.tensor([3.0, 0.0]))
    torch.testing.assert_close(vecs1[33], torch.tensor([1.0, 0.0]))

    stu2 = {'q1': torch.tensor([1.0, 4.0]), 'q2': torch.tensor([1.0, 6.0])}
    # diffs: [0, 4] and [0, 4] -> mean [0, 4]; EMA = 0.85*[3,0] + 0.15*[0,4] = [2.55, 0.60]
    vecs2, d2, sum2 = dynamic.direction_from_probe(
        stu2, pools, layer=33, operator='slerp', alpha=0.05, prev_direction=d1, ema_beta=0.85,
    )
    assert abs(sum2['cos_raw_vs_prev']) < 1e-6
    torch.testing.assert_close(d2, torch.tensor([2.55, 0.60]))
    torch.testing.assert_close(vecs2[33], d2 / d2.norm())


def test_build_probe_batch_fuses_and_slices_cleanly(dynamic_src):
    import numpy as np
    from verl import DataProto
    from steer_opd.generation_policy import PRESENCE_FIELD
    from steer_opd.training.rollout_seeds import SEED_FIELD

    dynamic = module(dynamic_src, 'dynamic_sv')
    train_batch = DataProto.from_dict(
        non_tensors={
            'raw_prompt': np.array([[{'role': 'user', 'content': 't1'}], [{'role': 'user', 'content': 't2'}]], dtype=object),
            'data_source': np.array(['steer_opd', 'steer_opd'], dtype=object),
            'ability': np.array(['math', 'math'], dtype=object),
            'reward_model': np.array([{'style': 'rule', 'ground_truth': ''}] * 2, dtype=object),
            'extra_info': np.array([{'question_id': 't1', 'question': 't1'}, {'question_id': 't2', 'question': 't2'}], dtype=object),
            'uid': np.array(['u1', 'u2'], dtype=object),
            SEED_FIELD: np.array([42, 43], dtype=np.int64),
            PRESENCE_FIELD: np.array([0.0, 0.0], dtype=np.float64),
        },
        meta_info={'global_steps': 1, 'validate': False},
    )
    probe_items = [{'id': 'p1', 'question': 'probe q1', 'gold': '1'}, {'id': 'p2', 'question': 'probe q2', 'gold': '2'}]
    pb = dynamic.build_probe_batch(train_batch, probe_items, step=1, base_seed=42, presence_penalty_val=0.0)
    fused = DataProto.concat([train_batch, pb])
    assert len(fused) == 4
    assert list(fused.non_tensor_batch['data_source']) == ['steer_opd', 'steer_opd', 'steer_opd', 'steer_opd']
    assert fused.slice(0, 2).non_tensor_batch['uid'].tolist() == ['u1', 'u2']
    assert fused.slice(2, 4).non_tensor_batch['extra_info'][0]['question_id'] == 'p1'


def test_self_contrastive_loss_and_masked_scoring(dynamic_src, monkeypatch, tmp_path):
    from steer_opd.resumable_core import digest
    from steer_opd.training.config import MASKED_QUESTION, TrainingLossConfig
    from steer_opd.training.losses import distillation_loss
    from steer_opd.training.self_contrastive import score_masked_teacher

    plan = {
        'source_token_ids': [10, 11, 12],
        'native_response_ids': {'student': [10, 11, 12], 'teacher': [20, 21]},
        'alignment_mask': [True, True, True],
        'units': [
            {'byte_start': 0, 'byte_end': 2, 'ranges': {'student': [0, 2], 'teacher': [0, 1]}, 'valid': True, 'reason': None},
            {'byte_start': 2, 'byte_end': 3, 'ranges': {'student': [2, 3], 'teacher': [1, 2]}, 'valid': True, 'reason': None},
        ],
    }
    plan['alignment_id'] = digest(plan)
    cfg = TrainingLossConfig(loss_type='self_contrastive_opd')
    s_lp = torch.tensor([-1.0, -2.0, -0.5], requires_grad=True)
    t_lp = torch.tensor([-0.4, -0.8])
    c_lp = torch.tensor([-1.4, -0.3])
    out = distillation_loss(plan, s_lp, t_lp, settings=cfg, contrastive_logps=c_lp)
    # unit 0: -0.4 - (-1.4) = +1.0 broadcast to student [0, 1]; unit 1: -0.8 - (-0.3) = -0.5 to student [2]
    torch.testing.assert_close(out.advantages, torch.tensor([1.0, 1.0, -0.5]))
    with pytest.raises(ValueError, match='contrastive_logps'):
        distillation_loss(plan, s_lp, t_lp, settings=cfg)

    calls = []
    def fake_score(engine, rows_in, specs, **kwargs):
        calls.append((rows_in, specs))
        return [{'sampled_logps': torch.tensor([-0.2, -0.3])} for _ in rows_in]

    fake_module(monkeypatch, 'steer_opd.easysteer_static', fixed_prefix_scores=fake_score)
    class FakeTok:
        def apply_chat_template(self, messages, **kwargs):
            assert MASKED_QUESTION in messages[0]['content']
            return [99, 100]
    rows = [{'id': 'r0', 'prompt_token_ids': [1, 2, 3], 'token_ids': [20, 21]},
            {'id': 'r1', 'prompt_token_ids': [4, 5], 'token_ids': []}]
    vals = score_masked_teacher(NS(), NS(tokenizer=FakeTok()), rows, [0], [rows[0]], tmp_path, 'req1')
    assert len(calls) == 1 and calls[0][1] == [False]
    assert calls[0][0][0]['prompt_token_ids'] == [99, 100]
    assert calls[0][0][0]['token_ids'] == [20, 21]
    torch.testing.assert_close(vals[0], torch.tensor([-0.2, -0.3]))
    assert vals[1].numel() == 0


def test_multilayer_probe_pools_and_directions(dynamic_src, tmp_path):
    dynamic = module(dynamic_src, 'dynamic_sv')
    pool_file = tmp_path / 'pools_multi.pt'
    torch.save({'teacher': {
        'q1': {31: torch.tensor([1.0, 0.0]), 35: torch.tensor([0.0, 1.0]), 39: torch.tensor([2.0, 0.0])},
        'q2': {31: torch.tensor([1.0, 2.0]), 35: torch.tensor([2.0, 1.0]), 39: torch.tensor([2.0, 2.0])},
    }}, pool_file)
    pools, _ = dynamic.load_probe_teacher_pools_multi(pool_file, layers=[31, 35, 39])
    assert set(pools) == {31, 35, 39}
    stu = {
        31: {'q1': torch.tensor([3.0, 0.0]), 'q2': torch.tensor([5.0, 2.0])},
        35: {'q1': torch.tensor([0.0, 3.0]), 'q2': torch.tensor([2.0, 5.0])},
        39: {'q1': torch.tensor([5.0, 0.0]), 'q2': torch.tensor([5.0, 2.0])},
    }
    vecs, ema, summary = dynamic.direction_from_probe_multi(
        stu, pools, layers=[31, 35, 39], operator='slerp', alpha=0.03, ema_beta=0.85,
    )
    assert set(vecs) == {31, 35, 39} and summary['layers'] == [31, 35, 39] and summary['injected'] is True
    torch.testing.assert_close(vecs[31], torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(vecs[35], torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(vecs[39], torch.tensor([1.0, 0.0]))
    assert set(ema) == {31, 35, 39}


def test_build_apply_gates_prefix_and_eos_protection(dynamic_src):
    dynamic = module(dynamic_src, 'dynamic_sv')
    eos = {99}
    # Legacy full-sequence mode
    assert dynamic.build_apply_gates([1, 2, 99], eos, apply_prefix_tokens=None) == [True, True, True]
    # Long response (>K): first K enabled, rest + terminal EOS disabled
    assert dynamic.build_apply_gates([1, 2, 3, 4, 99], eos, apply_prefix_tokens=2) == [True, True, False, False, False]
    # Short response (<=K) ending in EOS: terminal EOS MUST still be False!
    assert dynamic.build_apply_gates([1, 2, 99], eos, apply_prefix_tokens=256) == [True, True, False]
    # Short truncated response (<=K) WITHOUT EOS: all K non-EOS tokens enabled
    assert dynamic.build_apply_gates([1, 2, 3], eos, apply_prefix_tokens=256) == [True, True, True]
    with pytest.raises(ValueError, match='apply_prefix_tokens'):
        dynamic.build_apply_gates([1, 2], eos, apply_prefix_tokens=0)


def test_low_entropy_teacher_gates_and_request_roundtrip(dynamic_src, tmp_path):
    dynamic = module(dynamic_src, 'dynamic_sv')
    wire = module(dynamic_src, 'scoring_request')

    # 1. Bit-pack roundtrip across 0, 1, 7, 8, 9, 65 lengths
    for n in (0, 1, 7, 8, 9, 65):
        orig = [(i % 3 != 0) for i in range(n)]
        packed = dynamic.pack_bool_gates(orig)
        assert dynamic.unpack_bool_gates(packed, n) == orig

    # 2. Student Top-16 conditional entropy check
    sharp_lp = torch.full((1, 16), -50.0)
    sharp_lp[0, 0] = 0.0
    uniform_lp = torch.zeros((1, 16))
    h = dynamic.student_h16_from_top_logprobs(torch.cat([sharp_lp, uniform_lp], dim=0))
    assert h.shape == (2,) and h[0] < 1e-6 and abs(h[1] - torch.log(torch.tensor(16.0)).item()) < 1e-5

    # 3. 5 valid non-EOS spans + 1 invalid span + 1 terminal EOS span at q=0.80 (4 low -> True, 1 high -> False)
    # Student tokens: [0..5] (6 tokens); Teacher tokens: [10, 11, 12, 13, 14, 15, 16, 99] (8 tokens, 99 is EOS)
    alignment = {
        'source_token_ids': [1, 2, 3, 4, 5, 6],
        'native_response_ids': {'teacher': [10, 11, 12, 13, 14, 15, 16, 99]},
        'units': [
            {'valid': True, 'ranges': {'student': [0, 1], 'teacher': [0, 1]}},   # h=0.01 (low) -> True [0]
            {'valid': True, 'ranges': {'student': [1, 2], 'teacher': [1, 3]}},   # h=0.05 (low, 1:2 span) -> True [1,2]
            {'valid': True, 'ranges': {'student': [2, 3], 'teacher': [3, 4]}},   # h=0.10 (low) -> True [3]
            {'valid': True, 'ranges': {'student': [3, 4], 'teacher': [4, 5]}},   # h=1.60 (TOP-20% HIGH!) -> False [4]
            {'valid': True, 'ranges': {'student': [4, 5], 'teacher': [5, 6]}},   # h=0.02 (low) -> True [5]
            {'valid': False, 'ranges': {'student': [5, 5], 'teacher': [6, 7]}},  # invalid -> False [6]
            {'valid': True, 'ranges': {'student': [5, 6], 'teacher': [7, 8]}},   # EOS token 99 -> False [7]
        ],
    }
    student_h = [0.01, 0.05, 0.10, 1.60, 0.02, 0.00]
    gates = dynamic.build_low_entropy_teacher_gates(alignment, student_h, {99}, quantile=0.80)
    assert gates == [True, True, True, True, False, True, False, False]
    # build_apply_gates preserves precomputed_gates and enforces EOS=False
    assert dynamic.build_apply_gates([10, 11, 12, 13, 14, 15, 16, 99], {99}, precomputed_gates=gates) == gates

    # 4. Wire roundtrip through scoring_request
    request = packet()
    for item in request['rows']:
        item['source']['dynamic_sv_step'] = 1
        t_len = len(item['native']['teacher']['token_ids'])
        expected_g = [(idx % 2 == 0) for idx in range(t_len)]
        item['native']['teacher']['apply_gates_hex'] = dynamic.pack_bool_gates(expected_g)
    manifest = wire.write_request(tmp_path, request)
    _, out_rows = wire.read_native_request(tmp_path, manifest['request_id'], 'plan42', 'teacher')
    for r in out_rows:
        assert r['apply_gates'] == [(idx % 2 == 0) for idx in range(len(r['token_ids']))]


def test_math_token_protection_and_compass_orth_axes(dynamic_src, tmp_path):
    dynamic = module(dynamic_src, 'dynamic_sv')

    # 1. Math token protection: steer discourse/markdown style ('We', ' **'), protect digits/ops/LaTeX ('42', '=', '\\boxed')
    raw_lookup = {
        10: b'We',
        11: b' **',
        12: b'Step',
        13: b' 42',
        14: b' = ',
        15: b'\\boxed',
        16: b'Wait',
        99: b'<|im_end|>',
    }
    alignment = {
        'source_token_ids': [1, 2, 3, 4, 5, 6, 7],
        'native_response_ids': {'teacher': [10, 11, 12, 13, 14, 15, 16, 99]},
        'units': [
            {'valid': True, 'ranges': {'student': [0, 1], 'teacher': [0, 1]}},  # 'We' h=0.01 -> True
            {'valid': True, 'ranges': {'student': [1, 2], 'teacher': [1, 3]}},  # ' **Step' h=0.02 -> True
            {'valid': True, 'ranges': {'student': [2, 3], 'teacher': [3, 4]}},  # ' 42' h=0.01 (digit!) -> False
            {'valid': True, 'ranges': {'student': [3, 4], 'teacher': [4, 5]}},  # ' = ' h=0.01 (op!) -> False
            {'valid': True, 'ranges': {'student': [4, 5], 'teacher': [5, 6]}},  # '\\boxed' h=0.01 (latex!) -> False
            {'valid': True, 'ranges': {'student': [5, 6], 'teacher': [6, 7]}},  # 'Wait' h=1.80 (hi fork!) -> False
            {'valid': True, 'ranges': {'student': [6, 7], 'teacher': [7, 8]}},  # EOS 99 -> False
        ],
    }
    student_h = [0.01, 0.02, 0.01, 0.01, 0.01, 1.80, 0.0]
    gates = dynamic.build_low_entropy_teacher_gates(
        alignment, student_h, {99}, quantile=0.80, teacher_raw_bytes=raw_lookup, protect_math_tokens=True,
    )
    assert gates == [True, True, True, False, False, False, False, False]

    # 2. Compass scale-axis orthogonalization in direction_from_probe_multi
    axes_path = ROOT / '.runtime' / 'tmp_test_scale_axes.pt'
    axes_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.save({'all': {35: torch.tensor([2.0, 0.0, 0.0])}}, axes_path)
        rel_path = str(axes_path.relative_to(ROOT))
        axes, sha = dynamic.load_orth_axes_multi(rel_path, layers=[35])
        torch.testing.assert_close(axes[35], torch.tensor([1.0, 0.0, 0.0]))
        pools = {35: {'q1': torch.tensor([0.0, 0.0, 0.0]), 'q2': torch.tensor([0.0, 0.0, 0.0])}}
        stu = {35: {'q1': torch.tensor([3.0, 4.0, 0.0]), 'q2': torch.tensor([3.0, 4.0, 0.0])}}
        vecs, ema, summary = dynamic.direction_from_probe_multi(
            stu, pools, layers=[35], operator='slerp', alpha=0.05, ema_beta=0.85, orth_axes_by_layer=axes,
        )
        # Raw diff [3, 4, 0] projected orthogonal to [1, 0, 0] -> [0, 4, 0] -> unit [0, 1, 0], cos = 3/5 = 0.6
        torch.testing.assert_close(vecs[35], torch.tensor([0.0, 1.0, 0.0]))
        assert abs(summary['per_layer']['35']['cos_raw_vs_orth_axis'] - 0.6) < 1e-6
    finally:
        axes_path.unlink(missing_ok=True)


def test_zeroleak_sv_offload_and_per_question_directions(dynamic_src):
    from steer_opd.resumable_core import digest
    dynamic = module(dynamic_src, 'dynamic_sv')
    losses = module(dynamic_src, 'losses')

    # 1. Zero-KV-leakage sign-preserving SV style offloading inside distillation_loss
    # Unit 0: style token (student [0, 2], teacher [0, 1]): A0 = -0.4 - (-1.0) = +0.6; steered = -0.55 -> dSV = -0.15 (opposes +0.6!)
    #   With gamma=2.0 -> +0.6 - 2.0 * 0.15 = +0.3 (shrunk toward 0, never flips sign)
    # Unit 1: protected math/fork token (student [2, 3], teacher [1, 2]): A0 = -0.2 - (-1.2) = +1.0; style_mask=False -> +1.0 (0% washout!)
    # Unit 2: style token where SV agrees with A0 (student [3, 4], teacher [2, 3]): A0 = -2.0 - (-0.5) = -1.5; steered = -2.2 -> dSV = -0.2 (same sign!)
    #   relief = 0 -> -1.5 preserved 100%!
    plan = {
        'source_token_ids': [10, 11, 12, 13],
        'native_response_ids': {'student': [10, 11, 12, 13], 'teacher': [20, 21, 22]},
        'alignment_mask': [True, True, True, True],
        'units': [
            {'byte_start': 0, 'byte_end': 2, 'ranges': {'student': [0, 2], 'teacher': [0, 1]}, 'valid': True, 'reason': None},
            {'byte_start': 2, 'byte_end': 3, 'ranges': {'student': [2, 3], 'teacher': [1, 2]}, 'valid': True, 'reason': None},
            {'byte_start': 3, 'byte_end': 4, 'ranges': {'student': [3, 4], 'teacher': [2, 3]}, 'valid': True, 'reason': None},
        ],
    }
    plan['alignment_id'] = digest(plan)
    s_mask = dynamic.build_student_style_mask(plan, [True, False, True])
    assert s_mask == [True, True, False, True]
    s_lp = torch.tensor([-1.0, -1.0, -1.2, -0.5], requires_grad=True)
    t_raw = torch.tensor([-0.4, -0.2, -2.0])
    t_steered = torch.tensor([-0.55, -0.9, -2.2])
    out = losses.distillation_loss(
        plan, s_lp, t_raw, steered_teacher_logps=t_steered, style_mask=s_mask, zeroleak_gamma=2.0,
    )
    torch.testing.assert_close(out.advantages, torch.tensor([0.3, 0.3, 1.0, -1.5]))

    # Clamp check: large gamma=10.0 shrinks style unit 0 to exactly 0.0, NEVER flipping sign to negative!
    out_clamped = losses.distillation_loss(
        plan, s_lp, t_raw, steered_teacher_logps=t_steered, style_mask=s_mask, zeroleak_gamma=10.0,
    )
    torch.testing.assert_close(out_clamped.advantages, torch.tensor([0.0, 0.0, 1.0, -1.5]))

    # 2. Per-question shrinkage SV directions
    groups = [[{'question_id': 'qA'}], [{'question_id': 'qB'}]]
    # qA diff = [4, 0], qB diff = [0, 4] -> global = [2, 2]
    paired = [
        [torch.tensor([4.0, 0.0]), torch.tensor([0.0, 0.0])],
        [torch.tensor([0.0, 4.0]), torch.tensor([0.0, 0.0])],
    ]
    by_q, g_vec, p_sum = dynamic.per_question_directions_from_batch(
        groups, paired, layer=35, operator='slerp', alpha=0.08, shrinkage=0.5,
    )
    assert p_sum['per_question'] is True and set(by_q) == {'qA', 'qB'}
    assert by_q['qA'][35][0] > by_q['qA'][35][1]
    assert by_q['qB'][35][1] > by_q['qB'][35][0]
    assert abs(float(by_q['qA'][35].norm()) - 1.0) < 1e-6


def test_student_side_sv_baseline_offloading(dynamic_src):
    from steer_opd.resumable_core import digest
    dynamic = module(dynamic_src, 'dynamic_sv')
    losses = module(dynamic_src, 'losses')

    # 1. Student low-entropy gate + math protection + EOS protection
    raw_s = {1: b'We', 2: b' 42', 3: b' are', 4: b'Suppose', 99: b'<|im_end|>'}
    s_gates = dynamic.build_low_entropy_student_gates(
        [1, 2, 3, 4, 99], [0.01, 0.01, 0.02, 1.50, 0.0], {99},
        quantile=0.75, student_raw_bytes=raw_s, protect_math_tokens=True,
    )
    assert s_gates == [True, False, True, False, False]

    # 2. Student-side style-offloaded baseline in distillation_loss:
    # A = mean_span(log T) - (mean_span(log S_k) + [mean_span(log S0_steered) - mean_span(log S0_raw)])
    plan = {
        'source_token_ids': [10, 11],
        'native_response_ids': {'student': [10, 11], 'teacher': [20, 21]},
        'alignment_mask': [True, True],
        'units': [
            {'byte_start': 0, 'byte_end': 2, 'ranges': {'student': [0, 1], 'teacher': [0, 1]}, 'valid': True, 'reason': None},
            {'byte_start': 2, 'byte_end': 4, 'ranges': {'student': [1, 2], 'teacher': [1, 2]}, 'valid': True, 'reason': None},
        ],
    }
    plan['alignment_id'] = digest(plan)
    # Token 0 (Qwen3 style word): T=-1.2, S_k=-0.4 (vanilla A=-0.8); steering S0 toward T shifts S0 from -0.4 -> -1.0 (delta=-0.6)
    #   Offloaded A = -1.2 - (-0.4 + (-0.6)) = -0.2 (75% style penalty offloaded!)
    # Token 1 (reasoning fork): T=-0.3, S_k=-1.1 (vanilla A=+0.8); S0_steered == S0_raw == -1.0 (delta=0.0)
    #   Offloaded A = +0.8 (100% preserved!)
    s_k = torch.tensor([-0.4, -1.1], requires_grad=True)
    t_raw = torch.tensor([-1.2, -0.3])
    s0_raw = torch.tensor([-0.4, -1.0])
    s0_steered = torch.tensor([-1.0, -1.0])
    out = losses.distillation_loss(
        plan, s_k, t_raw, student_anchor_logps=s0_raw, steered_student_logps=s0_steered,
    )
    torch.testing.assert_close(out.advantages, torch.tensor([-0.2, 0.8]))


def test_v5_frozen_crossfamily_bicomp_and_style_anchor(dynamic_src, tmp_path):
    from steer_opd.resumable_core import digest
    dynamic = module(dynamic_src, 'dynamic_sv')
    losses = module(dynamic_src, 'losses')
    vplan = module(dynamic_src, 'verl_plan')

    # 1. Discourse-boundary gate: triggers within 2 BPE tokens after '\n' or '.', never on EOS
    raw_t = {
        10: b'Let',      # idx 0 (start of answer -> prev1=b'\n') -> True
        11: b' x',       # idx 1 (prev1=b'Let', prev2=b'') -> False
        12: b' = 5.',    # idx 2 (period inside token 12, prev1=b' x') -> False
        13: b' Wait',    # idx 3 (prev1 has '.') -> True!
        14: b'\n\n',     # idx 4 (prev1=b' Wait') -> False
        15: b'Therefore',# idx 5 (prev1 has '\n') -> True!
        16: b',',        # idx 6 (prev2 has '\n') -> True!
        17: b' x=5',     # idx 7 (prev1=',', prev2='Therefore') -> False!
        99: b'<|im_end|>',# idx 8 (EOS) -> False!
    }
    t_ids = [10, 11, 12, 13, 14, 15, 16, 17, 99]
    bnd = dynamic.build_discourse_boundary_teacher_gates(t_ids, {99}, raw_t)
    assert bnd == [True, False, False, True, False, True, True, False, False]
    # Late newline-only gate (bicomp_spta_late): ignores idx < min_position, ignores '.', ignores prev2='\n'
    bnd_late = dynamic.build_discourse_boundary_teacher_gates(t_ids, {99}, raw_t, min_position=4, newline_only=True)
    assert bnd_late == [False, False, False, False, False, True, False, False, False]

    # 2. Frozen Clean-64 bank loader & BiComp vector materialization (Slerp & DeficitSlerp & SPTA-Late)
    bank_rel = 'outputs/step_6_summary/p0_v2/s0_v2/pools/v5_crossfamily_sv/bank.pt'
    bank_by_l, sha = dynamic.load_frozen_crossfamily_bank(bank_rel, layers=[35])
    assert 35 in bank_by_l and len(sha) == 64
    # Orthogonalization check: v_disc_orth _|_ v_open
    dot_orth = float(torch.dot(bank_by_l[35]['v_open'], bank_by_l[35]['v_disc_orth']).item())
    assert abs(dot_orth) < 1e-5
    c1, second, s_meta = dynamic.frozen_crossfamily_vectors(
        bank_by_l, variant='bicomp_bnd', operator='slerp', alpha=0.05, disc_alpha=0.06,
    )
    assert s_meta['injected'] is True and second is not None
    comp1_op, c2, comp2_op, c2_alpha = second
    assert (comp1_op, comp2_op, c2_alpha) == ('slerp', 'slerp', 0.06)
    torch.testing.assert_close(c1[35], bank_by_l[35]['v_open'])
    torch.testing.assert_close(c2[35], bank_by_l[35]['v_disc_orth'])

    c1_sl, second_sl, meta_sl = dynamic.frozen_crossfamily_vectors(
        bank_by_l, variant='bicomp_spta_late', operator='slerp', alpha=0.05, disc_alpha=0.045,
    )
    assert meta_sl['variant'] == 'bicomp_spta_late' and second_sl[3] == 0.045
    torch.testing.assert_close(c1_sl[35], bank_by_l[35]['v_spta'])
    assert abs(float(torch.dot(c1_sl[35], second_sl[1][35]).item())) < 1e-5
    assert abs(float(second_sl[1][35].norm().item()) - 1.0) < 1e-5

    c1_def, second_def, _ = dynamic.frozen_crossfamily_vectors(
        bank_by_l, variant='bicomp_def', operator='slerp', alpha=0.14, disc_alpha=0.12,
    )
    assert second_def[0] == 'deficit_slerp' and isinstance(c1_def[35], tuple) and isinstance(second_def[1][35], tuple)

    # 3. Cross-family SV-gate-restricted student Step-0 anchor in distillation_loss
    plan = {
        'source_token_ids': [10, 11],
        'native_response_ids': {'student': [10, 11], 'teacher': [20, 21]},
        'alignment_mask': [True, True],
        'units': [
            {'byte_start': 0, 'byte_end': 2, 'ranges': {'student': [0, 1], 'teacher': [0, 1]}, 'valid': True, 'reason': None},
            {'byte_start': 2, 'byte_end': 4, 'ranges': {'student': [1, 2], 'teacher': [1, 2]}, 'valid': True, 'reason': None},
        ],
    }
    plan['alignment_id'] = digest(plan)
    # Token 0: cross-family boundary ('Wait') where style_mask=True; S_k drifted up from S0 (-2.0 -> -1.0, drift=+1.0)
    #   Base A = -0.8 - (-1.0) = +0.2; with style_anchor_coef=0.4 -> +0.2 - 0.4 * (+1.0) = -0.2 (suppresses Wait drift!)
    # Token 1: high-entropy math reasoning fork where style_mask=False; S_k changed (-1.5 -> -0.5, drift=+1.0)
    #   Base A = -0.2 - (-0.5) = +0.3; style_mask=False -> +0.3 (ZERO damping on math learning!)
    s_k = torch.tensor([-1.0, -0.5], requires_grad=True)
    t_steered = torch.tensor([-0.8, -0.2])
    s0_anchor = torch.tensor([-2.0, -1.5])
    out_anc = losses.distillation_loss(
        plan, s_k, t_steered, student_anchor_logps=s0_anchor,
        style_mask=[True, False], style_anchor_coef=0.4,
    )
    torch.testing.assert_close(out_anc.advantages, torch.tensor([-0.2, 0.3]))
    torch.testing.assert_close(out_anc.student_displacement, torch.tensor([1.0, 0.0]))

    # 4. End-to-end run_opd.py --check on V5 BiComp + Cosine LR + Style-Anchor + SPTA-Late configs (including Hydra compose_verl)
    for cfg_rel, expect_cosine, expect_variant, expect_disc_a, expect_anchor, expect_maskrep in (
        ('configs/opd/v5_quick_bicomp_l35_open005_disc006_lowent80.json', False, 'bicomp_bnd', 0.06, False, False),
        ('configs/opd/v5_quick_scale4_cos75e7_bicomp_anchor035.json', True, 'bicomp_bnd', 0.06, True, True),
        ('configs/opd/v5_2_quick_scale4_cos75e7_bicomp_spta_late_l35.json', True, 'bicomp_spta_late', 0.045, False, True),
    ):
        output = subprocess.check_output(
            [sys.executable, 'scripts/run_opd.py', cfg_rel, '--check'],
            cwd=ROOT, text=True,
            env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': f"{ROOT / 'src'}:{ROOT / 'scripts'}"},
        )
        payload = json.JSONDecoder().raw_decode(output[output.index('{\n  "plan"'):])[0]
        built_plan, ov = payload['plan'], payload['verl_overrides']
        assert built_plan['sv_protocol'] == dynamic.FROZEN_CF_PROTOCOL
        assert built_plan['phase_order'] == [
            'student_rollout', 'frozen_clean64_bank_lookup', 'dynamic_sv_teacher_scoring', 'student_update'
        ]
        assert built_plan['sv_frozen_bank']['variant'] == expect_variant
        assert built_plan['sv_frozen_bank']['disc_alpha'] == expect_disc_a
        assert built_plan['settings']['mask_repetitive_suffix'] is expect_maskrep
        if expect_cosine:
            assert ov['actor_rollout_ref.actor.optim.lr_scheduler_type'] == 'cosine'
            assert ov['actor_rollout_ref.actor.optim.total_training_steps'] == 4
            assert ov['actor_rollout_ref.actor.optim.min_lr_ratio'] == 0.1
        else:
            assert ov['actor_rollout_ref.actor.optim.lr_scheduler_type'] == 'constant'
        if expect_anchor:
            assert built_plan['sv_style_anchor'] == {'coef': 0.35}
        else:
            assert 'sv_style_anchor' not in built_plan

    # 5. Repetitive suffix masking: preserves clean math prefix and normal EOS, masks all periodic tail copies
    eos_ids = {99}
    # Normal EOS even with repeated numbers inside answer -> keep full length
    assert dynamic.repetitive_suffix_keep_length([1, 2, 2, 2, 2, 2, 2, 2, 2, 99], eos_ids, sampled_stop_id=99) == 10
    # Non-EOS truncated without 8x suffix repeat -> keep full length
    assert dynamic.repetitive_suffix_keep_length([1, 2, 3, 4, 5, 6], eos_ids, sampled_stop_id=None) == 6
    # Non-EOS with clean prefix [10, 20, 30] + 10 repeats of [7, 8] -> keep=3 (all 20 repeated suffix tokens masked!)
    looped = [10, 20, 30] + [7, 8] * 10
    assert dynamic.repetitive_suffix_keep_length(looped, eos_ids, sampled_stop_id=None) == 3
    resp_mask = torch.ones((2, 25), dtype=torch.long)
    rows_rep = [
        {'token_ids': [10, 20, 99], 'sampled_stop_id': 99},
        {'token_ids': looped, 'sampled_stop_id': None},
    ]
    t_masks, rep_stats = dynamic.build_repetitive_suffix_masks(resp_mask, rows_rep, eos_ids)
    assert rep_stats['masked_trajectories'] == 1 and rep_stats['masked_tokens'] == 20
    assert t_masks[0, :3].all()
    assert t_masks[1, :3].all() and not t_masks[1, 3:23].any()


def test_v5_3_kv_steered_sv_tangent_and_peaked_multilayer(dynamic_src):
    from steer_opd.resumable_core import digest
    dynamic = module(dynamic_src, 'dynamic_sv')
    losses = module(dynamic_src, 'losses')

    # 5 aligned 1:1 spans testing every branch of KV-steered SV-tangent calibration:
    # Span 0 (Low-H_S style phrase): S=-0.10, T_raw=-0.50 (A_raw=-0.40), T_steer=-0.40 (A_steer=-0.30, dSV=+0.10)
    #   gamma=2.5 -> 1+gamma=3.5 -> -1 * max(0, 0.40 - 3.5*0.10) = -0.05 (87.5% cross-family style penalty offloaded!)
    # Span 1 (Low-H_S tiny style gap crossed zero): S=-0.10, T_raw=-0.14 (A_raw=-0.04), T_steer=-0.08 (A_steer=+0.02, dSV=+0.06)
    #   Zero-crossing clamp -> 0.0 (never overshoots across zero to +0.02!)
    # Span 2 (Low-H_S severe math error '2+3=6'): S=-0.10, T_raw=-5.30 (A_raw=-5.20), T_steer=-4.60 (A_steer=-4.50 < -2.0)
    #   Severe error floor -> -4.50 preserved 100%!
    # Span 3 (Low-H_S late concluding phrase where opening SV pushed further negative):
    #   S=-0.20, T_raw=-1.10 (A_raw=-0.90), T_steer=-1.25 (A_steer=-1.05, dSV=-0.15, relief=-0.15 <= 0)
    #   One-sided alignment guard -> reverts to A_raw = -0.90!
    # Span 4 (High-H_S reasoning fork / EOS, style_mask=False):
    #   S=-1.20, T_raw=-0.60, T_steer=-0.30 (A_steer=+0.90)
    #   Outside style_mask -> keeps 100% KV-steered A_steer = +0.90!
    plan = {
        'source_token_ids': [10, 11, 12, 13, 14],
        'native_response_ids': {'student': [10, 11, 12, 13, 14], 'teacher': [20, 21, 22, 23, 24]},
        'alignment_mask': [True, True, True, True, True],
        'units': [
            {'byte_start': i, 'byte_end': i + 1, 'ranges': {'student': [i, i + 1], 'teacher': [i, i + 1]}, 'valid': True, 'reason': None}
            for i in range(5)
        ],
    }
    plan['alignment_id'] = digest(plan)
    s_lp = torch.tensor([-0.10, -0.10, -0.10, -0.20, -1.20], requires_grad=True)
    t_steered = torch.tensor([-0.40, -0.08, -4.60, -1.25, -0.30])
    t_raw = torch.tensor([-0.50, -0.14, -5.30, -1.10, -0.60])
    s_mask = [True, True, True, True, False]

    out = losses.distillation_loss(
        plan, s_lp, t_steered, raw_teacher_logps=t_raw,
        style_mask=s_mask, tangent_gamma=2.5, tangent_err_floor=2.0,
    )
    torch.testing.assert_close(out.advantages, torch.tensor([-0.05, 0.0, -4.50, -0.90, 0.90]), atol=1e-6, rtol=1e-6)

    # End-to-end run_opd.py --check on V5-3 (L35 + SV-Tangent) and V5-4 (Peaked Full-Attn [31,35] + SV-Tangent)
    for cfg_rel, expect_layers, expect_alphas in (
        ('configs/opd/v5_3_quick_scale4_cos60e7_probe64_pref512_l35_lowent80_tangent25_maskrep.json', None, None),
        ('configs/opd/v5_4_quick_scale4_cos60e7_probe64_pref512_fullattn31_35_peaked_lowent80_tangent25_maskrep.json', [31, 35], [0.015, 0.045]),
    ):
        output = subprocess.check_output(
            [sys.executable, 'scripts/run_opd.py', cfg_rel, '--check'],
            cwd=ROOT, text=True,
            env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': f"{ROOT / 'src'}:{ROOT / 'scripts'}"},
        )
        payload = json.JSONDecoder().raw_decode(output[output.index('{\n  "plan"'):])[0]
        built_plan, ov = payload['plan'], payload['verl_overrides']
        assert built_plan['sv_protocol'] == dynamic.PROBE_PROTOCOL
        assert built_plan['sv_probe']['prefix_tokens'] == 512
        assert built_plan['sv_probe']['tangent_gamma'] == 2.5
        assert built_plan['sv_probe']['tangent_err_floor'] == 2.0
        assert built_plan['settings']['mask_repetitive_suffix'] is True
        assert ov['actor_rollout_ref.actor.optim.lr_scheduler_type'] == 'cosine'
        assert ov['actor_rollout_ref.actor.optim.min_lr_ratio'] == 0.48
        if expect_layers is not None:
            assert built_plan['sv_probe']['layers'] == expect_layers
            assert built_plan['sv_probe']['layer_alphas'] == expect_alphas

    # V5-4 Equal-Depth Online+Late-Newline Phase-Decoupled BiComp check
    eq_bank_rel = 'outputs/step_6_summary/p0_v2/s0_v2/pools/v5_eqdepth_crossfamily_sv/bank_eqdepth.pt'
    disc_by_l, eq_sha = dynamic.load_eqdepth_disc_directions(eq_bank_rel, layers=[31, 35])
    assert set(disc_by_l) == {31, 35} and len(eq_sha) == 64
    fake_open = {35: torch.randn_like(disc_by_l[35])}
    fake_open[35] = fake_open[35] / fake_open[35].norm()
    orth_d = dynamic.orthogonalize_disc_directions({35: disc_by_l[35]}, fake_open)
    assert abs(float(torch.dot(orth_d[35], fake_open[35]).item())) < 1e-5
    assert abs(float(orth_d[35].norm().item()) - 1.0) < 1e-5

    out_v54 = subprocess.check_output(
        [sys.executable, 'scripts/run_opd.py',
         'configs/opd/v5_4_quick_scale4_cos60e7_probe64_eqbi1536_l35_005_005_maskrep.json', '--check'],
        cwd=ROOT, text=True,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': f"{ROOT / 'src'}:{ROOT / 'scripts'}"},
    )
    p54 = json.JSONDecoder().raw_decode(out_v54[out_v54.index('{\n  "plan"'):])[0]['plan']
    assert p54['sv_probe']['apply_prefix_tokens'] == 1536
    assert p54['sv_probe']['eqdepth_disc_bank'] == eq_bank_rel
    assert p54['sv_probe']['disc_alpha'] == 0.05
    assert p54['sv_probe']['disc_min_position'] == 1536
    assert p54['settings']['mask_repetitive_suffix'] is True

    # V5-6 Short-stutter periodic loop suffix detection (strictly w <= 64, >=8x) & loop-depoisoned Low-H_S gate test
    eos_ids = {99}
    clean_pref = list(range(100, 120))
    short_stutter = list(range(200, 212))  # w=12 (<=64), 8 repeats
    long_block = list(range(500, 800))     # w=300 (>64), kept unmasked to preserve reverse-KL negative loop brake!
    assert dynamic.repetitive_suffix_keep_length(clean_pref + short_stutter * 8, eos_ids) == len(clean_pref)
    assert dynamic.repetitive_suffix_keep_length(clean_pref + long_block * 2, eos_ids) == len(clean_pref) + 600
    assert dynamic.repetitive_suffix_keep_length(clean_pref + short_stutter * 8 + [99], eos_ids, sampled_stop_id=99) == 117

    # Verify Low-H_S quantile de-poisoning on a 5-span genuine prefix + 15-span zero-entropy copy-loop tail:
    # Genuine prefix entropies: [0.10, 0.20, 0.30, 0.40, 1.50] -> q=0.80 steers 4/5 genuine spans ([T, T, T, T, F])
    # With 15 zero-entropy loop spans appended and NO max_student_pos, q=0.80 across 20 spans drops to ~0.12 (only 1/5 steered!)
    # With max_student_pos=5, exact 4/5 genuine spans are steered and all 15 loop spans remain False!
    loop_align = {
        'source_token_ids': list(range(20)),
        'native_response_ids': {'student': list(range(20)), 'teacher': list(range(20))},
        'units': [
            {'valid': True, 'ranges': {'student': [i, i + 1], 'teacher': [i, i + 1]}}
            for i in range(20)
        ],
    }
    h16_looped = [0.10, 0.20, 0.30, 0.40, 1.50] + [0.0] * 15
    poisoned_g = dynamic.build_low_entropy_teacher_gates(loop_align, h16_looped, eos_ids, quantile=0.80)
    assert sum(poisoned_g[:5]) == 1  # Starved without max_student_pos!
    clean_g = dynamic.build_low_entropy_teacher_gates(
        loop_align, h16_looped, eos_ids, quantile=0.80, max_student_pos=5
    )
    assert clean_g[:5] == [True, True, True, True, False]
    assert clean_g[5:] == [False] * 15


def test_v5_7_online_equal_depth_openclose_2d_pools(dynamic_src, monkeypatch, tmp_path):
    dynamic = module(dynamic_src, 'dynamic_sv')

    # 1. Create synthetic 2D [L_T, H=2] teacher token_states.pt (q1 disjoint L_S=10, L_T=14; q2 overlapping L_S=5, L_T=4)
    t_q1 = torch.arange(28, dtype=torch.float32).reshape(14, 2).to(torch.bfloat16)
    t_q2 = (torch.arange(8, dtype=torch.float32).reshape(4, 2) + 100.0).to(torch.bfloat16)
    pool_file = tmp_path / 'token_states.pt'
    torch.save({
        'q1': {35: t_q1},
        'q2': {35: t_q2},
    }, pool_file)
    pools_by_l, sha = dynamic.load_probe_teacher_pools_multi(pool_file, layers=[35])
    assert dynamic.is_sequence_probe_pools(pools_by_l) is True
    assert pools_by_l[35]['q1'].shape == (14, 2) and pools_by_l[35]['q2'].shape == (4, 2)

    # 2. Stub prompt_text, encode_answer, and easysteer capture to verify exact k_eq = min(L_S, L_T) Open+Close50 slices
    monkeypatch.setattr(dynamic, 'prompt_text', lambda tok, q, enable_thinking=False: f'P:{q}')
    fake_toks = {
        'A1': list(range(10, 20)),   # L_S=10 vs L_T=14 -> k_eq=10; prefix_tokens=4, close_tokens=3 -> [0..4) U [7..10)
        'A2': list(range(50, 55)),   # L_S=5  vs L_T=4  -> k_eq=4;  prefix_tokens=4, close_tokens=3 -> [0..4) U [1..4) (overlapping!)
    }

    def fake_encode(tok, prompt, text, max_ctx):
        p_ids = [1, 2]
        r_ids = fake_toks[text]
        return {'prompt_ids': p_ids, 'response_ids': r_ids, 'input_ids': p_ids + r_ids}

    monkeypatch.setattr(dynamic, 'encode_answer', fake_encode)

    def fake_capture(engine, reqs, *, layers, per_prompt_selects, **kwargs):
        outs = []
        samples = []
        for req, sel in zip(reqs, per_prompt_selects, strict=True):
            ptoks = list(req['prompt_token_ids'])
            pos = list(sel.prompt_positions)
            outs.append(NS(prompt_token_ids=ptoks))
            # Student hidden state at absolute position p is [10*p, 10*p + 1]
            st = torch.tensor([[10.0 * p, 10.0 * p + 1.0] for p in pos], dtype=torch.bfloat16)
            samples.append((pos, [ptoks[p] for p in pos], {35: st}))

        class Res:
            layer_ids = list(layers)
            outputs = outs
            def sample_positions(self, i): return samples[i][0]
            def sample_token_ids(self, i): return samples[i][1]
            def sample(self, i): return samples[i][2]
        return Res()

    class FakeSelectSpec:
        def __init__(self, prompt_positions):
            self.prompt_positions = list(prompt_positions)

    fake_module(monkeypatch, 'easysteer.capture', capture=fake_capture)
    fake_module(monkeypatch, 'vllm.capture', SelectSpec=FakeSelectSpec)
    fake_engine = NS(llm_engine=NS(vllm_config=NS(scheduler_config=NS(max_num_batched_tokens=16384))))
    records = [
        {'question_id': 'q1', 'question': 'Q1', 'text': 'A1'},
        {'question_id': 'q2', 'question': 'Q2', 'text': 'A2'},
    ]
    s_means, t_means = dynamic.capture_probe_student_means_multi(
        fake_engine, None, records, layers=[35], hidden_size=2, max_context_len=1024,
        prefix_tokens=4, teacher_pools_by_layer=pools_by_l, close_tokens=3, return_teacher_means=True,
    )
    # Exact ground truth for q1 (k_eq=10, prompt_len=2 -> response pos 2..11):
    #   open offsets 0..4 (abs pos 2..5), close offsets 7..10 (abs pos 9..11)
    s_q1_full = torch.tensor([[10.0 * (2 + j), 10.0 * (2 + j) + 1.0] for j in range(10)])
    exp_s_q1 = 0.5 * s_q1_full[:4].mean(0) + 0.5 * s_q1_full[7:10].mean(0)
    exp_t_q1 = 0.5 * t_q1[:4].float().mean(0) + 0.5 * t_q1[7:10].float().mean(0)
    torch.testing.assert_close(s_means[35]['q1'], exp_s_q1)
    torch.testing.assert_close(t_means[35]['q1'], exp_t_q1)

    # Exact ground truth for q2 (L_S=5 truncated strictly to k_eq=4! open 0..4, close 1..4 overlapping):
    s_q2_full = torch.tensor([[10.0 * (2 + j), 10.0 * (2 + j) + 1.0] for j in range(4)])
    exp_s_q2 = 0.5 * s_q2_full[:4].mean(0) + 0.5 * s_q2_full[1:4].mean(0)
    exp_t_q2 = 0.5 * t_q2[:4].float().mean(0) + 0.5 * t_q2[1:4].float().mean(0)
    torch.testing.assert_close(s_means[35]['q2'], exp_s_q2)
    torch.testing.assert_close(t_means[35]['q2'], exp_t_q2)

    # End-to-end run_opd.py --check on real V5-7 config with 64-question 2D token_states.pt + style_anchor_coef=0.20
    out_v57 = subprocess.check_output(
        [sys.executable, 'scripts/run_opd.py',
         'configs/opd/v5_7_quick_scale4_cos58e7_probe64_eqoc50_l35_lowent80_anc020_maskrep.json', '--check'],
        cwd=ROOT, text=True,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': f"{ROOT / 'src'}:{ROOT / 'scripts'}"},
    )
    p57 = json.JSONDecoder().raw_decode(out_v57[out_v57.index('{\n  "plan"'):])[0]['plan']
    assert p57['sv_probe']['teacher_pools'].endswith('v5_7_eqdepth_openclose_teacher/token_states.pt')
    assert p57['sv_probe']['prefix_tokens'] == 512
    assert p57['sv_style_anchor'] == {'coef': 0.2}
    assert p57['settings']['mask_repetitive_suffix'] is True


def test_inbatch_positive_only_default_and_teacher_cache(dynamic_src, monkeypatch, tmp_path):
    dynamic = module(dynamic_src, 'dynamic_sv')
    wire = module(dynamic_src, 'scoring_request')

    # 1. DAPO input_data_dir auto-resolves saved DAPO teacher rollouts when present
    if (ROOT / dynamic.DEFAULT_DAPO_REFERENCE_ROLLOUTS).is_file():
        assert dynamic.reference_rollout_path(
            {'input_data_dir': 'data/opd/dapo_n14336_all_train_v1'}, None
        ) == dynamic.DEFAULT_DAPO_REFERENCE_ROLLOUTS

    # 2. Positive flags round-trip through scoring_request
    request = packet()
    for i, item in enumerate(request['rows']):
        item['source']['dynamic_sv_step'] = 1
        item['source']['sv_student_positive'] = (i % 2 == 0)
        item['source']['sv_student_normal_eos'] = True
        item['source']['sv_teacher_positive'] = True
    written = wire.write_request(tmp_path, request)
    _, t_rows = wire.read_native_request(tmp_path, written['request_id'], 'plan42', 'teacher')
    assert [r['sv_student_positive'] for r in t_rows] == [i % 2 == 0 for i in range(len(t_rows))]
    assert all(r['sv_student_normal_eos'] is True and r['sv_teacher_positive'] is True for r in t_rows)

    # 3. capture_answer_means(positive_only=True) pools ONLY S+ & T+, caches teacher vector, and falls back on 0-S+
    g_pos = [
        {'question_id': 'q1', 'question': '题1', 'source_token_ids': [1], 'sv_student_positive': True, 'sv_student_normal_eos': True, 'sv_teacher_positive': True},
        {'question_id': 'q1', 'question': '题1', 'source_token_ids': [2], 'sv_student_positive': False, 'sv_student_normal_eos': True, 'sv_teacher_positive': True},
    ]
    g_no_pos = [
        {'question_id': 'q2', 'question': '题2', 'source_token_ids': [3], 'sv_student_positive': False, 'sv_student_normal_eos': True, 'sv_teacher_positive': True},
    ]
    g_bad_t = [
        {'question_id': 'q3', 'question': '题3', 'source_token_ids': [4], 'sv_student_positive': True, 'sv_student_normal_eos': True, 'sv_teacher_positive': False},
    ]

    class TeacherTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return 'P:'

        def __call__(self, text, **kwargs):
            return {'input_ids': [ord(c) for c in text], 'offset_mapping': [(i, i + 1) for i in range(len(text))]}

    student = NS(batch_decode=lambda rows, **kw: [f'{r[0]}x' for r in rows])
    engine = NS(llm_engine=NS(vllm_config=NS(scheduler_config=NS(max_num_batched_tokens=100))))
    captured_prompts = []

    def capture(llm, prompts, **opts):
        captured_prompts.append([bytes(p['prompt_token_ids']).decode() for p in prompts])
        tokens = [p['prompt_token_ids'] for p in prompts]
        return NS(
            layer_ids=[35],
            outputs=[NS(prompt_token_ids=p) for p in tokens],
            sample_positions=lambda i: opts['per_prompt_selects'][i].prompt_positions,
            sample_token_ids=lambda i: [tokens[i][p] for p in opts['per_prompt_selects'][i].prompt_positions],
            sample=lambda i: {35: torch.tensor([[float(tokens[i][2]), 1.0], [float(tokens[i][2]), 3.0]], dtype=torch.bfloat16)},
        )

    fake_module(monkeypatch, 'easysteer.capture', capture=capture)
    fake_module(monkeypatch, 'vllm.capture', SelectSpec=NS)
    t_cache = {}
    paired1 = dynamic.capture_answer_means(
        engine, TeacherTokenizer(), student, [g_pos, g_no_pos, g_bad_t], ['T1', 'T2', 'T3'],
        layer=35, hidden_size=2, max_context_len=16, prefix_tokens=2,
        positive_only=True, teacher_mean_cache=t_cache,
    )
    assert captured_prompts[-1] == ['P:1x', 'P:T1']
    assert paired1[0] is not None and len(paired1[0]) == 2 and paired1[1] is None and paired1[2] is None
    assert ('q1', 35, 2) in t_cache

    # Second call reuses cached teacher mean for q1 without sending P:T1 to GPU!
    paired2 = dynamic.capture_answer_means(
        engine, TeacherTokenizer(), student, [g_pos], ['T1'],
        layer=35, hidden_size=2, max_context_len=16, prefix_tokens=2,
        positive_only=True, teacher_mean_cache=t_cache,
    )
    assert captured_prompts[-1] == ['P:1x']
    torch.testing.assert_close(paired2[0][-1], paired1[0][-1])

    # Fallback when 0 questions have sv_student_positive -> falls back to sv_student_normal_eos
    paired_fb = dynamic.capture_answer_means(
        engine, TeacherTokenizer(), student, [g_no_pos], ['T2'],
        layer=35, hidden_size=2, max_context_len=16, prefix_tokens=2,
        positive_only=True, teacher_mean_cache=t_cache,
    )
    assert captured_prompts[-1] == ['P:3x', 'P:T2']
    assert paired_fb[0] is not None

    # direction_from_batch falls back cleanly to prev_direction when 0 usable questions
    prev = torch.tensor([3.0, 4.0])
    vecs, summary = dynamic.direction_from_batch([None, None], layer=35, operator='slerp', alpha=0.1, prev_direction=prev)
    assert summary['injected'] is True and summary['fallback_prev_direction'] is True
    torch.testing.assert_close(vecs[35], torch.tensor([0.6, 0.8]))










