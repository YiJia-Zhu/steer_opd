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
    config['training_input_data_dir'] = 'data/opd/n1024_all_train_seed42_v1'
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







