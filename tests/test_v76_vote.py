"""Bounded reference votes, offline controls and single-arm admission checks."""

from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ('scripts/analysis', 'scripts', 'runtime/training')]


@pytest.mark.parametrize('n', [20000, 60000])
def test_soft_vote_replay_respects_floor_positives_and_controls(n):
    from v7 import solution_advantage
    from v7_pilot import advantages
    from v76_report import rules

    a = torch.tensor([0., 0., 50., -60., 1., -1., 0.])
    b = torch.tensor([0., 0., -50., -40., 0., 2., -.7])
    pos = torch.tensor([1.5, 0., 0., 0., 0., 0., 0.])
    scale = min(1, n / 40000)
    data = dict(rows=[dict(token_ids=list(range(len(a))))], routed={
        k: ([v * scale], n) for k, v in [('positive', pos), ('external', pos+a),
                                          ('reverse', pos+a-b), ('placebo', pos+a+b)]
    })
    diagnostic = rules(a.numpy(), b.numpy(), -b.numpy())
    for name, vote in [('soft_vote', b), ('soft_vote_external', 0*b), ('soft_vote_null', -b)]:
        (actual,), count = advantages(data, name + '_lr1e6')
        expected = solution_advantage(a, vote, 'solution_soft_vote')
        assert count == n and expected.abs().max() <= 1
        torch.testing.assert_close(actual, (pos + expected) * scale)
        np.testing.assert_allclose(expected.numpy(), diagnostic[name], atol=1e-7)
    assert diagnostic['soft_vote'][2] == 0 and diagnostic['soft_vote'][3] < 0
    assert diagnostic['soft_vote'][-1] < 0 < diagnostic['reverse'][-1]


@pytest.mark.parametrize('rule', ['soft_vote', 'weighted_vote', 'mixed_opd', 'opd_plus', 'scaled_bonus',
                                  'reference_discount'])
def test_all_students_share_the_same_soft_vote_config(tmp_path, monkeypatch, rule):
    import v76_stage as stage
    from v76_paths import COMMON_LOW
    from run_opd import validate_config

    monkeypatch.setattr(stage, 'BASE', tmp_path)
    for key in COMMON_LOW:
        for step in [2, 24]:
            _, cfg, _ = stage.locations(key, rule, step, step == 2)
            validate_config(cfg)
            if rule == 'scaled_bonus':
                assert cfg['training']['v7_pool'] == rule and 'solution_manifest' not in cfg['training']
            else:
                assert cfg['training']['v7_pool'] == 'solution_' + rule
            assert cfg['teacher_scoring']['max_context_tokens'] == 49152
            assert cfg['training']['learning_rate'] == 1e-6


def test_other_slot_counts_exclude_current_answer():
    from v76_slot_audit import stratify

    initial = np.array([[1, 0, 0, 0], [1, 1, 1, 1]])
    trial = np.array([[0, 1, 0, 0], [1, 1, 1, 1]])
    table = stratify(initial, initial, trial, draws=1000)
    assert table['0']['correct'] == [1, 1, 0]
    assert table['1']['correct'] == [0, 0, 1] and table['1']['n'] == 3
    assert '2' not in table and table['3']['correct'] == [4, 4, 4]


def test_update_replicas_count_flips_and_keep_question_pairs():
    from v76_update_repeat import delta

    a = np.array([[1, 0, 0, 0], [1, 1, 0, 0]], dtype=bool)
    b = np.array([[0, 1, 1, 1], [1, 1, 0, 0]], dtype=bool)
    r = delta(a, b)
    assert r['wins'] == 3 and r['losses'] == 1 and r['delta_pp'] == 25
    assert r['slot_delta_pp'] == [-50, 50, 50, 50] and r['variance_pp2'] == 625
    with pytest.raises(ValueError):
        delta(a, b[:1])


def test_paired_stop_contributions_use_all_slots():
    from v76_slot_audit import decompose

    win = dict(stop='stop', correct=True)
    wrong = dict(stop='stop', correct=False)
    cap = dict(stop='length', correct=False)
    rep = dict(stop='repeat', correct=False)
    a = [win, wrong, cap, rep, rep, cap, win, wrong]
    b = [cap, win, win, cap, win, rep, rep, win]
    d = decompose(a, b)
    assert d['transitions']['repeat_to_length'] == 1
    c = d['contributions']
    assert c['normal']['delta_pp'] == 25 and c['normal']['n'] == 2
    for key in ('length', 'repeat'):
        assert c[key]['wins'] == c[key]['losses'] == 1 and c[key]['n'] == 2
    assert sum(v['delta_pp'] for v in c.values()) == d['all']['delta_pp']
    with pytest.raises(ValueError, match='unfinished'):
        decompose(a, [dict(rep, correct=True)] + b[1:])


def test_reasoning_phases_split_first_close_and_keep_unfinished_separate():
    from v76_bonus_audit import reasoning_phases

    rows = [dict(token_ids=[1, 5, 5]), dict(token_ids=[7])]
    labels = [dict(eos=True), dict(eos=False)]
    base = [torch.tensor([1., -1., 3.]), torch.tensor([-1.])]
    scaled = [torch.tensor([2., 1., 3.]), base[1]]
    scores = [torch.full_like(v, .5).log() for v in base]
    d = reasoning_phases(rows, labels, scores, base, scaled, 5)
    assert d['closures'] == dict(normal_closed=1, unfinished_unclosed=1)
    assert d['parts']['close']['bonus_square_share'] == pytest.approx(.8)
    assert d['parts']['answer']['raw_tokens'] == 1
    assert d['parts']['unclosed']['bonus_square'] == 0


def test_thought_and_final_boxes_need_to_match_in_both_completions():
    from v76_slot_audit import normal_flips

    good = dict(text=r'\boxed{8}</think>\boxed{8}', length=8, correct=True, stop='stop')
    bad = dict(text=r'\boxed{7}</think>\boxed{7}', length=19, correct=False, stop='stop')
    revised = dict(bad, text=r'\boxed{8}</think>\boxed{7}')
    r = normal_flips([good, good, good], [bad, revised, dict(bad, stop='repeat')])
    assert r['wins']['median_lengths'] is None
    assert r['losses'] == dict(n=2, longer_after=2, median_lengths=[8., 19.], matching_thought_and_final_both=1)


def test_first_batch_prefixes_are_multisets_within_question():
    from v76_first_shift import prefix_counts

    x = dict(question_id='a', token_ids=[1]*17)
    y = dict(question_id='a', token_ids=[1]*16 + [2])
    z = dict(question_id='b', token_ids=[1]*17)
    result = prefix_counts([x, x, y], [y, z, y])
    assert result['16'] == 2 and result['128'] == result['full'] == 1


def test_pooled_gain_does_not_hide_failed_followup():
    from v76_acceptance import panel_decision

    assert not panel_decision({})['passed']
    first = {'first': [44, 42, 48]}
    assert panel_decision(first)['passed'] and panel_decision(first)['replicated'] is None
    result = panel_decision(dict(first, fresh=[26, 27, 24]))
    assert result == dict(pooled_ahead=True, failed_panels=['fresh'], replicated=False, passed=False)
    assert not panel_decision(dict(first, fresh=[26, 27, 27]))['passed']
    assert panel_decision(dict(first, fresh=[26, 27, 28]))['replicated']


def test_update_distance_measures_the_exported_deltas():
    from v76_update_distance import reduce_stats, tensor_stats

    a = torch.tensor([1., 2., 3., 4.], dtype=torch.bfloat16)
    b = a + torch.tensor([1., 0., 2., 0.], dtype=a.dtype)
    c = a + torch.tensor([0., 1., 2., 0.], dtype=a.dtype)
    out = reduce_stats(tensor_stats(a, b, c, chunk=3))
    assert out['different'] == out['changed_left'] == out['changed_right'] == 2
    assert out['cosine'] == pytest.approx(.8) and out['relative_distance'] == pytest.approx(np.sqrt(.4))
    assert reduce_stats(tensor_stats(a, a, b))['cosine'] is None
    with pytest.raises(ValueError):
        tensor_stats(a, b, c.float())


def test_weighted_vote_changes_positive_branch_only():
    from v7_pilot import advantages

    data = dict(rows=[dict(token_ids=[1, 2, 3, 4, 5])], routed={
        'positive': ([torch.tensor([1., .5, 0., 0., 0.])], 60000),
        'vanilla': ([torch.tensor([-2., 5., .7, -2., -1.])], 80000),
        'external': ([torch.tensor([1., .5, .7, -2., 0.])], 60000),
        'reverse': ([torch.tensor([1., .5, -.5, .1, 0.])], 60000),
    })
    (a,), count = advantages(data, 'soft_vote_lr1e6')
    (b,), other = advantages(data, 'weighted_vote_lr1e6')
    assert count == other == 60000 and torch.equal(a[1:], b[1:])
    torch.testing.assert_close(b[0], a[0] * torch.exp(torch.tensor(-2.)))


def test_retained_audit_partitions_by_grade_and_correct_reference():
    from v76_retained_audit import groups

    labels = [dict(q=i // 4, correct=c == '+', wrong=c == '-', eos=c != 'x')
              for i, c in enumerate('+++++--x--?x')]
    assert list(groups(labels)) == ['unanimous'] * 4 + [
        'mixed_correct', 'wrong_s', 'wrong_s', 'unfinished', 'wrong_t', 'wrong_t', 'ungraded_stop', 'unfinished']


@pytest.mark.parametrize('count', [10000, 80000])
def test_mixed_opd_uses_teacher_only_on_mixed_successes(count):
    from v7_pilot import advantages

    packet = dict(rows=[dict(token_ids=[1, 2, 3, 4])], routed={
        'vanilla': ([torch.tensor([-3., 0., -2., -2.])], 100000),
        'positive': ([torch.tensor([.2, .2, 0., 0.])], count),
        'projected': ([torch.tensor([.2, .2, -.3, 0.])], count),
    })
    (w,), denom = advantages(packet, 'mixed_opd_lr1e6')
    assert denom == count
    torch.testing.assert_close(w, torch.tensor([-3. * min(1., count/40000), 0., -.3, 0.]))


def test_overlap_excludes_other_slots_on_target_question():
    from v76_overlap import overlaps

    def row(q, seq, ok=True):
        return dict(question_id=q, token_ids=seq, sv_student_positive=ok, sv_student_negative=not ok)

    batch = [row(1, [1, 2, 3]), row(1, [1, 2, 3]), row(2, [4, 2, 3, 5]),
             row(1, [1, 2, 3, 5], False)]
    (i, regions), = overlaps(batch)
    assert i == 3 and not regions['frequent'].any()
    assert regions['prefix'].tolist() == regions['same'].tolist() == [True, True, True, False]
    assert regions['other'].tolist() == [False, False, False, True]


def test_offline_match_checks_memory_and_seed_order():
    from v76_acceptance import offline_rows

    rows = [dict(q='q000', gold=4, stop='length' if i == 1 else 'stop', correct=i <= 2, seed=42+i)
            for i in range(4)]
    result = dict(rollout=dict(gpu_memory_utilization=.52), sampling={}, repetition={}, rows=rows)
    reference, rate = offline_rows(result)
    assert rate.tolist() == [.5]
    with pytest.raises(ValueError):
        offline_rows(dict(result, rollout=dict(gpu_memory_utilization=.81)), reference)
    with pytest.raises(ValueError):
        offline_rows(dict(result, rows=rows[::-1]), reference)


def test_overlap_compares_only_the_identical_initial_prefix(tmp_path):
    from hashlib import sha256
    from steer_opd.resumable_core import atomic_json
    from v76_repro import initial_overlap

    for size in [2, 3]:
        panel = tmp_path / str(size)
        atomic_json(panel / 'ids.json', list(range(size)))
        atomic_json(panel / 'items.json', dict(model='x', qset=list(range(size))))
        update = dict(arm='initial', original='x', model='x', lr=0.)
        atomic_json(panel / 'initial/updated.json', update)
        result = dict(items=sha256((panel / 'items.json').read_bytes()).hexdigest(),
                      update=update, sampling={}, repetition={}, rollout=dict(size=size), rows=[
                          dict(q=i//4, seed=42+i%4, gold='1', text=str(i), stop='stop', correct=i == size)
                          for i in range(4*size)])
        atomic_json(panel / 'initial/results.json', result)
    r = initial_overlap(tmp_path, '2', '3')
    assert not r['matched_prompt_ids'] and r['compared'] == r['identical_text'] == 8
    assert r['flips']['stop_to_stop'] == 2 and r['correct'] == [1, 1]
    result['sampling']['temperature'] = .99
    atomic_json(panel / 'initial/results.json', result)
    with pytest.raises(ValueError, match='sampling'):
        initial_overlap(tmp_path, '2', '3')


def test_repro_checks_tokens_receipts_and_actual_engine():
    from copy import deepcopy
    from v76_repro import differences

    a = dict(items='same', update=dict(model='weights'), sampling={}, repetition={},
             rollout=dict(engine_audit=dict(multiprocessing=False)),
             rows=[dict(q='q', gold=3, seed=42+i%4, prompt_token_ids=[7, 8], token_ids=[2, 3],
                        length=2, stop='stop', correct=True, text='x') for i in range(8)])
    b = deepcopy(a)
    b['rows'][1]['token_ids'][-1] = 4
    out = differences(a, b)
    assert out['sequences_changed'] == 1 and out['text_changed'] == 0 and out['exact_rows'] == 7
    assert out['changed'][0]['common_tokens'] == 1
    for mutate in [lambda x: x['rows'][0]['prompt_token_ids'].append(5),
                   lambda x: x['rows'][0]['token_ids'].append(3),
                   lambda x: x['update'].update(model='another'),
                   lambda x: x['rollout']['engine_audit'].update(multiprocessing=True)]:
        b = deepcopy(a)
        mutate(b)
        with pytest.raises(ValueError):
            differences(a, b)


def test_sibling_matches_native_prefix_and_rejects_lookahead():
    from v76_sibling_audit import first_choice, margin

    def sample(letter, teacher_prefix=1):
        return dict(native_teacher_prompt_token_ids=[0], source_token_ids=[2, letter],
                    native_teacher_token_ids=[teacher_prefix, letter+10], alignment_mask=[1, 1],
                    unit_valid=[True, True], student_to_unit=[0, 1], unit_bytes=[[0, 1], [1, 2]],
                    response_utf8=np.array([70, letter], np.uint8),
                    unit_ranges=[[[0, 1], [0, 1]], [[1, 2], [1, 2]]])

    x, y = sample(65), sample(66)
    assert first_choice(x, y) == (1, 1, ['A', 'B'])
    assert first_choice(x, x) == 'no_choice'
    assert first_choice(x, sample(66, 2)) == 'different_teacher_context'
    y['unit_ranges'][1][1][-1] = 3
    assert first_choice(x, y) == 'multitoken'
    logp = torch.tensor([1., 2., 0.], requires_grad=True)
    p = logp.log_softmax(0)
    grad, = torch.autograd.grad(1.5 * p[0] - .2 * p[1], logp)
    assert margin(1.5, -.2, *p.detach().numpy()[:2]) == pytest.approx(float(grad[0]-grad[1]))


@pytest.mark.parametrize('n', [20000, 60000])
def test_opd_plus_uses_vanilla_mask_and_adds_only_aligned_increments(monkeypatch, n):
    import v76_span_control
    from v7_pilot import advantages
    from v7 import solution_advantage

    a = torch.tensor([-.5, 0., -2., -3., 1., -1.])
    b = torch.tensor([0., 0., -3., 2., .25, 0.])
    p = torch.tensor([1.5, 1.5, 0., 0., 0., 0.])
    scale = min(1., n / 40000)
    mask = torch.tensor([1, 0, 1, 1, 1, 1], dtype=torch.bool)
    monkeypatch.setattr(v76_span_control, 'aligned_positions', lambda data: [mask])
    packet = dict(rows=[dict(token_ids=list(range(6)))], routed={
        'vanilla': ([a], 75000),
        'positive': ([p*scale], n),
        'projected': ([(p + solution_advantage(a, b, 'solution_median'))*scale], n),
        'projected_null': ([(p + solution_advantage(a, -b, 'solution_median'))*scale], n),
    })
    for arm, cond in [('opd_plus', b), ('opd_plus_null', -b), ('opd_plus_positive', b*0)]:
        (actual,), count = advantages(packet, arm + '_lr1e6')
        assert count == 75000
        torch.testing.assert_close(actual, solution_advantage(a, cond, 'solution_opd_plus') + p*mask)
        assert actual[0] == 1 and actual[1] == 0 and actual[-1] == a[-1]


@pytest.mark.parametrize('n', [20000, 53219])
def test_peer_bonus_uses_only_other_slots_for_confidence(monkeypatch, n):
    import v76_span_control
    from v7_pilot import advantages
    from v76_bonus_audit import case_checks

    p = torch.tensor([1.5, 1., .5, 0., .5])
    a = torch.tensor([-2., .2, .5, -4., 0.])
    mask = torch.tensor([1, 1, 1, 1, 0], dtype=torch.bool)
    monkeypatch.setattr(v76_span_control, 'aligned_positions', lambda data: [mask])
    packet = dict(rows=[dict(token_ids=list(range(5)))], routed={
        'vanilla': ([a], 85000), 'positive': ([p * min(1., n/40000)], n)})
    (actual,), denominator = advantages(packet, 'peer_bonus_lr1e6')
    torch.testing.assert_close(actual, a + torch.tensor([0., 1/3, 1/3, 0., 0.]))
    assert denominator == 85000
    cases = case_checks()
    assert cases['grid_violations'] == 15 and cases['leading_one_count'] == 604


def test_scaled_bonus_matches_peer_squared_signal_on_training_positions(monkeypatch, tmp_path):
    import v76_bonus_audit
    import v76_span_control
    from v7_pilot import advantages

    d = tmp_path / 'first'
    d.mkdir()
    (d / 'request.json').write_text('{}')
    monkeypatch.setattr(v76_bonus_audit, 'FIRST', dict(test=d))
    p = torch.tensor([1.5, 1., .5, 0., 1.5])
    logp = torch.tensor([-1., -.2, -.5, -.3, -.1])
    torch.save(dict(request='request', scores=[logp]), tmp_path / 'plain.pt')
    mask = torch.tensor([1, 1, 1, 1, 0], dtype=torch.bool)
    monkeypatch.setattr(v76_span_control, 'aligned_positions', lambda data: [mask])
    data = dict(binding='request', rows=[dict(token_ids=list(range(5)))], routed={
        'vanilla': ([torch.zeros_like(p)], 90000), 'positive': ([p], 50000)})
    (peer,), _ = advantages(data, 'peer_bonus_lr1e6')
    (scaled,), _ = advantages(data, 'scaled_bonus_lr1e6')
    assert scaled[0] > 0 and peer[0] == 0 and scaled[-1] == 0
    torch.testing.assert_close((peer * (1-logp.exp())).norm(), (scaled * (1-logp.exp())).norm())
    torch.testing.assert_close(scaled[:3]/p[:3], torch.full((3,), scaled[1]))


def test_shared_questions_use_one_draw_for_every_student_and_control():
    from v76_shared_panel import paired_support

    d = np.array([[[.5, .25], [-.5, .25]], [[-.5, .25], [.5, .25]]])
    result = paired_support(d, 4000)
    assert result['delta_pp'] == [[0, 25], [0, 25]]
    assert result['positive_everywhere'] == 0
    assert result['positive_all_students_by_control'] == [0, 1]
    assert result['min_leave_one_out_pp'] == [[-50, 25], [-50, 25]]
    assert all(.22 < x < .28 for x in result['positive_by_student'])
    with pytest.raises(ValueError, match='four binary'):
        paired_support(d/3)


def test_lift_changes_use_distinct_squared_mass_and_exclude_invalid():
    from v76_lift import change_shares

    masks = dict(all=np.array([True, True, True, False]), numeric=np.array([True, False, True, True]))
    r = change_shares([1, 2, 2, -2], [-2, -1, 1, 0], [-2, 1, 1, 0], masks)
    assert r['matched']['total'] == 6
    assert r['matched']['by_region']['numeric'] == pytest.approx(5/6)
    assert r['matched']['by_region']['opposing_vanilla'] == pytest.approx(5/6)
    assert r['matched']['by_region']['flips_vanilla'] == pytest.approx(4/6)
    assert r['difference']['by_region']['numeric'] == 0
    assert r['difference']['total'] == 4
    with pytest.raises(ValueError, match='invalid'):
        change_shares([0]*4, [0]*4, [0, 0, 0, .1], masks)


def test_reference_lift_uses_original_spans_and_suppresses_reference_disagreement():
    from v76_lift import add_lift
    from v76_report import rules

    a = torch.tensor([1., 1., 4., -.5])
    base = torch.tensor([-1., -1., float('nan'), -3.])
    ref = torch.tensor([-4., -2., float('nan'), -1.])
    spans = np.array([[0, 2], [2, 3], [3, 4]])
    valid = np.array([True, False, True])
    new = add_lift(a, base, ref, spans, valid)
    torch.testing.assert_close(new, torch.tensor([-1., -1., 4., 1.5]))
    b = np.array([-2., -2., 0., 2.])
    d = rules(a.numpy(), b, -b)
    np.testing.assert_allclose(d['reference_lift'], new.numpy())
    np.testing.assert_allclose(d['reference_lift_null'], a.numpy() - b)
    with pytest.raises(ValueError, match='Non-finite'):
        add_lift(a, base, ref, spans, np.ones(3, dtype=bool))
    with pytest.raises(ValueError, match='Malformed'):
        add_lift(a, base, ref, spans[::-1].copy(), valid)


def test_reference_discount_changes_only_opposed_slots_with_a_bound():
    from v76_lift import add_lift
    from v7 import solution_advantage

    a = torch.tensor([.5, .5, -4., -1., 2., 0., -9., 4.])
    base = torch.full_like(a, -5.)
    ref = base + torch.tensor([-4., 1., -2., -2., 1., -3., 1., -3.])
    spans = np.array([[0, 2], *[[i, i+1] for i in range(2, 8)]])
    actual = add_lift(a, base, ref, spans, np.arange(len(spans)) != 6, discount=True)
    b = torch.tensor([-1.5, -1.5, -2., -2., 1., -3., 1., 0.])
    torch.testing.assert_close(actual, solution_advantage(a, b, 'solution_discount'))
    torch.testing.assert_close(actual, torch.tensor([0., 0., -6., -2., 2., 0., -9., 4.]))


def test_question_scales_tie_siblings_and_redistribute_after_capping():
    from v76_bonus_audit import question_scales

    ids = ['a', 'b', 'a', 'c', 'd']
    power = np.array([3., 1., 5., 12., 0.])
    scales = np.array(question_scales(ids, power, 9.))
    assert scales[0] == scales[2] and scales[1] == 1 and scales[-1] == 0
    actual = power * scales**2
    assert actual[0] + actual[2] == pytest.approx(4.)
    assert actual[3] == pytest.approx(4.) and actual.sum() == pytest.approx(9.)
    assert question_scales(ids, power, 0.) == [0.] * len(ids)
    assert question_scales([], [], 0.) == []
    with pytest.raises(ValueError):
        question_scales(ids, power, 22.)
    with pytest.raises(ValueError):
        question_scales(ids, [1., 2.], 2.)


def test_scaled_bonus_router_uses_one_factor_and_preserves_other_actions():
    from types import SimpleNamespace
    from v7 import apply_v7

    rows = [dict(question_id=q, sv_student_positive=j < q) for j in range(4) for q in range(5)]
    raw = torch.arange(40).reshape(-1, 2).float()/5 - 3
    mask = torch.ones_like(raw, dtype=torch.bool)
    mask[2, 0] = False
    lp = -torch.arange(1, 41).reshape(-1, 2)/10
    lp[~mask] = float('nan')
    batch = SimpleNamespace(batch=dict(advantages=raw.clone(), old_log_probs=lp, response_mask=mask.clone()))
    stats = apply_v7(batch, rows, group_size=4, rule='scaled_bonus')
    p = torch.tensor([(2-.5*r['question_id']) * r['sv_student_positive'] for r in rows])[:, None]
    fraction = torch.tensor([max(0, r['question_id']-1)/3 for r in rows])[:, None]
    force = ((1-lp.exp()) * p).masked_fill(~mask, 0.)
    expected = float((force*fraction).norm()/force.norm())
    assert stats['bonus_scale'] == pytest.approx(expected)
    assert stats['raw_failed_penalty'] == stats['pooled_failed_penalty']
    assert torch.equal(batch.batch['response_mask'], mask)
    for field in ('advantages', 'returns', 'token_level_scores', 'token_level_rewards'):
        torch.testing.assert_close(batch.batch[field], (raw+p*expected).masked_fill(~mask, 0.))
    batch.batch['old_log_probs'] = torch.zeros_like(raw)
    batch.batch['advantages'] = raw.clone()
    assert apply_v7(batch, rows, group_size=4, rule='scaled_bonus')['bonus_scale'] == 0.
    torch.testing.assert_close(batch.batch['advantages'], raw.masked_fill(~mask, 0.))


def test_reuse_frozen_update_rejects_unrelated_and_modified_weights(tmp_path):
    from hashlib import sha256
    from v76_pilot_cache import preserve, reuse, checkpoint_content_id, atomic_json

    model = tmp_path / 'p1/pilot_1'
    student = tmp_path / 'student'
    arm = 'soft_vote_lr1e6'
    first, second = tmp_path / 'p1' / arm, tmp_path / 'p2' / arm
    for folder in [model, student, first, second]:
        folder.mkdir(parents=True)
    packet = tmp_path / 'inputs.pt'
    packet.write_bytes(b'inputs')
    (model / 'model.safetensors').write_bytes(b'updated')
    (student / 'model.safetensors').write_bytes(b'start')
    meta = dict(arm=arm, original=checkpoint_content_id(student), model=checkpoint_content_id(model),
                sha=sha256(packet.read_bytes()).hexdigest(), lr=1e-6)
    atomic_json(first / 'updated.json', meta)
    atomic_json(second.parent / 'items.json', dict(sha=meta['sha'], model=meta['original']))
    cached = preserve(model, first)
    (model / 'model.safetensors').unlink()
    args = first.parent, second, packet, student, arm, 1e-6
    assert reuse(*args) == cached
    with pytest.raises(ValueError, match='settings changed'):
        reuse(*args[:-1], 1e-5)
    (cached / 'model.safetensors').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='receipt'):
        reuse(*args)


def test_only_explicit_limited_replay_can_use_spare_capacity():
    from run_on_idle_gpus import select_idle

    row = dict(index=0, name='NVIDIA H200 NVL', uuid='h', memory_mib=24576, utilization=99,
               has_compute_process=True, project_owned=False, free_mib=119000,
               memory_utilization=4, power_w=135., power_limit_w=600.)
    for kwargs in [{}, dict(frozen_probe=True), dict(shared_h200_eval=True)]:
        assert not select_idle([row], [row], set(), 1, [0], **kwargs)
    assert select_idle([row], [row], set(), 1, [0], limited_replay=True) == [row]
    assert not select_idle([row], [row], {'h'}, 1, [0], limited_replay=True)
    for change in [dict(project_owned=True), dict(name='A800'), dict(power_w=151),
                   dict(memory_utilization=7), dict(memory_mib=32769), dict(free_mib=109000),
                   dict(power_limit_w=0)]:
        for first, second in [(row, row | change), (row | change, row)]:
            assert not select_idle([first], [second], set(), 1, [0], limited_replay=True)


@pytest.mark.parametrize('script,arms,fraction', [
    ('scripts/run_opd.py', 'soft_vote_lr1e6', '.52'),
    ('scripts/analysis/v7_pilot.py', 'initial,soft_vote_lr1e6', '.52'),
    ('scripts/analysis/v7_pilot.py', 'soft_vote_lr1e6', '.81'),
])
def test_limited_replay_rejects_training_multiple_arms_or_uncapped(script, arms, fraction):
    proc = subprocess.run([sys.executable, 'scripts/run_on_idle_gpus.py', '--limited-replay',
                           '--run-dir', 'unused', '--gpu-ids', '0', '--max-project-gpus', '1',
                           '--', sys.executable, '-u', script], cwd=ROOT, capture_output=True, text=True,
                          env={**os.environ, 'PILOT_ARMS': arms, 'V7_MEMORY_FRACTION': fraction})
    assert proc.returncode == 2 and 'single capped offline pilot' in proc.stderr
