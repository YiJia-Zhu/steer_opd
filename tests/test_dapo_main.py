"""CPU checks for matched continuation and staged benchmark evaluation."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import dapo_benchmarks as benches
import dapo_compare as compare
import dapo_cycles as cycles
import dapo_main as campaign
import dapo_select as selection
from dapo_teacher_cycles import block_scores
import eval_quick_suite as suite
from prepare_training_runtime import prepare
from steer_opd.direction_bank import file_sha256

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('method', compare.METHODS)
@pytest.mark.parametrize('end,prev', [(64, 24), (128, 64)])
def test_formal_extension(method, end, prev):
    path = ROOT / f'configs/opd/dapo_main_{method}_step{end}.json'
    cfg = json.loads(path.read_text())
    assert ROOT / cfg['training']['extend_from'] == compare.run_dir(method, prev) / f'checkpoints/global_step_{prev}'
    output = subprocess.check_output(['bash', 'scripts/run_opd.sh', str(path), '--check'], cwd=ROOT)
    packet = json.loads(output)
    plan, overrides = packet['plan'], packet['verl_overrides']
    assert Path(plan['output']) == compare.run_dir(method, end)
    assert overrides['trainer.save_freq'] == 16
    assert overrides['trainer.total_training_steps'] == end
    assert overrides['trainer.val_before_train'] is False and overrides['trainer.test_freq'] == -1
    assert overrides['actor_rollout_ref.actor.optim.lr'] == 1e-6
    assert plan['external_evaluation']['samples_per_question'] == {'MATH-500': 1, 'AIME2025': 4}
    if method == 'v51':
        assert plan['settings']['operator'] == 'spherical_vmf_lda_proj_axis'
    elif method == 'v6':
        assert plan['settings']['sv_wrong_only_update'] is True
        assert plan['settings']['sv_contrastive_student_mode'] == 'wrong_minus_right'
        assert plan['settings']['alpha'] == 1.4
    else:
        assert plan['teacher_steering'] is False


def test_v51_anchor_transfer(tmp_path, monkeypatch):
    path = prepare(dynamic_sv=True, extend=True) / 'steer_opd/training/resume_handover.py'
    spec = importlib.util.spec_from_file_location('extend_handover', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'stored_path', lambda p: str(p.relative_to(tmp_path)))
    name = 'v51_s0_probe_means.pt'
    means = {7: torch.arange(5)}
    torch.save(dict(means=means, plan_binding='original', step=1, layer=35), tmp_path/name)
    plan = {'sv_history_probe': True, 'output': 'continued', 'binding': 'second',
            'settings': {'teacher_layer': 35},
            'resume_source': {'source_plan': 'plan.json', 'plan_binding': 'original',
                              'files': {name: {'sha256': file_sha256(tmp_path/name)}}}}
    module.restore_history(plan)
    copy = torch.load(tmp_path/'continued/metadata'/name, weights_only=True)
    assert copy['plan_binding'] == 'second'
    torch.testing.assert_close(copy['means'][7], means[7])
    (tmp_path/name).write_bytes(b'changed')
    with pytest.raises(ValueError, match='anchor changed'):
        module.restore_history(plan)


def test_panel_slots_and_separation():
    pilot = suite.load_benchmark_rows(compare.PILOT)
    extra = suite.load_benchmark_rows(compare.EXTRAS)
    assert (len(pilot), len(extra)) == (620, 1536)
    assert not {x['sample_id'] for x in pilot}.intersection(x['sample_id'] for x in extra)
    for b, (count, n) in {**compare.PILOT, **compare.EXTRAS}.items():
        rows = [x for x in pilot + extra if x['benchmark'] == b]
        assert len({x['question_id'] for x in rows}) == count
        assert [42+x['sample_index'] for x in rows] == list(range(42, 42+n)) * count


def test_grading():
    assert benches.gpqa_letter(r'\boxed{A} then \boxed{\text{C}}') == 'C'
    assert benches.gpqa_letter('no answer') is None
    item = benches.extra_rows([benches.CODE])[0]
    assert benches.code_passes(item, item['question'] + item['ground_truth'])
    assert not benches.code_passes(item, item['question'] + '    return False')
    assert not benches.code_passes(item, 'no implementation')


def test_pairing_and_scale(monkeypatch):
    monkeypatch.setattr(compare, 'DRAWS', 5000)
    result = compare.paired([np.full(500, 0.), np.full(30, 0.25)], np.random.default_rng(42))
    assert result['delta_pp'] == pytest.approx(12.5)
    assert result['ci95_pp'] == pytest.approx([12.5, 12.5])
    same = compare.paired([np.zeros(30)], np.random.default_rng(42))
    assert same['paired_randomization_p'] == 1.


def test_teacher_cycle_scores():
    period = list(range(65))
    ids = [500, 501] + period*8 + period[:12]
    assert cycles.suffix(''.join(map(chr, ids))) == (65, 65*7+12)
    logps = np.zeros(len(ids))
    logps[:2] = -2.
    logps[2:67] = np.log(.98)
    logps[67] = np.log(.5)
    stats = block_scores(ids, logps)
    np.testing.assert_allclose(stats[0], [.98, 0, .98**65])
    np.testing.assert_allclose(stats[1], [64.5/65, 64/65, .5])
    np.testing.assert_allclose(stats[-1], [1, 1, 1])
    assert block_scores(period*7, np.zeros(65*7)) is None
    with pytest.raises(ValueError, match='aligned'):
        block_scores(ids, logps[:-1])
    logps[80] = np.nan
    with pytest.raises(ValueError, match='Invalid'):
        block_scores(ids, logps)


def test_post_screen_selection_and_reuse(tmp_path, monkeypatch):
    for m in compare.METHODS:
        assert compare.run_dir(m, 16) == compare.run_dir(m, 24)
    monkeypatch.setattr(compare, 'DRAWS', 1000)
    monkeypatch.setattr(selection, 'SUMMARY', tmp_path)
    monkeypatch.setattr(compare, 'SUMMARY', tmp_path)
    monkeypatch.setattr(compare, 'EVAL', tmp_path/'eval')
    monkeypatch.setattr(selection, 'training_audit', lambda *_: None)
    calls = []

    def mark(m, s, panel):
        path = compare.folder(m, s, panel)
        path.mkdir(parents=True, exist_ok=True)
        (path/'complete.json').touch()
        calls.append((m, s, panel))

    def panel(m, s, name):
        assert (compare.folder(m, s, name)/'complete.json').exists()
        scores = {b: np.zeros(n) for b, (n, _) in
                  (compare.PILOT if name == 'pilot' else compare.EXTRAS).items()}
        if name == 'pilot':
            scores['MATH-500'][:(450 if s == 24 else 350)] = 1.
            if m == 'v6' and s == 16:
                scores['MATH-500'][350:380] = 1.
        return scores, {}

    monkeypatch.setattr(compare, 'load_panel', panel)
    monkeypatch.setattr(selection, 'evaluate', mark)
    for step in (24, 32, 48, 64):
        for method in compare.METHODS:
            mark(method, step, 'pilot')
    calls.clear()
    selection.select_and_evaluate()
    assert calls == [(m, 16, 'pilot') for m in compare.METHODS] + [
        ('vanilla', 16, 'extra'), ('v6', 16, 'extra')]
    selected = json.loads((tmp_path/'selection.json').read_text())['selected']
    assert selected['delta_pp'] == pytest.approx(3.)
    assert not selected['meets_5pp']
    for suffix, n in [('extra', 7), ('full', 9)]:
        data = json.loads((tmp_path/f'step16_{suffix}.json').read_text())
        assert len(data['methods']['v6']['accuracy_pct']) == n
        assert data['comparisons']['v6']['delta_pp'] == pytest.approx(0 if n == 7 else 6/9)


def test_skipped_update_requires_empty_signal():
    metrics = {'actor/update_skipped': [1.], 'actor/grad_norm': [0.], 'actor/pg_loss': [0.],
               'overlap/question_value': [.5], 'rollout/H16_cond_native': [.1]}
    events = {(50, 'optimizer_update_committed'): {'metrics': metrics}}
    with pytest.raises(ValueError, match='Inconsistent'):
        campaign.update_metrics('v6', 50, events)
    events[50, 'student_update_skipped_empty_signal'] = {'valid_tokens': 0}
    result = campaign.update_metrics('v6', 50, events)
    assert result['updated'] == 0 and 'actor/lr' not in result
    with pytest.raises(ValueError, match='Unexpected'):
        campaign.update_metrics('vanilla', 50, events)
    events[50, 'student_update_skipped_empty_signal']['valid_tokens'] = 1
    with pytest.raises(ValueError, match='Unexpected'):
        campaign.update_metrics('v6', 50, events)


def test_presence_panel_is_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(compare, 'EVAL', tmp_path/'eval')
    calls = []
    monkeypatch.setattr(campaign, 'run', lambda label, args: calls.append(args))
    monkeypatch.setattr(campaign, 'load_panel', lambda *_: ({}, {}))
    for panel, penalty in [('pilot', '0.0'), ('pilot_pp2', '2.0')]:
        campaign.evaluate('vanilla', 24, panel)
        args = calls[-1]
        assert args[args.index('--presence-penalty')+1] == penalty
        assert args[args.index('--benchmarks')+1] == 'MATH-500,AIME2025'
        assert args[args.index('--output')+1] == str(compare.folder('vanilla', 24, panel))
    assert compare.folder('vanilla', 24, 'pilot_pp2') != compare.folder('vanilla', 24, 'pilot')
