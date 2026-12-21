"""Fresh SFT starts must stay separate from the pre-SFT checkpoint series."""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import dapo_compare as compare
import dapo_sft54 as sft


@pytest.mark.parametrize('method', (*compare.METHODS, sft.SHORT))
def test_sft54_plan(method):
    path = sft.config_path(method)
    config = sft.read(path)
    algorithm = 'vanilla' if method == sft.SHORT else method
    old = sft.read(compare.ROOT / f'configs/opd/dapo_main_{algorithm}_step64.json')
    assert 'extend_from' not in config['training']
    assert config['steering'] == old['steering']
    length = 8192 if method == sft.SHORT else 16384
    assert config['student_sampling'] == dict(old['student_sampling'], max_response_tokens=length)
    assert config['input_data_dir'] == ('data/opd/dapo_tpass_le8k_n8832_opd_train_v1'
                                        if method == sft.SHORT else 'data/opd/dapo_tpass_n10336_opd_train_v1')
    packet = json.loads(subprocess.check_output(['bash', 'scripts/run_opd.sh', str(path), '--check'],
                                                cwd=compare.ROOT))
    plan, args = packet['plan'], packet['verl_overrides']
    assert Path(plan['output']) == sft.train_dir(method) != compare.run_dir(algorithm, 32)
    assert plan['settings']['max_response_length'] == length
    assert plan['settings']['evaluation_max_response_length'] == 16384
    assert 'resume_source' not in plan and not plan['automatic_evaluation']
    assert plan['external_evaluation']['samples_per_question'] == {'MATH-500': 1, 'AIME2025': 4}
    assert args['trainer.total_training_steps'] == 32 and args['trainer.save_freq'] == 16
    assert args['trainer.test_freq'] == -1 and not args['trainer.val_before_train']
    assert Path(args['actor_rollout_ref.model.path']) == sft.SFT / 'hf_model'


@pytest.mark.parametrize('short', (True, False))
def test_sft54_queue(tmp_path, monkeypatch, short):
    monkeypatch.setattr(sft, 'SUMMARY', tmp_path)
    monkeypatch.setattr(sft, 'EVAL', tmp_path/'eval')
    monkeypatch.setattr(sft, 'train_dir', lambda m: tmp_path/'train'/m)
    monkeypatch.setattr(sft, 'verify_plan', lambda m, p: None)
    monkeypatch.setattr(sft, 'training_audit', lambda *a, **kw: dict(optimizer_updates=32, skipped_steps=[]))
    monkeypatch.setattr(compare, 'DRAWS', 100)
    data = {b: np.zeros(n) for b, (n, _) in compare.PILOT.items()}
    monkeypatch.setattr(sft, 'reference_scores', lambda: (data, {}))
    monkeypatch.setattr(sft, 'load_panel', lambda *a: (data, {}))
    monkeypatch.setattr(sft, 'read_panel', lambda *a: (data, {}))
    monkeypatch.setattr(sft, 'describe', lambda *a: {'macro_pct': 0., 'normal_stops': 620})
    calls = []

    def launch(label, args, **kw):
        calls.append(label)
        method = label.split('_32')[0].split('_', 1)[1]
        if label.startswith('train'):
            assert args[-2] == str(sft.config_path(method))
            sft.atomic_json(sft.train_dir(method)/'metadata/plan.json', {})
            sft.atomic_json(sft.train_dir(method)/'checkpoints/latest_complete.json', {'step': 32})
        else:
            assert args[args.index('--step')+1] == '32'
            assert args[args.index('--benchmarks')+1] == 'MATH-500,AIME2025'
            assert args[args.index('--presence-penalty')+1] == '0.0'
            assert args[args.index('--output')+1] == str(sft.eval_dir(method))
            sft.atomic_json(sft.eval_dir(method)/'complete.json', {})

    monkeypatch.setattr(sft, 'run', launch)
    sft.campaign(True, vanilla_8k=short)
    sft.campaign(True, vanilla_8k=short)
    expected = ('vanilla', 'vanilla_le8k') if short else compare.METHODS
    assert calls == [name for m in expected for name in (f'train_{m}_32', f'eval_{m}_32_pilot')]
    result = sft.read(tmp_path/('vanilla_8k_vs_16k.json' if short else 'step32_pilot.json'))
    assert set(result['comparisons']) == set(expected[1:])
    assert set(result['runs']) == set(expected)
