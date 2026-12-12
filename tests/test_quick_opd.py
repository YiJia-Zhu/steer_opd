import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
PREVIEW = """
import contextlib
import io
import json
import sys
from steer_opd.training import scoring, verl_entry

output = sys.argv[1]
sys.argv = ['verl_entry', '--check', '--run-name', 'quick_cpu', *sys.argv[2:]]
scoring.validate_assets = lambda plan: {}
verl_entry.compose_verl = lambda plan: None
with contextlib.redirect_stdout(io.StringIO()) as captured:
    verl_entry.main()
preview = json.loads(captured.getvalue())
verl_entry.prepare_data({**preview['plan'], 'output': output})
print(json.dumps(preview))
"""


@pytest.mark.parametrize(('runtime_args', 'training_args'), [
    (['--baseline'], []),
    ([], ['--alpha', '0.05']),
    (['--dynamic-sv'], ['--alpha', '0.2']),
])
def test_quick_training_preview_and_data(tmp_path, runtime_args, training_args):
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1'}
    source = subprocess.check_output(
        [sys.executable, 'scripts/prepare_training_runtime.py', '--quick', *runtime_args],
        cwd=ROOT, env=env, text=True,
    ).strip()
    env['PYTHONPATH'] = source
    config = json.loads((ROOT / 'configs/ablation.json').read_text())
    config['training_input_data_dir'] = 'data/opd/ot3_n1024_all_train_seed42_v1'
    if '--dynamic-sv' in runtime_args:
        config['teacher_reference_sampling'] = {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'presence_penalty': 2.0}
    config_path = tmp_path / 'ablation.json'
    config_path.write_text(json.dumps(config))
    preview = json.loads(subprocess.check_output(
        [sys.executable, '-c', PREVIEW, str(tmp_path), '--config', str(config_path), *training_args],
        cwd=ROOT, env=env, text=True,
    ))
    plan, overrides = preview['plan'], preview['verl_overrides']
    settings = plan['settings']
    assert plan['run_purpose'] == 'quick_training'
    assert plan['train_questions'] == 1024
    assert (settings['total_steps'], settings['train_batch_size'], settings['rollout_n']) == (2, 32, 4)
    assert (settings['learning_rate'], settings['max_response_length']) == (1e-5, 16384)
    assert settings['evaluation_max_response_length'] == 16384
    assert overrides['actor_rollout_ref.actor.optim.lr'] == 1e-5
    assert overrides['trainer.val_before_train'] is False
    assert overrides['trainer.test_freq'] == overrides['trainer.save_freq'] == 2
    assert plan['evaluation']['counts'] == {'MATH-500': 100}
    assert plan['evaluation']['selection'] == 'first_100_in_file_order'
    assert plan['evaluation']['samples_per_question'] == 1

    bench = pd.read_parquet(tmp_path / 'data/benchmarks.parquet')['extra_info']
    math = ROOT / 'assets/datasets/MATH-500/test.jsonl'
    expected = [json.loads(line)['problem'] for line in math.read_text().splitlines() if line.strip()][:100]
    assert [row['question'] for row in bench] == expected
    assert [row['question_id'] for row in bench] == [f'MATH-500/test.jsonl:{i}' for i in range(100)]
