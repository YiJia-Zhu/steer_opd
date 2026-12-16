"""Generate fresh held-out DAPO answers after one matched 32-question optimizer update."""
from pathlib import Path
from collections import Counter
import os
import sys
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/step_6_summary/v7'
STUDENT = ROOT / 'assets/models/Qwen3-4B'


def questions():
    from steer_opd.resumable_core import read_json
    from v7_update import inputs
    train = read_json(ROOT / 'data/opd/dapo_tpass_n10336_opd_train_v1/questions_source.json')
    diag = read_json(ROOT / 'data/opd/dapo_diag_n1024_v1/questions_source.json')
    rows, *_ = inputs()
    blocked = {q['question'] for q in train + diag[:128]} | {q['question'] for q in rows}
    qs = [q for q in diag[128:] if q['question'] not in blocked][:32]
    assert len(qs) == len(set(q['id'] for q in qs)) == len(set(q['question'] for q in qs)) == 32
    return qs


def export(name, path):
    import torch
    from transformers import AutoModelForCausalLM
    from v7_update import inputs, update
    from steer_opd.resumable_core import require_gpu, atomic_json
    require_gpu()
    torch.cuda.set_per_process_memory_fraction(float(os.environ['V7_MEMORY_FRACTION']))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    rule = {'vanilla': True, 'v7': True, 'v71': 'smooth', 'v72': 'odds'}[name]
    rows, mask, variants, _ = inputs(rule=rule)
    model = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.float32, device_map='cuda:0',
                                                 local_files_only=True, attn_implementation='sdpa')
    norm = update(model, rows, mask, variants[name])
    print('gradient norm', name, norm, flush=True)
    model.gradient_checkpointing_disable()
    model.eval().bfloat16().save_pretrained(path)
    atomic_json(path / 'update.json', dict(norm=norm, method=name, update_ids=[r['id'] for r in rows]))


def generate(name, path):
    from steer_opd.resumable_core import read_json, atomic_json
    from steer_opd.checkpoint_identity import checkpoint_content_id
    from steer_opd.generation_policy import student_sampling, REPETITION_DETECTION
    from steer_opd.training.verl_entry import activate_verl
    from steer_opd.training.p0_protocol import graded_correct
    from steer_opd.sft_baseline import final_boxed_answer
    import eval_quick_suite
    activate_verl()
    run = Path(read_json(OUT / 'quick_pair.json')['methods']['vanilla']['run_dir'])
    roll = read_json(run / 'metadata/verl_config.json')['actor_rollout_ref']['rollout']
    qset = questions()
    rows = [dict(question=q['question'], sample_id=q['id']+'/'+str(i)) for q in qset for i in range(4)]
    seeds = [42,43,44,45] * len(qset)
    plan = dict(student=str(path),seed=42,assets=dict(model_content_ids=dict(student=checkpoint_content_id(path))))
    sampling = dict(**student_sampling(),max_tokens=16384,repetition_penalty=1.0,ignore_eos=False)
    assert roll['gpu_memory_utilization'] <= float(os.environ['V7_MEMORY_FRACTION'])
    identity = dict(initial_model_content_id=plan['assets']['model_content_ids']['student'])
    packed = eval_quick_suite.generate(rows, seeds, STUDENT, roll, sampling, plan, None, None, identity, 0)
    result = dict(update=read_json(path/'update.json'),model=plan['assets']['model_content_ids']['student'],
                  sampling=sampling, repetition=REPETITION_DETECTION, rows=[])
    for j, (row, res) in enumerate(zip(rows,packed,strict=True)):
        assert res['question_id'] == row['sample_id']
        q = qset[j//4]
        reason = 'repeat' if res['stop_reason']=='repetition_detected' else res['finish_reason']
        passed = reason=='stop' and graded_correct(res['text'],str(q['answer']))
        result['rows'].append(dict(q=q['id'],seed=seeds[j],correct=passed,length=len(res['token_ids']),
                                   stop=reason,text=res['text'],gold=q['answer'],answer=final_boxed_answer(res['text'])))
    result['correct'] = sum(r['correct'] for r in result['rows'])
    result['stops'] = dict(Counter(r['stop'] for r in result['rows']))
    atomic_json(OUT / f'generate32_{name}.json', result)
    print(name, result['correct'], result['stops'], flush=True)


def main():
    if len(sys.argv) == 4:
        phase, name, path = sys.argv[1:]
        {'export':export,'generate':generate}[phase](name, Path(path))
        return
    for name in ('vanilla', *sys.argv[1:]):
        if (OUT / f'generate32_{name}.json').exists():
            continue
        with tempfile.TemporaryDirectory(prefix='opd_verify_',dir='/dev/shm') as path:
            for phase in ('export','generate'):
                print(phase, name, flush=True)
                subprocess.run([sys.executable, __file__, phase, name, path], check=True)


if __name__=='__main__':
    main()
