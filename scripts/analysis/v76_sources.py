"""Reconstruct full solution prompts in the production router and independently check the chosen text."""

from collections import Counter
from hashlib import sha256

from v76_replay_check import (
    ROOT,
    activate_verl,
    atomic_json,
    build_solution_inputs,
    load_solutions,
    solution_manifest,
)
from v7_batch import gather
from steer_opd.resumable_core import read_json
from steer_opd.math_data import prompt_ids


def audit(panel, tok, cache, gold):
    from steer_opd.training.p0_protocol import graded_correct

    outcomes = read_json(panel / 'outcomes.json')['rows']
    rows = gather(panel)
    for r, o in zip(rows, outcomes, strict=True):
        assert r['question_id'] == o['q'] and r['student_sha256'] == o['sha256']
        r.update(sv_student_positive=o['correct'], sv_student_negative=o['wrong'])
    tasks, summary = build_solution_inputs(rows, tok, gold, cache, 4)
    assert not summary['skipped']
    assert sorted(i for i, _, _ in tasks) == [i for i, o in enumerate(outcomes) if o['wrong']]
    refs = {}
    for i, p, y in tasks:
        row = rows[i]
        q = row['question_id']
        assert y == row['token_ids']
        first = next((j for j, z in enumerate(outcomes) if z['q'] == q and z['eos'] and z['correct']), None)
        if first is None:
            source = 'teacher'
            rec = cache[q]
            assert rec['finish_reason'] == 'stop' and rec['stop_reason'] != 'repetition_detected'
            assert rec['question'] == row['question'] and str(rec['answer']) == gold[q]
            text = rec['text']
        else:
            source = 'student'
            text = tok.decode(
                rows[first]['token_ids'], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        assert graded_correct(text, gold[q])
        raw = row['question'] + '\nReference solution:\n' + text.strip() + '\nEnd of reference solution.'
        assert list(prompt_ids(tok, raw, enable_thinking=False)) == p
        item = refs.setdefault(
            q,
            dict(
                src=source,
                source_row=first,
                wrong=[],
                length=len(tok.encode(text, add_special_tokens=False)),
                has_box='\\boxed' in text,
                sha256=sha256(text.encode()).hexdigest(),
                tail=text[-90:],
            ),
        )
        item['wrong'].append(i)
    assert dict(Counter(v['src'] for v in refs.values() for _ in v['wrong'])) == summary['sources']
    summary.update(by_question=refs, questions=dict(Counter(v['src'] for v in refs.values())))
    return summary


def main():
    activate_verl()
    from transformers import AutoTokenizer

    cfg = read_json(ROOT / 'configs/opd/dapo_tpass_v76f_step2.json')
    base = ROOT / 'outputs/step_6_summary'
    plan = dict(
        input_data_dir=cfg['input_data_dir'],
        settings=dict(train_batch_size=32, total_steps=2),
        solution_cache=solution_manifest(cfg['training']['solution_manifest']),
        assets=dict(
            model_content_ids=read_json(base / 'v7/quick_pair.json')['training_conditions']['models']
        ),
    )
    gold = {
        q['id']: str(q['answer']) for q in read_json(ROOT / plan['input_data_dir'] / 'questions_source.json')
    }
    tok = AutoTokenizer.from_pretrained(ROOT / cfg['student'], local_files_only=True)
    cache = load_solutions(plan, gold)
    report = {}
    for name in ('vanilla', 'g2'):
        for step in (1, 2):
            panel = base / 'v7' / f'corrected_{name}_{step}'
            out = audit(panel, tok, cache, gold)
            if step == 1:
                pinned = read_json(base / 'v76_solution/binding.json')['references']
                assert {k: v['sha256'] for k, v in pinned.items()} == {
                    k: v['sha256'] for k, v in out['by_question'].items()
                }
            report[panel.name] = out
            print(panel.name, {k: v for k, v in out.items() if k != 'by_question'})
    assert report['corrected_vanilla_1'] == report['corrected_g2_1']
    atomic_json(base / 'v76_checks/source_audit.json', report)


if __name__ == '__main__':
    main()
