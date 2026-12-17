"""Compare the two initial student templates and inspect generated closing tags."""

from collections import Counter
import numpy as np

from v76_answer_audit import activate_verl, gold_answers, method
from v76_benchmarks import PILOT, responses
from v76_report import D, ROOT, read
from v7_compare import panel, variances
from dapo_compare import paired
from steer_opd.resumable_core import atomic_json

# The empty, already closed thinking block in the Qwen3 non-thinking prompt.
OPEN, CLOSE = 151667, 151668
EMPTY = (OPEN, 271, CLOSE, 271)


def tags(rows):
    ids = [r['token_ids'] for r in rows]
    return dict(
        n=len(ids),
        first=sum(seq[0] == CLOSE for seq in ids),
        any_close=sum(CLOSE in seq for seq in ids),
        any_open=sum(OPEN in seq for seq in ids),
        close_counts=dict(Counter(seq.count(CLOSE) for seq in ids)),
    )


def training():
    report = read(D / 'formal_training_32.json')
    result = {}
    for arm in ('vanilla', 'v76g'):
        batches = result[arm] = []
        for step in range(1, 33):
            folder = D / ('steps24' if step <= 24 else 'steps32') / arm / f'{step:02d}'
            with np.load(next(folder.glob('*.npz'))) as z:
                ids = np.split(z['source_token_ids'], z['source_token_ids_offsets'][1:-1])
                prompts = np.split(z['source_prompt_token_ids'], z['source_prompt_token_ids_offsets'][1:-1])
                assert len(ids) == len(prompts) == 128 and all(tuple(p[-4:]) == EMPTY for p in prompts)
                batch = report['methods'][arm]['per_batch'][step - 1]
                assert sum(map(len, ids)) == batch['tokens']
                batches.append(dict(step=step, **batch, **tags([{'token_ids': x.tolist()} for x in ids])))
    return result


def contrast(control, trial):
    values = {b: trial[b] - control[b] for b in PILOT}
    rng = np.random.default_rng(42)
    return dict(**paired(list(values.values()), rng), variance_pp2=variances(values),
                by_benchmark={b: paired([v], rng) for b, v in values.items()})


def main():
    activate_verl()
    gold = gold_answers()
    report = dict(training=training(), evaluations={}, contrasts={})
    expected = None
    scores = {}
    outcomes = {}
    paths = [(f'initial_{mode}', ROOT / f'outputs/step_5_eval/v7/initial_qwen3_4b_16k_thinking_{mode}', 0)
             for mode in ('off', 'on')]
    for step in (24, 32):
        paths.extend((f'{m}_{step}', ROOT / p, step)
                     for m, p in read(D / f'benchmarks{step}.json')['folders'].items() if m in ('vanilla', 'v76g'))
    for name, path, step in paths:
        values, prompts, slots, _, summary = panel(path, step)
        if expected is None:
            expected = prompts
            assert all(v[-4:] == EMPTY for v in prompts.values())
        assert summary.get('enable_thinking', False) == (name == 'initial_on')
        if name == 'initial_on':
            assert {k: v + EMPTY for k, v in prompts.items()} == expected
        else:
            assert prompts == expected
        rows = responses(path)
        counts, _, metrics = method(rows, gold)
        outcomes[name] = {k: r['correct'] for k, r in rows.items()}
        for b in PILOT:
            np.testing.assert_equal(values[b], metrics['official'][b])
        scores[name] = {k: metrics[k] for k in ('official', 'normal_last_box')}
        report['evaluations'][name] = dict(
            summary=summary, counts=counts,
            tags={b: tags([r for key, r in rows.items() if key[0] == b]) for b in PILOT},
            macro={k: float(100 * np.mean([a.mean() for a in v.values()])) for k, v in scores[name].items()},
            aime_slots=(100 * slots['AIME2025']).tolist(),
        )
        print(name, report['evaluations'][name]['macro'], flush=True)
    report['overlap'] = {}
    for b in PILOT:
        gained = [k for k, v in outcomes['v76g_24'].items()
                  if k[0] == b and v and not outcomes['vanilla_24'][k]]
        report['overlap'][b] = dict(
            gained=len(gained), initial_on_correct=sum(outcomes['initial_on'][k] for k in gained),
            initial_off_correct=sum(outcomes['initial_off'][k] for k in gained),
        )
    for control, trial in [('initial_off', 'initial_on'), ('initial_off', 'vanilla_24'),
                           ('initial_off', 'v76g_24'), ('initial_on', 'v76g_24'), ('initial_on', 'v76g_32')]:
        result = {k: contrast(x, scores[trial][k]) for k, x in scores[control].items()}
        report['contrasts'][trial + '_minus_' + control] = result
        print(trial, control, [(k, v['delta_pp'], v['ci95_pp']) for k, v in result.items()])
    atomic_json(D / 'modes.json', report)


if __name__ == '__main__':
    main()
