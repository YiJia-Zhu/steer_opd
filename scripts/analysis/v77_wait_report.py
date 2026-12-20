"""Reproduce the two-step Wait-only checks and comparisons on the Qwen panel."""
import argparse
import csv
from pathlib import Path
from statistics import median

import torch

from v77_eval import compare, grade, initial_source
from v77_report import audit
from v77_stage import MODELS, activate_verl, read, save, tokenizer
from v77_think_report import answer_layout, markers, OFF
from v77_wait import ARM, ROOT, WAIT, prepare

CONTROLS = ('initial', 'vanilla', 'grpo', 'bare_sum', 'repel_sum')


def wait_stats(records):
    n = len(records)
    tokens = sum(r['length'] for r in records)
    counts = [r['waits'] for r in records]
    normal = [r for r in records if r['stop'] == 'stop']
    normal_tokens = sum(r['length'] for r in normal)
    normal_wait = sum(r['waits'] for r in normal)
    return dict(n=n, correct=sum(r['correct'] for r in records), strict=sum(r['strict'] for r in records),
                stop=len(normal),
                limit=sum(r['stop'] == 'length' for r in records),
                repeat=sum(r['stop'] == 'repeat' for r in records),
                median_length=median(r['length'] for r in records), tokens=tokens,
                any_wait=sum(c > 0 for c in counts), total_wait=sum(counts),
                wait_per_10k=round(sum(counts)*10000/tokens, 3), max_wait=max(counts),
                normal_any_wait=sum(r['waits'] > 0 for r in normal),
                normal_wait_per_10k=round(normal_wait*10000/normal_tokens, 3) if normal_tokens else None,
                first_512=sum(r['early'] for r in records),
                heading_box_close=sum(r['tail'] for r in records),
                first_close=sum(r['kind'] == 'first_close' for r in records),
                late_close=sum(r['kind'] == 'late_close' for r in records),
                open_tag=sum(r['kind'] in ('paired', 'open_only') for r in records))


def records(arm, kind, tok):
    orig = kind == 'eval' and arm == 'initial'
    raw = read(initial_source('qwen')) if orig else read(ROOT/arm/f'{kind}.json')['rows']
    results = grade('qwen', arm, kind)
    rows = []
    for x, r in zip(raw, results['rows'], strict=True):
        text, y = x['text'], x['token_ids' if orig else 'y']
        assert len(y) == r['length']
        early = bool(WAIT.search(tok.decode(y[:512], skip_special_tokens=False, clean_up_tokenization_spaces=False)))
        rows.append(dict(r, waits=len(WAIT.findall(text)), early=early, kind=markers(y), tail=answer_layout(text)[-1]))
    return rows


def verify(tok):
    report, scores = audit('qwen', ARM)
    bare = audit('qwen', 'bare_sum')[0]['bare_sum']['provenance']
    meta = report[ARM]['provenance']
    for key in ('first_rows', 'sampling', 'repetition'):
        assert meta[key] == bare[key]
    for j, (u, v) in enumerate(zip(meta['updates'], bare['updates'], strict=True), 1):
        assert all(u[k] == v[k] for k in ('model', 'lr', 'backward_source', 'optimizer_source', 'gpu'))
        prepare(j)  # Rebuild the training inputs and compare to the saved packets.
        task = torch.load(ROOT/ARM/f'step{j}.pt', map_location='cpu', weights_only=True)
        flags = read((ROOT if j == 1 else ROOT/ARM)/f'grades{j}.json')['flags']
        for row, w, (_, good, bad) in zip(task['rows'], task['weights'], flags, strict=True):
            assert row['prompt_token_ids'][-4:] == OFF
            assert ((w == 0) | (w == 1)).all() and not (good and bad)
            y = row['token_ids']
            assert int(w.sum()) == (len(WAIT.findall(tok.decode(y))) if bad else 0)
            assert all(tok.decode([y[i]]).strip().lower() == 'wait' for i in w.nonzero().flatten().tolist())
    save(ROOT/ARM/'audit2.json', dict(results=report, scores=scores))


def export(path, pilot):
    tok = tokenizer(MODELS['qwen'])
    if not pilot:
        verify(tok)
    results, paired = [], []
    for kind in (['pilot'] if pilot else ['pilot', 'eval']):
        assert all(p[-4:] == OFF for p, _ in read(ROOT/f'{kind}.json')['inputs'])
        controls = ('initial186', *CONTROLS[1:]) if kind == 'pilot' else CONTROLS
        panel = {arm: records(arm, kind, tok) for arm in (*controls, ARM)}
        for arm, rows in panel.items():
            groups = [('DAPO', rows)] if kind == 'pilot' else [('MATH', rows[:500]), ('AIME', rows[500:])]
            for suite, part in groups:
                results.append(dict(arm=arm, suite=suite, **wait_stats(part)))
            print(arm, kind, wait_stats(rows), flush=True)
        candidate = panel[ARM]
        for arm in controls:
            other = panel[arm]
            fixed = [(a, b) for a, b in zip(candidate, other, strict=True) if min(a['length'], b['length']) >= 512]
            d = dict(kind=kind, arm=ARM, ref=arm, both_512=len(fixed),
                     wait_first_512=sum(a['early'] for a, b in fixed), ref_first_512=sum(b['early'] for a, b in fixed))
            for field in ('correct', 'strict'):
                stats = compare(candidate, other, kind, field)
                d[field+'_pp'], d[field+'_lo'], d[field+'_hi'] = (
                    round(v, 3) for v in (stats['delta_pp'], *stats['ci']))
            paired.append(d)
    for out, data in ((path, results), (path.with_name(path.stem+'_paired.csv'), paired)):
        with out.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--csv', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    activate_verl()
    export(args.csv, args.pilot)
