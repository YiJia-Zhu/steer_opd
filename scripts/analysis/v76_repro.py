"""Check two independent pilot launches without pooling repeated questions."""

import argparse
from collections import Counter
from hashlib import sha256
import os

import numpy as np

from steer_opd.resumable_core import atomic_json, read_json
from v76_acceptance import offline_rows
from v76_paths import BASE, LOW_KEYS
from v76_update_repeat import delta


def initial_overlap(root, small='panel_0_32', large='panel_0_64'):
    """Describe reused initial questions across protocols without pooling them."""
    sizes, runs = [], []
    for name in (small, large):
        folder = root / name
        r = read_json(folder / 'initial/results.json')
        ids = read_json(folder / 'ids.json')
        items = read_json(folder / 'items.json')
        assert r['items'] == sha256((folder / 'items.json').read_bytes()).hexdigest()
        assert len(ids) == len(items['qset'])
        assert len(ids) == len(set(ids)) and len(r['rows']) == 4 * len(ids)
        assert r['update'] == read_json(folder / 'initial/updated.json')
        assert r['update']['arm'] == 'initial' and r['update']['lr'] == 0
        assert r['update']['original'] == r['update']['model'] == items['model']
        sizes.append(len(ids))
        runs.append((ids, items, r))
    n, m = sizes
    (ids, items, a), (other, more, b) = runs
    if n >= m or other[:n] != ids or more['qset'][:n] != items['qset']:
        raise ValueError('Not the same prefix of questions')
    for key in ('update', 'sampling', 'repetition'):
        if a[key] != b[key]:
            raise ValueError(f'Mismatched {key}')
    left, right = a['rows'], b['rows'][:4*n]
    pairs = list(zip(left, right, strict=True))
    assert all((x['q'], x['gold'], x['seed']) == (y['q'], y['gold'], y['seed']) for x, y in pairs)
    prompt_ids = all(r.get('prompt_token_ids') for pair in pairs for r in pair)
    if prompt_ids:
        assert all(x['prompt_token_ids'] == y['prompt_token_ids'] for x, y in pairs)
    scores = [np.array([r['correct'] for r in rows]).reshape(-1, 4) for rows in (left, right)]
    return dict(panels=[small, large], sizes=sizes, compared=len(left), model=a['update']['model'],
                matched_prompt_ids=bool(prompt_ids), rollouts=[a['rollout'], b['rollout']],
                identical_text=sum(x['text'] == y['text'] for x, y in pairs),
                correct=[int(v.sum()) for v in scores], delta=delta(*scores),
                flips=Counter(x['stop'] + '_to_' + y['stop'] for x, y in pairs if x['correct'] != y['correct']))


def differences(left, right):
    """Old runs keep decoded text only. Never infer generated IDs by retokenizing."""
    reference, _ = offline_rows(left)
    offline_rows(right, reference)
    if left['items'] != right['items'] or left['update'] != right['update']:
        raise ValueError('A fixed-weight replay requires identical questions and update receipts')
    audited = 'engine_audit' in left['rollout']
    changed = []
    scores = []
    for result in [left, right]:
        scores.append(np.array([r['stop'] == 'stop' and r['correct'] for r in result['rows']]).reshape(-1, 4))
    token_count = 0
    for i, (a, b) in enumerate(zip(left['rows'], right['rows'], strict=True)):
        if audited:
            token_count += len(a['token_ids'])
        if a == b:
            continue
        change = dict(index=i, q=a['q'], seed=a['seed'],
                      text=a['text'] != b['text'], stop=a['stop'] != b['stop'],
                      grade=a['correct'] != b['correct'], lengths=[a['length'], b['length']],
                      common_chars=len(os.path.commonprefix([a['text'], b['text']])))
        if audited:
            change['tokens'] = a['token_ids'] != b['token_ids']
            change['common_tokens'] = len(os.path.commonprefix([a['token_ids'], b['token_ids']]))
        changed.append(change)
    summary = dict(
        checkpoint=left['update']['model'], engine=left['rollout'].get('engine_audit'),
        correct=[int(s.sum()) for s in scores], responses=int(scores[0].size),
        delta=delta(*scores), changed=changed, exact_rows=int(scores[0].size) - len(changed),
        first_16_changed=sum(r['index'] < 16 for r in changed),
        flips=[r['index'] for r in changed if r['grade']],
        text_changed=sum(r['text'] for r in changed), stop_changed=sum(r['stop'] for r in changed),
    )
    if audited:
        summary.update(first_token_count=token_count, sequences_changed=sum(r['tokens'] for r in changed))
    return summary


def audit(root, names, arm):
    results = []
    packet = sha256((root / 'inputs.pt').read_bytes()).hexdigest()
    meta = read_json(root / 'score_meta.json')
    for name in names:
        path = root / name
        result = read_json(path / arm / 'results.json')
        details = read_json(path / 'comparison.json')['methods'][arm]
        u = result['update']
        assert u == read_json(path / arm / 'updated.json') == details['update']
        assert u['arm'] == arm and u['original'] == meta['model']
        assert u['sha'] == packet and u['binding'] == meta['request']
        assert result['items'] == sha256((path / 'items.json').read_bytes()).hexdigest()
        assert len(result['rows']) == 4 * len(read_json(path / 'ids.json'))
        assert sum(x['stop'] == 'stop' and x['correct'] for x in result['rows']) == details['correct']
        results.append(result)
    assert read_json(root / names[0] / 'ids.json') == read_json(root / names[1] / 'ids.json')
    return dict(panels=names, arm=arm, **differences(*results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('key', choices=LOW_KEYS.values())
    parser.add_argument('panels', nargs=2)
    parser.add_argument('--arm', default='vanilla_lr1e6')
    parser.add_argument('--initial-overlap', action='store_true')
    args = parser.parse_args()
    if args.panels[0] == args.panels[1]:
        parser.error('Supply two distinct launches')
    root = BASE / args.key
    if args.initial_overlap:
        report = initial_overlap(root, *args.panels)
        atomic_json(root / args.panels[1] / 'initial' / 'overlap.json', report)
        print(args.key, report['correct'], report['identical_text'], report['flips'], report['delta'])
        raise SystemExit(0)
    report = audit(root, args.panels, args.arm)
    atomic_json(root / args.panels[1] / args.arm / 'fixed_replay.json', report)
    print({k: v for k, v in report.items() if k != 'changed'})
