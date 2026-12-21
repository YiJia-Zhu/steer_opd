"""Observe transient student token streams. Keep aggregate cycle counts only."""
import json
import os
import time

import numpy as np

from dapo_compare import SUMMARY, run_dir
from dapo_diagnose import LONG_CYCLE


def suffix(tokens):
    # A cyclic shift is also an exact period. Skip the first occurrence when counting duplicates.
    for period in range(1, min(512, len(tokens)//8)+1):
        if tokens[-period*8:] != tokens[-period:]*8:
            continue
        n = period*8
        while n < len(tokens) and tokens[-n-1] == tokens[-n-1+period]:
            n += 1
        return period, n-period
    return 0, 0


def observe(path, method):
    manifest = json.loads(path.read_text())
    target = SUMMARY / 'cycles' / method / path.name
    if target.exists():
        return
    with np.load(path.parent/manifest['payload']['path'], allow_pickle=False) as z:
        tokens, offsets = z['source_token_ids'], z['source_token_ids_offsets']
        meta = json.loads(z['metadata_utf8'].tobytes())['rows']
    steps = {r['source']['dynamic_sv_step'] for r in meta}
    step, = steps
    if len(meta) != 128 or len(offsets) != 129:
        raise ValueError('Incomplete request')
    counts = dict(trajectories=128, tokens=len(tokens), clipped=0, clipped_cycle=0,
                  clipped_periodic_suffix=0, clipped_suffix_duplicates=0,
                  clipped_cycle_wrong_only=0, negative=0, negative_tokens=0)
    for i, r in enumerate(meta):
        ids = tokens[offsets[i]:offsets[i+1]]
        negative = bool(r['source'].get('sv_student_negative'))
        counts['negative'] += int(negative)
        counts['negative_tokens'] += len(ids)*negative
        if len(ids) != 16384:
            continue
        counts['clipped'] += 1
        encoded = ''.join(map(chr, ids))
        cycle = LONG_CYCLE.search(encoded)
        if cycle:
            counts['clipped_cycle'] += 1
            counts['clipped_cycle_wrong_only'] += int(negative)
        period, duplicates = suffix(encoded)
        if 65 <= period <= 512:
            counts['clipped_periodic_suffix'] += 1
            counts['clipped_suffix_duplicates'] += duplicates
    result = dict(method=method, step=step, plan_binding=manifest['plan_binding'],
                  request_id=manifest['request_id'], **counts)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2)+'\n')
    temp.replace(target)
    print(method, step, counts, flush=True)


def monitor():
    import psutil
    import sys
    owner = psutil.Process(int(sys.argv[1]))
    while owner.is_running():
        for method in ('v51', 'v6'):
            directory = run_dir(method, 64)/'scorer/batch/requests'
            for path in directory.glob('*.json'):
                try:
                    observe(path, method)
                except FileNotFoundError:
                    pass
        time.sleep(15)


if __name__ == '__main__':
    os.nice(15)
    monitor()
