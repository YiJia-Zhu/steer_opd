"""Read transient V6 teacher scores on ungraded cycles. Retain scalar aggregates only."""
import json
import os
import sys
import time

import numpy as np

from dapo_compare import SUMMARY, run_dir, sha
from dapo_cycles import suffix


def block_scores(ids, scores):
    """Compare identical blocks on the teacher's own token boundaries."""
    if len(ids) != len(scores):
        raise ValueError('Teacher logits are not aligned to the native response')
    period, duplicates = suffix(''.join(map(chr, ids)))
    if not period:
        return None
    start = len(ids) - duplicates - period
    blocks = np.asarray(scores[start:start+8*period], dtype=np.float64).reshape(8, period)
    if not np.isfinite(blocks).all() or blocks.max() > 1e-5:
        raise ValueError('Invalid observed logprobs')
    # The joint probability conditions on the student's prefix before each block.
    return np.stack((np.exp(blocks).mean(axis=1), (blocks >= np.log(.99)).mean(axis=1),
                     np.exp(blocks.sum(axis=1))), axis=1)


def observe(receipt_path, target):
    import torch

    folder = receipt_path.parent
    key = folder.name
    receipt = json.loads(receipt_path.read_text())
    requests = folder.parents[2]/'requests'
    manifest = json.loads((requests/f'{key}.json').read_text())
    values = folder/'observed_logps.pt'
    if (receipt['request_id'] != key or manifest['request_id'] != key
            or receipt['plan_binding'] != manifest['plan_binding'] or sha(values) != receipt['sha256']):
        raise ValueError('Teacher reply identity mismatch')
    scores = torch.load(values, map_location='cpu', weights_only=True)
    with np.load(requests/manifest['payload']['path'], allow_pickle=False) as archive:
        meta = json.loads(archive['metadata_utf8'].tobytes())['rows']
        student, so = archive['source_token_ids'], archive['source_token_ids_offsets']
        teacher, to = archive['native_teacher_token_ids'], archive['native_teacher_token_ids_offsets']
    if (receipt['source_ids'] != [row['source']['id'] for row in meta]
            or len(scores) != len(meta) or len(meta) != 128):
        raise ValueError('Teacher reply ordering mismatch')
    step, = {row['source']['dynamic_sv_step'] for row in meta}
    selected = []
    candidates = 0
    for i, row in enumerate(meta):
        if so[i+1]-so[i] != 16384:
            continue
        source = row['source']
        if source.get('sv_student_negative') or source.get('sv_student_positive'):
            continue
        period, _ = suffix(''.join(map(chr, student[so[i]:so[i+1]])))
        if period < 65:
            continue
        candidates += 1
        result = block_scores(teacher[to[i]:to[i+1]], scores[i].numpy())
        if result is not None:
            selected.append(result)
    table = np.array(selected).reshape(-1, 8, 3)
    metrics = dict(step=step, request_id=key, plan_binding=receipt['plan_binding'],
                   candidates=candidates, matched=len(table),
                   columns=['mean_p_observed', 'fraction_p_ge_099', 'joint_p_copy'],
                   sums=table.sum(axis=0).tolist(),
                   increases=(table[:, 7] > table[:, 1]).sum(axis=0).tolist())
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(metrics, indent=2)+'\n')
    temp.replace(target)
    print(step, candidates, len(table), table.mean(axis=0)[[0, 1, 7]] if len(table) else '', flush=True)


def monitor(pid):
    import psutil

    owner = psutil.Process(pid)
    directory = run_dir('v6', 64)/'scorer/batch/cache/teacher'
    results = SUMMARY/'teacher_cycles'/'v6'
    results.mkdir(parents=True, exist_ok=True)
    while owner.is_running():
        for receipt in directory.glob('*/complete.json'):
            target = results / (receipt.parent.name+'.json')
            if not target.exists():
                try:
                    observe(receipt, target)
                except FileNotFoundError:
                    pass  # The trainer retires transient files after each step.
        time.sleep(10)


if __name__ == '__main__':
    os.nice(15)
    monitor(int(sys.argv[1]))
