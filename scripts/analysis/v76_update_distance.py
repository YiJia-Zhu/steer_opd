"""Compare exported BF16 updates against their common origin on CPU."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from math import sqrt
from pathlib import Path

import torch
from safetensors import safe_open

from steer_opd.resumable_core import atomic_json, read_json
from v76_paths import BASE, LOW_KEYS, ROOT, student
from v76_pilot_cache import checkpoint_content_id, validate


def tensor_stats(origin, left, right, chunk=2**20):
    if not (origin.shape == left.shape == right.shape and origin.dtype == left.dtype == right.dtype):
        raise ValueError('Weight shape or dtype changed')
    stats = Counter()
    pieces = [x.reshape(-1).split(chunk) for x in (origin, left, right)]
    for start, x, y in zip(*pieces, strict=True):
        u = (x.float() - start.float()).double()
        v = (y.float() - start.float()).double()
        d = u - v
        stats.update(total=start.numel(), changed_left=int(torch.count_nonzero(u)),
                     changed_right=int(torch.count_nonzero(v)), different=int(torch.count_nonzero(d)),
                     left2=float(u @ u), right2=float(v @ v), gap2=float(d @ d), dot=float(u @ v))
    return stats


def reduce_stats(stats):
    left, right, gap = map(sqrt, (stats['left2'], stats['right2'], stats['gap2']))
    return dict(total=stats['total'], changed_left=stats['changed_left'], changed_right=stats['changed_right'],
                different=stats['different'], norm_left=left, norm_right=right, distance=gap,
                cosine=stats['dot'] / (left * right) if left and right else None,
                relative_distance=gap / left if left else None)


def weight_map(stack, model):
    files = model / 'model.safetensors.index.json'
    names = set(read_json(files)['weight_map'].values()) if files.exists() else {'model.safetensors'}
    weights = {}
    for name in sorted(names):
        data = stack.enter_context(safe_open(model / name, framework='pt', device='cpu'))
        for param in data.keys():
            if param in weights:
                raise ValueError('Duplicate tensor')
            weights[param] = data
    return weights


def audit(key, first, second):
    root = BASE / key
    origin = ROOT / student(key)
    model = checkpoint_content_id(origin)
    packet = sha256((root / 'inputs.pt').read_bytes()).hexdigest()
    request = read_json(root / 'score_meta.json')['request']
    folders, receipts = [origin], []
    for rel in (first, second):
        path = (root / rel).resolve()
        if path.parent.parent != root:
            raise ValueError('Expected a frozen pilot of the same student')
        receipt = read_json(path / 'updated.json')
        assert receipt['arm'] == path.name and receipt['original'] == model
        assert receipt['sha'] == packet and receipt['binding'] == request and receipt['lr'] == 1e-6
        validate(path / 'frozen_update', receipt)
        folders.append(path / 'frozen_update')
        receipts.append(receipt)
    groups = defaultdict(Counter)
    with ExitStack() as stack:
        maps = [weight_map(stack, folder) for folder in folders]
        if not maps[0].keys() == maps[1].keys() == maps[2].keys():
            raise ValueError('Different parameter sets')
        for name in sorted(maps[0]):
            block = '.'.join(name.split('.')[:3]) if name.startswith('model.layers.') else name
            params = [m[name].get_tensor(name) for m in maps]
            assert params[0].dtype == torch.bfloat16
            stats = tensor_stats(*params)
            groups[block].update(stats)
            groups['all'].update(stats)
    result = {name: reduce_stats(stats) for name, stats in groups.items()}
    dest = root / second / f'distance_from_{first.parent.name}_{first.name}.json'
    atomic_json(dest, dict(left=receipts[0], right=receipts[1], results=result))
    print(dest, result['all'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('key', choices=LOW_KEYS.values())
    p.add_argument('first', type=Path)
    p.add_argument('second', type=Path)
    args = p.parse_args()
    audit(args.key, args.first, args.second)
