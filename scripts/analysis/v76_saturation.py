"""Count confident actions opposed by both scorers at one-to-one aligned tokens."""

import numpy as np
import torch

from v76_report import D, read
from steer_opd.resumable_core import atomic_json


def main():
    data = torch.load(D / 'controls/inputs.pt', map_location='cpu', weights_only=True)
    a, mean, shuffled = [
        torch.cat(data['inputs'][k]).double().numpy() for k in ['external', 'average', 'average_shuffled']
    ]
    baseline = D.parent / 'v7'
    lp = torch.load(baseline / 'replay.pt', map_location='cpu', weights_only=True)['single'].double().numpy()
    ids = np.concatenate([t['token_ids'] for t in data['rows']])
    sizes = [len(t['token_ids']) for t in data['rows']]
    rows = np.repeat(np.arange(len(sizes)), sizes)
    offsets = np.arange(len(ids)) - np.repeat(np.r_[0, np.cumsum(sizes)[:-1]], sizes)
    refs = read(D / 'source_audit.json')['corrected_vanilla_1']['by_question']
    wrong = np.isin(rows, [i for ref in refs.values() for i in ref['wrong']])
    src, ext, same, other = map(np.exp, [lp, lp + a, lp + 2 * mean - a, lp + 2 * shuffled - a])
    with np.load(next((baseline / 'corrected_vanilla_1').glob('*.npz'))) as f:
        span = f['unit_ranges']
        assert f['unit_valid'].all() and np.array_equal(f['source_token_ids'], ids)
    one = np.repeat((span[:, :, 1] - span[:, :, 0] == 1).all(axis=1), span[:, 0, 1] - span[:, 0, 0])
    assert len(one) == len(ids)
    out = {'eligible': int(sum(one & wrong)), 'sweep': {}}
    for z in [0.5, 0.8, 0.9, 0.95, 0.99, 0.999]:
        eligible = wrong & one & (src >= z) & (ext < 0.5)
        mask = eligible & (same < 0.5)
        count = lambda f: int(np.count_nonzero(mask & f))
        out['sweep'][str(z)] = dict(
            same=int(mask.sum()), shuffled=int(sum(eligible & (other < 0.5))),
            shared=count(other < 0.5), first=count(offsets == 0),
            formatting=count(np.isin(ids, [1654, 3070, 1447])),
            digits=count((ids >= 15) & (ids <= 24)), rows=int(np.unique(rows[mask]).size),
        )
        if z == 0.95:
            out['examples'] = [dict(
                row=int(rows[i]), pos=int(offsets[i]), token=int(ids[i]),
                probs=[float(x[i]) for x in (src, ext, same, other)],
            ) for i in np.flatnonzero(mask)]
    atomic_json(D / 'saturation.json', out)
    print(out['eligible'], out['sweep'])


if __name__ == '__main__':
    main()
