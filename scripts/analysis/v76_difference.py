"""How much of the full-solution shift survives a same-source, length-matched null reference?"""

import json
import numpy as np
import torch

from v76_report import read, stats, D


def indicators():
    matrix = read(D / 'controls/gradients.json')
    g = matrix['gram']
    v = dict(zip(g, np.eye(len(g)), strict=True))
    gram = np.array([[g[i][j] for j in g] for i in g])

    def norm(x):
        return float(np.sqrt(x @ gram @ x))

    def cos(x, y):
        return float(x @ gram @ y / norm(x) / norm(y))

    a = v['external']
    b = 2 * v['average'] - a
    u = 2 * v['average_shuffled'] - a
    s = v['positive']
    van = v['vanilla']
    conf = b - u
    r = matrix['denominators']['external'] / matrix['denominators']['vanilla']
    out = dict(
        same_norm=norm(b),
        null_norm=norm(u),
        same_null_cos=cos(b, u),
        diff_norm=norm(conf),
        diff_external_cos=cos(conf, a),
        diff_positive_cos=cos(conf, s),
    )
    forks = read(D / 'report.json')['details']
    cases = read(D / 'cases.json')['records']
    scores = read(D / 'scores.json')['scores']
    data = torch.load(D / 'controls/inputs.pt', weights_only=True, map_location='cpu')

    def flat(key):
        return torch.cat(data['inputs'][key]).double().numpy()

    teacher = flat('external')
    same = 2 * flat('average') - teacher
    null = 2 * flat('average_shuffled') - teacher
    seq = np.concatenate([x['token_ids'] for x in data['rows']])
    old = (
        torch.load(D.parent / 'v7/replay.pt', weights_only=True, map_location='cpu')['single']
        .double()
        .numpy()
    )
    n = np.array([len(x['token_ids']) for x in data['rows']])
    offset = np.r_[0, np.cumsum(n)]
    neg = [r['i'] for r in read(D.parent / 'v76_solution' / 'binding.json')['wrong_rows']]
    wrong = np.repeat(np.isin(np.arange(len(n)), neg), n)
    marker = np.isin(seq, [1654, 3070, 1447])
    windows = np.concatenate(
        [np.convolve(np.array(t['token_ids']) == 79075, np.ones(33), mode='same') > 0 for t in data['rows']]
    )
    out['signals'] = {}
    for name, coef in [
        ('external', [1, 0, 0]),
        ('hint', [0, 1, 0]),
        ('null', [0, 0, 1]),
        ('delta', [0, 1, -1]),
        ('sum', [1, 1, 0]),
        ('reversed', [1, -1, 0]),
        ('placebo', [1, 0, -1]),
        ('self_reverse', [0, -1, 0]),
        ('self_control', [0, 0, -1]),
        ('centered', [1, 1, -1]),
    ]:
        x, y, z = coef

        def f(vals):
            return (
                x * vals['external']
                + y * vals['self']
                + z * (2 * vals['average_shuffled'] - vals['external'])
            )

        fork = {
            k: np.array([f({m: t[m][k] for m in ('external', 'self', 'average_shuffled')}) for t in forks])
            for k in ['C', 'D', 'suppress']
        }
        j = int(np.argmax(fork['C']))
        style = []
        for rec, t in zip(cases, scores, strict=True):
            if rec['kind'] == 'branch':
                continue
            lp = np.array(t['original'])[0]
            a0 = np.array(rec['teacher'])[0] - lp
            shift = x * a0 + y * (np.array(t['same'])[0] - lp) + z * (np.array(t['shuffled'])[0] - lp)
            style.append(abs(shift[1] * (1 + np.exp(lp[0]) - np.exp(lp[1]))))
        signal = teacher * x + same * y + null * z
        e = (signal * (1 - np.exp(old))) ** 2
        total = e.sum()
        share = lambda mask: float(e[mask].sum() / total)
        vector = x * a + y * b + z * u
        stats_row = dict(
            norm=norm(vector),
            style=stats(np.array(style).reshape(-1, 2).mean(1)),
            D=stats(fork['D']),
            C=stats(fork['C']),
            C_without_max=stats(np.delete(fork['C'], j)),
            strongest=forks[j]['index'],
            max_C=float(fork['C'][j]),
            energy=float(total),
            markers=share(marker),
            near_box=share(windows),
            share_first=share((np.arange(len(e)) - np.repeat(offset[:-1], n)) < 128),
            first_token=share(offset[:-1]),
            top1=share(np.argsort(e)[-int(wrong.sum() * 0.01) :]),
            largest_row=share(np.repeat(np.arange(len(n)) == np.argmax(np.add.reduceat(e, offset[:-1])), n)),
            avg_signal=float(signal[wrong].mean()),
            eos_mean=float(signal[(offset[1:] - 1)[neg]].mean()),
        )
        if name in ('centered', 'placebo', 'reversed', 'self_reverse', 'self_control'):
            total_vec = van + r * (vector - a)
            stats_row.update(
                total_vanilla_norm=norm(total_vec),
                cos_vanilla=cos(total_vec, van),
                g2_total_norm=norm(vector + s),
                cos_g2=cos(vector + s, a + s),
                C_gain=stats(fork['C'] - np.array([d['external']['C'] for d in forks])),
                D_gain=stats(fork['D'] - np.array([d['external']['D'] for d in forks])),
            )
        out['signals'][name] = stats_row
    return out


if __name__ == '__main__':
    result = indicators()
    (D / 'difference.json').write_text(json.dumps(result, indent=1, allow_nan=False) + '\n')
    print({k: v for k, v in result.items() if k != 'signals'})
    for key, z in result['signals'].items():
        print(key, {k: round(v['mean'] if isinstance(v, dict) else v, 4) for k, v in z.items()})
