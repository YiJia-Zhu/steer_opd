"""Test changing only normal errors while keeping vanilla on all other trajectories."""

import json
import numpy as np
from v76_report import D, read, stats


def residuals():
    result = read(D / 'report.json')
    matrix = read(D / 'controls/gradients.json')
    g = matrix['gram']
    v = dict(zip(g, np.eye(len(g)), strict=True))
    gram = np.array([[g[i][j] for j in g] for i in g])

    def norm(x):
        return float(np.sqrt(x @ gram @ x))

    def cos(x, y):
        return float((x @ gram @ y) / norm(x) / norm(y))

    ratio = matrix['denominators']['external'] / matrix['denominators']['vanilla']
    ref = v['vanilla']
    wrong = ratio * v['external']
    correction = ref - wrong
    out = dict(
        nonwrong_to_wrong_cos=cos(correction, wrong),
        nonwrong_norm=norm(correction),
        original_wrong_norm=norm(wrong),
        vanilla_norm=norm(ref),
        methods={},
    )
    forks = result['details']
    styles = result['style_values'].values()
    arms = [
        ('vanilla', 'external', 1),
        ('restore', 'half', 1),
        ('residual', 'half', 2),
        ('residual_shuffled', 'half_shuffled', 2),
        ('sum', 'average', 2),
    ]
    rows = {}
    for k, arm, factor in arms:
        total = correction + ratio * factor * v[arm]
        scale = norm(ref) / norm(total)
        style = np.array([np.mean(r[arm], axis=0)[1] for r in styles])
        rows[k] = dict(
            style=style * factor,
            **{a: factor * np.array([r[arm][a] for r in forks]) for a in ['C', 'D', 'suppress']},
        )
        out['methods'][k] = dict(
            norm=norm(total),
            cosine=cos(ref, total),
            equalization=scale,
            retained=result['arms'][arm]['retained'] * factor,
            equal_retained=result['arms'][arm]['retained'] * factor * scale,
            raw={n: stats(x) for n, x in rows[k].items()},
            equal={n: stats(x * scale) for n, x in rows[k].items()},
        )
    out['contrasts'] = {}
    for control in ('vanilla', 'residual_shuffled', 'sum'):

        def factor(name):
            return out['methods'][name]['equalization']

        for normalize in (False, True):
            f, g = (factor('residual'), factor(control)) if normalize else (1.0, 1.0)
            key = ('equal_' if normalize else 'raw_') + 'residual_minus_' + control
            out['contrasts'][key] = {
                n: stats(x * f - rows[control][n] * g) for n, x in rows['residual'].items()
            }
    return out


if __name__ == '__main__':
    summary = residuals()
    (D / 'residual.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    for key, v in summary['methods'].items():
        print(
            key,
            'norm, cos, equal retention, style, D',
            round(v['norm'], 4),
            round(v['cosine'], 4),
            round(v['equal_retained'], 4),
            round(v['equal']['style']['mean'], 4),
            round(v['equal']['D']['mean'], 4),
        )
    for key, v in summary['contrasts'].items():
        print(key, {k: [round(x, 3) for x in (r['mean'], *r['ci95'])] for k, r in v.items()})
