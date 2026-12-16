"""Check token logit gradients and rollout length effects on the independent pilot."""
from collections import Counter
from pathlib import Path
import json
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'runtime/training'))
from v7_update import inputs, OUT
from v7 import verified_residual


def fractions(value, flag):
    # On a sampled token, ||e_i - P||^2 is in [(1-P_i)^2, 2*(1-P_i)^2].
    share = float(value[flag].sum()/value.sum())
    return {'proxy': share, 'lower': share/(2-share), 'upper': 2*share/(1+share)}


def audit():
    rows, mask, variants, metrics = inputs()
    counts = Counter(r['question_id'] for r in rows if r['label']=='positive')
    group = torch.tensor([counts[r['question_id']] for r in rows])
    pos = torch.tensor([r['label']=='positive' for r in rows])
    # Alternatives are offline counterfactuals on identical data. No selection by benchmark accuracy.
    raw = variants['vanilla']
    reward, rate = pos.float()[:, None], group[:, None]/4
    variants['additive'] = raw + reward - rate
    variants['bounded_teacher'] = 2*torch.tanh(raw/2)
    variants['symmetric'] = 2*torch.tanh(variants['v7']/2)
    variants['anchored'] = torch.logaddexp(raw, reward.log1p()) - (2+rate).log()
    variants['odds'] = verified_residual(raw, pos[:, None], group[:, None].float(), 4)
    pad = torch.nn.utils.rnn.pad_sequence
    ids = pad([torch.tensor(r['token_ids']) for r in rows], batch_first=True)
    raw_lp = pad([r['student_logps'].float() for r in rows], batch_first=True)
    assert torch.isfinite(raw_lp[mask]).all() and (raw_lp[mask] <= 1e-5).all()
    # Native student token probabilities, independent of span grouping in the teacher contrast.
    slope = (1-raw_lp.double().exp())*mask
    indicators = {
        'first32': torch.arange(mask.size(1))[None,:].expand_as(mask)<32,
        'format': (ids==1654)|(ids==3070)|(ids==1447),
        'eos': ids==151645,
        'large_negative': variants['vanilla'] < -4,
        'after4k': torch.arange(mask.size(1))[None,:].expand_as(mask)>=4096,
    }
    results = {'stats': metrics, 'successes_per_group': dict(Counter(group[::4].tolist()))}
    assert all(len({x['question_id'] for x in rows[j:j+4]})==1 for j in range(0,len(rows),4))
    for method, a in variants.items():
        mass = (a.double()*slope).square()
        report = {}
        for key, sel in {
            'all': torch.ones(len(rows),dtype=torch.bool),
            'all_failed': group==0,
            'mixed_success': pos & (group<4),
            'mixed_failure': ~pos & (group>0),
            'all_success': group==4,
            'invalid': torch.tensor([r['label']=='invalid' for r in rows]),
            'success':pos,
        }.items():
            valid = mask & sel[:,None]
            if not valid.any():
                continue
            report[key] = dict(n=int(sel.sum()), tokens=int(valid.sum()), mass=float(mass[sel].sum()),
                               share=fractions(mass,valid),
                               by_feature={k:fractions(mass[valid],flag[valid]) for k,flag in indicators.items()})
        results[method]=report
    results['examples']=[]
    for i,r in enumerate(rows):
        if group[i] in (0,4):
            continue
        a=variants['vanilla'][i]
        j=int(a.masked_fill(~mask[i], 0).argmin())
        results['examples'].append(dict(id=r['id'], label=r['label'], n=int(mask[i].sum()), token=int(ids[i,j]),
            min_pos=j, before=float(a[j]), after=float(variants['v7'][i,j]), odds=float(variants['odds'][i,j]),
            student_p=float(raw_lp[i,j].exp()),
            opening=r['text'][:95], tail=r['text'][-100:]))
    return results


if __name__ == '__main__':
    result=audit()
    (OUT/'mass32.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(result['successes_per_group'])
    for key in ['vanilla','v7','additive','bounded_teacher','symmetric','anchored','odds']:
        print(key)
        for label,report in result[key].items():
            print(label,report['n'],report['tokens'],round(report['mass']),round(report['share']['proxy'],3),
                  {k:round(f['proxy'],4) for k,f in report['by_feature'].items()})
