"""Replay raw OPD on two fixed panels, preserving native span reductions and EOS."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
import torch

from steer_opd.training.losses import _span_means

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'outputs/step_6_summary/dapo_v1'
OUT = ROOT / 'outputs/step_6_summary/v7'


def replay(folder):
    def load(name):
        return torch.load(DATA / folder / f'{name}.pt', map_location='cpu', weights_only=False)
    rows, student = load('trajectories'), load('student_scores')
    teacher = (load('teacher_scores_all3')['vanilla'] if folder == 'step1_inbatch_cache'
               else load('vanilla_easysteer'))
    for r, s, t in zip(rows, student, teacher, strict=True):
        plan = r['alignment']
        ids = torch.tensor(plan['source_token_ids'])
        valid = torch.tensor(plan['alignment_mask'], dtype=torch.bool)
        assert len(ids) == len(s['logps']) == len(s['h16'])
        assert len(plan['native_response_ids']['teacher']) == len(t['logps'])
        # The older panels have a third tokenizer in the alignment. Reuse the saved boundaries.
        def means(role, raw):
            return _span_means(plan, raw, role, torch.zeros(len(ids)))
        slp = means('student', s['logps'])
        tlp = means('teacher', t['logps'])
        label = 'unfinished' if not r['normal_eos'] else ('right' if r['correct'] else 'wrong')
        yield dict(q=r['question_id'], seed=r['seed'], ids=ids, valid=valid, label=label,
                   s=slp, t=tlp, a=tlp-slp, h=s['h16'], text=r['text'])


def summarize(rows):
    result = dict(n=len(rows), questions=len({r['q'] for r in rows}), labels=Counter(r['label'] for r in rows))
    byq = defaultdict(lambda: defaultdict(list))
    for r in rows:
        byq[r['q']][r['label']].append(r)
    for label in result['labels']:
        group = [r for r in rows if r['label'] == label]
        def flat(k):
            return torch.cat([r[k][r['valid']] for r in group])
        a, s, t, h = map(flat, ('a','s','t','h'))
        ids = flat('ids')
        flags = dict(all=torch.ones_like(a, dtype=torch.bool), eos=ids == 151645,
                     unsure=h >= 0.5, s90=s > np.log(.9), t01=t < np.log(.01), t90=t > np.log(.9))
        stats = {}
        for flag, mask in flags.items():
            if not mask.any():
                continue
            stats[flag] = dict(tokens=int(mask.sum()), teacher_p=float(t[mask].exp().mean()),
                               student_p=float(s[mask].exp().mean()), mean_adv=float(a[mask].mean()),
                               frac_negative=float((a[mask] < 0).float().mean()),
                               abs_mass=float(a[mask].abs().sum()/a.abs().sum()),
                               square_mass=float(a[mask].square().sum()/a.square().sum()))
        result[label] = stats
        if label == 'right':
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(ROOT / 'assets/models/Qwen3-4B/tokenizer.json'))
            top = torch.bincount(ids, weights=a.clamp_max(0).square()).topk(20)
            result['top_squared_negative'] = [
                [int(i), tok.decode([i], skip_special_tokens=False), float(w/a.square().sum())]
                for i, w in zip(top.indices.tolist(),top.values.tolist())]
            result['eos_examples'] = [
                dict(q=r['q'],seed=r['seed'],tail=r['text'][-180:],s=float(r['s'][-1]),t=float(r['t'][-1]))
                for r in sorted(group,key=lambda r: float(r['a'][-1]))[:4] if r['ids'][-1]==151645]
    for target in ('wrong', 'unfinished'):
        groups = [b for b in byq.values() if b['right'] and b[target]]
        comparisons = {}
        for key in ('s','t','a','h'):
            def score(lst):
                return np.mean([float(r[key][r['valid']].mean()) for r in lst])
            delta = [score(b['right'])-score(b[target]) for b in groups]
            if delta:
                comparisons[key] = dict(n=len(delta), wins=int((np.array(delta)>0).sum()), mean=float(np.mean(delta)))
        result[f'right_minus_{target}'] = comparisons
    return result


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    for panel in ('step1_inbatch_cache','motivation_cache'):
        metrics = summarize(list(replay(panel)))
        (OUT / f'{panel}_scores.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False)+'\n')
        print(panel, metrics['questions'], metrics['labels'], metrics['right_minus_wrong'])
        print(metrics['top_squared_negative'][:10])
        for kind in metrics['labels']:
            print(kind, {k: [round(x,4) for x in v.values()] for k,v in metrics[kind].items()})
