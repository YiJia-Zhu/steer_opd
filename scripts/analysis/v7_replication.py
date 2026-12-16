"""Verify two one-step DAPO runs against the submitted packet and score by question."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from dapo_compare import paired

OUT = ROOT / 'outputs/step_6_summary/v7'
PANEL = OUT / 'replication'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def verify():
    from steer_opd.sft_baseline import final_boxed_answer
    from steer_opd.training.verl_entry import activate_verl
    from steer_opd.training.p0_protocol import graded_correct
    from steer_opd.generation_policy import student_sampling, REPETITION_DETECTION
    activate_verl()
    items = read(PANEL/'items.json')
    ctrl = read(OUT/'quick_pair.json')['training_conditions']
    qids = read(OUT/'replication_ids.json')
    assert len(qids) == len(set(qids)) == len(items['qset']) == 96
    assert items['sha'] == sha(PANEL/'weights.pt') and items['model'] == ctrl['models']['student']
    diag = read(ROOT/'data/opd/dapo_diag_n1024_v1/questions_source.json')
    qs = {q['id']:q for q in diag[160:]}
    train = read(ROOT/'data/opd/dapo_tpass_n10336_opd_train_v1/questions_source.json')
    excluded = {q['question'] for q in train+diag[:160]}
    for i,(q,desc) in enumerate(zip(qids,items['qset'],strict=True)):
        assert desc==dict(id=f'q{i:03d}',question=qs[q]['question'],answer=qs[q]['answer'])
        assert qs[q]['question'] not in excluded
    report = {'questions':96,'input_sha':sha(PANEL/'items.json'),'methods':{}}
    outcomes = {}
    scores = {}
    for arm, name in [('a','vanilla'),('b','v72')]:
        result = read(PANEL/f'task_{arm}/results.json')
        update = result['update']
        assert update['arm']==arm and update['sha']==items['sha'] and update['original']==items['model']
        assert result['items']==report['input_sha'] and result['repetition']==REPETITION_DETECTION
        assert result['sampling']==dict(**student_sampling(), max_tokens=16384, repetition_penalty=1.,ignore_eos=False)
        rows = result['rows']
        assert len(rows)==4*len(qids)
        for i,r in enumerate(rows):
            k=i//4
            assert r['q']==f'q{k:03d}' and r['seed']==42+i%4 and r['gold']==qs[qids[k]]['answer']
            assert 1<=r['length']<=16384 and (r['stop']!='length' or r['length']==16384)
            assert r['correct']==(r['stop']=='stop' and graded_correct(r['text'],str(r['gold'])))
            r['answer']=final_boxed_answer(r['text'])
        outcomes[name]=rows
        a=np.array([int(r['correct']) for r in rows]).reshape(-1,4)
        scores[name]=a
        report['methods'][name]=dict(update=update,correct=int(a.sum()), rate_pct=100*float(a.mean()),
            stops=dict(Counter(r['stop'] for r in rows)), any_correct=int(a.max(1).sum()),
            slot_pct=(a.mean(0)*100).tolist(), slot_var_pp2=float((a.mean(0)*100).var(ddof=1)),
            mean_var_pp2=float((a.mean(1)*100).var(ddof=1)/len(qids)),
            mean_tokens=float(np.mean([r['length'] for r in rows])))
    d=scores['v72']-scores['vanilla']
    delta=d.mean(1)
    comp=paired([delta],np.random.default_rng(42))
    comp.update(mean_var_pp2=float((delta*100).var(ddof=1)/len(delta)), better=int((delta>0).sum()),
                worse=int((delta<0).sum()), slot_delta_pp=(d.mean(0)*100).tolist(),
                slot_delta_var_pp2=float((d.mean(0)*100).var(ddof=1)))
    flips=[]
    for i,(x,y) in enumerate(zip(outcomes['vanilla'],outcomes['v72'],strict=True)):
        if x['correct']!=y['correct']:
            flips.append(dict(q=qids[i//4],seed=x['seed'],gold=x['gold'],win=y['correct'],
                        before=[x['stop'],x['answer'],x['length']],after=[y['stop'],y['answer'],y['length']]))
    comp['net_both_stopped']=sum(1 if x['win'] else -1 for x in flips if x['before'][0]==x['after'][0]=='stop')
    report.update(comparison=comp, flips=flips)
    return report


if __name__=='__main__':
    summary=verify()
    (PANEL/'comparison.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print(summary['methods'],summary['comparison'])
