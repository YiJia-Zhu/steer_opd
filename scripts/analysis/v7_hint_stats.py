"""Measure which student actions contribute to the two-teacher update on shared prefixes."""
from pathlib import Path
import json
import torch

from v7_consensus import consensus

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/step_6_summary/v7/trial74'


def inspect():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/Qwen3-4B',local_files_only=True)
    d=torch.load(OUT/'weights.pt',map_location='cpu',weights_only=True)
    hinted=torch.load(OUT/'task_b/scores.pt',map_location='cpu',weights_only=True)
    rows=torch.load(OUT.parent.parent/'dapo_v1/v6_cs_opd_tau_calib32/student_rollouts.pt',
                    map_location='cpu',weights_only=True)['records']
    for x,r,lp,new in zip(d['rows'],rows,d['lp'],hinted,strict=True):
        assert x['token_ids']==r['token_ids'] and x['prompt_token_ids']==r['prompt_token_ids']
        assert torch.equal(r['student_logps'].float(),lp) and lp.shape==new.shape
    mask=torch.cat(d['keep'])
    a=torch.cat(d['a'])
    lp=torch.cat(d['lp'])
    delta=torch.cat(hinted)-lp
    common=consensus(a,delta)
    sizes=torch.tensor([len(r['token_ids']) for r in rows])
    link=torch.repeat_interleave(torch.arange(len(rows)),sizes)
    offset=sizes.cumsum(0)-sizes
    j=torch.arange(len(link))-offset[link]
    ids=torch.cat([torch.tensor(x['token_ids']) for x in rows])
    right=torch.tensor([r['label']=='positive' for r in rows])[link]
    invalid=torch.tensor([r['label']=='invalid' for r in rows])[link]
    tail=(j>=sizes[link]-32) & ~invalid
    box=tok.encode('boxed',add_special_tokens=False)
    assert len(box)==1
    near_box=torch.empty_like(mask)
    # Correct for cross-response boundaries even when a final box ends near EOS.
    for i,n in zip(offset,sizes,strict=True):
        seg=ids[i:i+n]
        near_box[i:i+n]=torch.nn.functional.max_pool1d((seg==box[0]).float().view(1,1,-1),33,1,16).flatten().bool()
    features={'correct':right,'wrong':~right & ~invalid,'invalid':invalid,
              'early32':j<32,'last32_finished':tail,'boxed_pm16':near_box,'eos':ids==151645,
              'three_markers':(ids==1654)|(ids==3070)|(ids==1447),'large_negative':a < -4,'late4k':j>=4096}
    report={'tokens':int(mask.sum()),'metrics':{},'examples':[]}
    for name,v in [('vanilla',a),('hint',delta),('v74',common)]:
        mass=(v.double()*(1-lp.double().exp())).square()*mask
        total=float(mass.sum())
        def share(f):return float(mass[f].sum())/total
        def rate(f):return int((mask&f).sum())/int(mask.sum())
        vals=mass[mask]
        per_row=torch.bincount(link,weights=mass)
        report['metrics'][name]=dict(nonzero=rate(v!=0),positive=rate(v>0),negative=rate(v<0),
            mean_abs=float(v[mask].abs().mean()),mass=total,pos_mass=share(v>0),pos_on_wrong=share((v>0)&~right),
            neg_on_right=share((v<0)&right),top_one_percent=float(vals.topk(len(vals)//100).values.sum())/total,
            largest_row=float(per_row.max())/total,by_feature={k:share(f) for k,f in features.items()})
    for label,flag in [('correct',right),('wrong',~invalid&~right),('invalid',invalid)]:
        for sign in [1,-1]:
            mass=(common.double()*(1-lp.double().exp())).square()*mask*flag*(common.sign()==sign)
            for k in mass.topk(3).indices:
                row=rows[int(link[k])]
                idx=int(j[k])
                show=lambda l,r:tok.decode(row['token_ids'][max(l,0):r])
                report['examples'].append(dict(label=label,sign=sign,id=row['id'],gold=row['gold'],pos=idx,
                    before=show(idx-35,idx),action=show(idx,idx+1),after=show(idx+1,idx+31),tail=row['text'][-85:],
                    prob=float(lp[k].exp()),vanilla=float(a[k]),hint=float(delta[k]),v74=float(common[k])))
    return report


if __name__=='__main__':
    report=inspect()
    (OUT/'signal.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(report['tokens'])
    for k,v in report['metrics'].items():print(k,v)
    for x in report['examples'][::3]:print(x)
