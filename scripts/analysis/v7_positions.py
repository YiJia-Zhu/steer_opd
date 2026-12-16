"""Report position effects for the replay of the shared pilot batch."""
import json
from pathlib import Path
import torch
import numpy as np
from tokenizers import Tokenizer
from v7_batch import gather, ROOT

OUT = ROOT/'outputs/step_6_summary/v7'
PANEL = OUT/'quick_vanilla_1'


def run():
    paths = {'default':'replay', 'actor':'replay_actor', 'outer':'replay_outer','ieee':'replay_ieee','bf16_freq':'replay_rope'}
    samples = {k:torch.load(OUT/f'{p}.pt',weights_only=True) for k,p in paths.items()}
    single = samples['actor']['single']
    for sample in samples.values():
        assert torch.equal(sample['single'],single) and sample['groups']==samples['actor']['groups']
    assert torch.equal(samples['outer']['packed'],samples['ieee']['packed'])
    data = np.load(next(PANEL.glob('*.npz')))
    lengths = np.diff(data['source_token_ids_offsets'])
    prompt = np.diff(data['source_prompt_token_ids_offsets'])
    pos = torch.cat([torch.arange(n)+start for start,n in zip(prompt,lengths,strict=True)])
    assert len(pos)==len(single)
    groups = {'all':torch.ones_like(pos,dtype=torch.bool)}
    for start, end in [(0,2048),(2048,4096),(4096,8192),(8192,17408)]:
        groups[f'{start}:{end}']=(pos>=start)&(pos<end)
    metrics = {}
    for k,sample in samples.items():
        diff = sample['packed']-single
        metrics[k]={}
        for group,m in groups.items():
            v=diff[m]
            metrics[k][group]=dict(n=len(v),mae=float(v.abs().mean()),signed=float(v.mean()),
                    worst=float(v.abs().max()),n_above_1=int((v.abs()>1).sum()),
                    n_above_4=int((v.abs()>4).sum()))
    rows=gather(PANEL)
    idx=int((samples['actor']['packed']-single).abs().argmax())
    i=int(np.searchsorted(data['source_token_ids_offsets'],idx,side='right')-1)
    j=int(idx-data['source_token_ids_offsets'][i])
    r=rows[i]
    t=Tokenizer.from_file(str(ROOT/'assets/models/Qwen3-4B/tokenizer.json'))
    ex=dict(q=r['question_id'],i=i,position=int(pos[idx]),offset=j,length=int(lengths[i]),
            context=t.decode(r['token_ids'][max(j-50,0):j+15]),token=r['token_ids'][j],
            native_piece=t.id_to_token(r['token_ids'][j]),
            single=float(single[idx]),scores={k:float(s['packed'][idx]) for k,s in samples.items()})
    return dict(metrics=metrics,example=ex)


if __name__=='__main__':
    report=run()
    print(report['example'])
    for k in ('actor','outer'):
        print(k,report['metrics'][k])
    (OUT/'position_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
