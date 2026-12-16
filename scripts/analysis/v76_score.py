"""Frozen student log probabilities at specified positions. Uses no optimizer."""
from pathlib import Path
from hashlib import sha256
import os
import sys
import json

import torch
from transformers import AutoModelForCausalLM


@torch.inference_mode()
def main(folder,student):
    if os.getenv('SLURM_JOB_ID'):
        from rt_core.ckpt_hash import checkpoint_content_id
        from rt_core.core_io import require_gpu
    else:
        from steer_opd.checkpoint_identity import checkpoint_content_id
        from steer_opd.resumable_core import require_gpu
    require_gpu()
    p=folder/'tasks.pt'
    obj=torch.load(p,map_location='cpu',weights_only=True)
    assert checkpoint_content_id(student)==obj['model']
    model=AutoModelForCausalLM.from_pretrained(student,dtype=torch.bfloat16,device_map='cuda:0',
            local_files_only=True,attn_implementation='flash_attention_2').eval()
    work=obj['work']
    scores=[{} for _ in work]
    def pack(group):
        flat,positions,steps,emit=[],[],[],[]
        for i,kind,seq in group:
            start=len(flat)+len(work[i]['prompts'][kind])-1
            steps.extend(start+v for v in work[i]['offsets'])
            emit.extend(work[i]['targets'])
            flat.extend(seq)
            positions.extend(range(len(seq)))
        batch=torch.tensor([flat],device='cuda')
        ids=torch.tensor([positions],device='cuda')
        h=model.model(input_ids=batch,use_cache=False,position_ids=ids).last_hidden_state[0,steps]
        lp=model.lm_head(h).float().log_softmax(-1)
        selected=lp.gather(1,torch.tensor([a if len(a)==2 else a*2 for a in emit],device='cuda')).tolist()
        answer=[]
        offset=0
        for i,key,_ in group:
            n=len(work[i]['targets'])
            answer.append([v[:len(a)] for a,v in zip(emit[offset:offset+n],selected[offset:offset+n],strict=True)])
            offset+=n
        return answer
    group=[]
    tested=[]
    def flush():
        res=pack(group)
        if len(tested)<4:
            alone=pack(group[-1:])[0]
            errors=[abs(a-b) for xs,ys in zip(res[-1],alone,strict=True) for a,b in zip(xs,ys,strict=True)]
            tested.append(max(errors))
            assert max(errors)<1.e-3, tested
        for (i,k,_),value in zip(group,res,strict=True):scores[i][k]=value
        group.clear()
    for i,item in enumerate(work):
        for k,prompt in item['prompts'].items():
            seq=prompt+item['tail']
            assert len(seq)<=model.config.max_position_embeddings
            if group and sum(len(g[2]) for g in group)+len(seq)>32000:flush()
            group.append((i,k,seq))
        if i%32==31:print('processed',i+1,flush=True)
    if group:flush()
    result=dict(scores=scores,sha=sha256(p.read_bytes()).hexdigest(),model=obj['model'],isolation_errors=tested,
                job=os.getenv('SLURM_JOB_ID'),peak_gib=torch.cuda.max_memory_allocated()/2**30)
    with (folder/'scores.json').open('x') as f:json.dump(result,f,allow_nan=False)
    print('done',len(scores),tested,result['peak_gib'])


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
