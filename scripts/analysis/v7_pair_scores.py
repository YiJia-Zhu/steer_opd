"""Prepare exact alignment and two cached, native top-16 distributions on the pilot."""
from pathlib import Path
from hashlib import sha256

import torch


def prepare():
    from transformers import AutoTokenizer
    from steer_opd.compass_alignment import ByteLevelCodec
    from steer_opd.training.losses import training_alignment
    from steer_opd.checkpoint_identity import checkpoint_content_id
    from steer_opd.math_data import prompt_ids
    root=Path(__file__).resolve().parents[2]
    folder=root/'outputs/step_6_summary/v7/pairs32'
    folder.mkdir(exist_ok=True)
    path=folder.parent.parent/'dapo_v1/v6_cs_opd_tau_calib32/student_rollouts.pt'
    rows=torch.load(path,map_location='cpu',weights_only=True)['records']
    calib=torch.load(folder.parent/'probe32.pt',map_location='cpu',weights_only=True)
    assert sha256(path.read_bytes()).hexdigest()==calib['source_sha']
    packet={}
    models={'student':'Qwen3-4B','teacher':'Qwen3.5-35B-A3B'}
    codecs={}
    for role,name in models.items():
        model=root/'assets/models'/name
        codec=ByteLevelCodec(AutoTokenizer.from_pretrained(model,local_files_only=True))
        codecs[role]=codec
        packet[role]=dict(model=name,content=checkpoint_content_id(model),rows=[],support=codec.support_size)
    s,t=codecs['student'],codecs['teacher']
    lookup={v:i for i,v in s.raw.items() if i not in s.special or i in s.eos}
    packet['mapping']=torch.tensor([lookup.get(t.raw[i],-1) if i in t.raw and (i not in t.special or i in t.eos)
                                    else -1 for i in range(t.support_size)])
    packet['strict']=[]
    for r,rec in zip(rows,calib['rows'],strict=True):
        assert r['id']==rec['id']
        plan=training_alignment(r['token_ids'],s,t,sampled_stop_id=r['sampled_stop_id'])
        for role,c in codecs.items():
            p=prompt_ids(c.tokenizer,r['question'],enable_thinking=False)
            ids=plan['native_response_ids'][role]
            if role=='student':
                assert p==r['prompt_token_ids'] and ids==r['token_ids']
            assert len(p)+len(ids)<24576
            packet[role]['rows'].append((p,ids))
        index=torch.full_like(rec['mask'],-1,dtype=torch.int32)
        for u in plan['units']:
            i,j=u['ranges']['student']
            k,l=u['ranges']['teacher']
            if u['valid'] and j==i+1 and l==k+1 and rec['mask'][i]:
                assert s.raw[r['token_ids'][i]]==t.raw[plan['native_response_ids']['teacher'][k]]
                index[i]=k
        packet['strict'].append(index)
    torch.save(packet,folder/'prefixes.pt')
    print('Strict',int((torch.cat(packet['strict'])>=0).sum()),'of',int(torch.cat([r['mask'] for r in calib['rows']]).sum()))
    print({k:packet[k]['content'] for k in models})


def evaluate(role,model_file,gpus):
    import gzip
    import os
    from vllm import LLM, SamplingParams
    packet=Path(__file__).resolve().with_name('prefixes.pt')
    data=torch.load(packet,weights_only=True,map_location='cpu')[role]
    if os.getenv('SLURM_JOB_ID'):
        from rt_core.ckpt_hash import checkpoint_content_id
    else:
        from steer_opd.checkpoint_identity import checkpoint_content_id
    assert model_file.name==data['model'] and checkpoint_content_id(model_file)==data['content']
    model=LLM(model=str(model_file),tensor_parallel_size=gpus,dtype='bfloat16',
              max_model_len=24576,enable_prefix_caching=False,enforce_eager=True,seed=42,
              gpu_memory_utilization=0.79 if gpus>1 else 0.52,max_num_seqs=12,
              max_num_batched_tokens=8192,enable_chunked_prefill=True,logprobs_mode='raw_logprobs',max_logprobs=16)
    sample=SamplingParams(temperature=0,max_tokens=1,prompt_logprobs=16,ignore_eos=True,
                          detokenize=False,seed=42)
    scores=[]
    for start in range(0,len(data['rows']),8):
        batch=data['rows'][start:start+8]
        inputs=[dict(prompt_token_ids=p+ids) for p,ids in batch]
        outs=model.generate(inputs,sample,use_tqdm=False)
        for (p,ids),out in zip(batch,outs,strict=True):
            assert out.prompt_token_ids==p+ids
            top,lp,raw=[],[],[]
            for y,entries in zip(ids,out.prompt_logprobs[len(p):],strict=True):
                raw.append(entries[y].logprob)
                assert len(entries) in (16,17)
                ranked=sorted((v.rank,i,v.logprob) for i,v in entries.items() if i!=y or len(entries)==16)
                assert [v[0] for v in ranked]==list(range(1,17))
                top.append([v[1] for v in ranked])
                lp.append([v[2] for v in ranked])
            scores.append(dict(ids=torch.tensor(top,dtype=torch.int32),logps=torch.tensor(lp,dtype=torch.float32),
                               raw=torch.tensor(raw,dtype=torch.float32)))
        print(role,len(scores),flush=True)
    result=dict(scores=scores,model=data['content'],sha=sha256(packet.read_bytes()).hexdigest())
    with gzip.open(packet.parent/(role+'.pt.gz'),'wb',compresslevel=2) as f:
        torch.save(result,f)


if __name__=='__main__':
    import sys
    if sys.argv[1]=='prepare':
        prepare()
    else:
        evaluate(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
