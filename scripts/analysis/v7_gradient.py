"""Measure full-model parameter gradients for V7.6 at the same weights, without updating them."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.utils.checkpoint

ROOT=Path(__file__).resolve().parents[2]
SIDE=ROOT/'outputs/step_6_summary/v76_solution'
DEST=ROOT/'outputs/step_6_summary/v76_checks'


def batch():
    import importlib.util
    spec=importlib.util.spec_from_file_location('frozen_solution_panel',SIDE/'analysis.py')
    x=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(x)
    binding=x.J(SIDE/'binding.json')
    assert binding['training_batch']==sha256(next(x.panel.glob('*.npz')).read_bytes()).hexdigest()
    for rec,i in zip(binding['wrong_rows'],x.ids,strict=True):
        assert rec==dict(i=i,sha256=x.data[i]['sha256'],q=x.data[i]['q'])
    def conditioned(key):
        raw=x.lp.copy()
        raw[x.w]=np.load(SIDE/(key+'.npy'))
        return x.aligned(raw)-x.s
    a=x.a*x.w
    b=conditioned('same')
    c=conditioned('shuffled')
    med=lambda u,v:np.clip(u,np.minimum(0.,v),np.maximum(0.,v))
    active=x.w|(x.pos>0)
    denom=max(40000,int(active.sum()))
    assert denom==191811 and np.array_equal(b[~x.w],np.zeros((~x.w).sum()))
    from dynamic_sv import repetitive_suffix_keep_length
    from steer_opd.compass_alignment import ByteLevelCodec
    eos=ByteLevelCodec(x.tok).eos
    keep=[]
    for i,r in enumerate(x.rows):
        r['prompt_token_ids']=x.seg('source_prompt_token_ids',i)
        seq=r['token_ids']
        cut=repetitive_suffix_keep_length(seq,eos,sampled_stop_id=r.get('sampled_stop_id'))
        keep.append(np.arange(len(seq))<cut)
    mask=np.concatenate(keep)
    assert int(mask.sum())==293881 and mask[active].all()
    signals={'positive':x.pos,'external':a,'projected':med(a,b),'vanilla':x.a*mask,
             'self':b,'shuffled':med(a,c),'agreement':a*(a*b>0),'average':(a+b)*.5}
    if os.getenv('V76_SECOND')=='1':
        mean=(a+b)*.5
        control=(a+c)*.5
        signals={'half':mean*(mean*a>0),'half_shuffled':control*(control*a>0),
                 'average_shuffled':control,'external':a,'positive':x.pos,'average':mean,'vanilla':x.a*mask}
    for key,v in signals.items():
        assert np.isfinite(v).all()
        if key not in ('positive','vanilla'):assert not v[~x.w].any()
    data=dict(rows=[{k:r[k] for k in ('token_ids','prompt_token_ids')} for r in x.rows],
              inputs={k:list(torch.from_numpy(v).float().split(x.n.tolist())) for k,v in signals.items()},
              denominators={k:int(mask.sum()) if k=='vanilla' else denom for k in signals},
              binding=sha256((SIDE/'binding.json').read_bytes()).hexdigest())
    return data


def backward(model,rows,advantages,denominator):
    model.zero_grad(set_to_none=True)
    for r,weights in zip(rows,advantages,strict=True):
        if not weights.any():continue
        p,seq=r['prompt_token_ids'],r['token_ids']
        x=torch.tensor([p+seq],device='cuda')
        w=weights.cuda()
        assert len(w)==len(seq)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            h=model.model(input_ids=x,use_cache=False).last_hidden_state[0,len(p)-1:-1]
            def contribution(hidden,labels,scale):
                logits = model.lm_head(hidden)
                if model.config.model_type == 'granite':
                    logits = logits / model.config.logits_scaling
                return torch.dot(torch.nn.functional.cross_entropy(logits.float(),labels,reduction='none'),scale)
            losses=[torch.utils.checkpoint.checkpoint(contribution,h[j:j+1024],x[0,len(p)+j:len(p)+j+1024],
                    w[j:j+1024],use_reentrant=False) for j in range(0,len(w),1024)]
            loss=sum(losses)/denominator
        loss.backward()


def measure(model,rows,advantages,denominator):
    backward(model,rows,advantages,denominator)
    grad=[]
    for p in model.parameters():
        assert p.grad is not None and p.grad.dtype==torch.float32
        grad.append(p.grad.detach().flatten().cpu())
        p.grad=None
    return grad


def discount_batch():
    from v7_pilot import advantages
    data = torch.load(DEST/'controls/inputs.pt', map_location='cpu', weights_only=True)
    assert data['binding'] == sha256((SIDE/'binding.json').read_bytes()).hexdigest()
    inputs = {k: data['inputs'][k] for k in ('positive', 'external', 'vanilla')}
    for arm in ('discount', 'discount_shuffled'):
        weights, count = advantages(data, arm)
        assert count == 191811
        inputs[arm] = [w-p for w,p in zip(weights, inputs['positive'], strict=True)]
    return dict(rows=data['rows'], inputs=inputs, binding=data['binding'],
                denominators={k:293881 if k=='vanilla' else 191811 for k in inputs})


def main():
    from steer_opd.resumable_core import require_gpu,atomic_json
    from transformers import AutoModelForCausalLM
    require_gpu()
    folder=DEST/'controls' if os.getenv('V76_SECOND')=='1' else DEST
    discount = os.getenv('V76_DISCOUNT') == '1'
    if discount:
        folder = DEST/'discount'
    folder.mkdir(exist_ok=True)
    target=folder/'gradients.json'
    assert not target.exists()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(float(os.environ['V7_MEMORY_FRACTION']))
    data=discount_batch() if discount else batch()
    torch.save(data,folder/'inputs.pt')
    print(data['denominators'],flush=True)
    model=AutoModelForCausalLM.from_pretrained(ROOT/'assets/models/Qwen3-4B',dtype=torch.float32,
            device_map='cuda:0',local_files_only=True,attn_implementation='flash_attention_2')
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    result=dict(binding=data['binding'],parameters=sum(p.numel() for p in model.parameters()),
                denominators=data['denominators'],gram={},times={})
    grads={}
    for key,adv in data['inputs'].items():
        t=time.monotonic()
        grads[key]=measure(model,data['rows'],adv,data['denominators'][key])
        gram=result['gram']
        gram[key]={}
        for prev,g in grads.items():
            val=sum(float(torch.dot(x.double(),y.double()))
                    for a,b in zip(grads[key],g,strict=True)
                    for x,y in zip(a.split(4000000),b.split(4000000),strict=True))
            assert np.isfinite(val)
            gram[key][prev]=gram[prev][key]=val
        result['times'][key]=time.monotonic()-t
        result['peak_gib']=torch.cuda.max_memory_allocated()/2**30
        print(key,float(np.sqrt(gram[key][key])),result['times'][key],result['peak_gib'],flush=True)
        atomic_json(folder/'partial.json',result)
    atomic_json(target,result)


if __name__=='__main__':
    main()
