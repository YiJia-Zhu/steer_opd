"""Local probability exchange on strict, shared byte actions."""
from hashlib import sha256
from pathlib import Path
import gzip
import json
import torch


@torch.no_grad()
def shared_delta(student_ids, student_logps, teacher_ids, teacher_logps, aligned, mapping):
    """Return a zero-sum preference on the student's existing candidates at a matched prefix."""
    if (student_ids.shape!=student_logps.shape or teacher_ids.shape!=teacher_logps.shape
            or student_ids.ndim!=2 or teacher_ids.ndim!=2 or aligned.shape!=(len(student_ids),)):
        raise ValueError('Expected two top-k matrices and one teacher row index per student token')
    if aligned.min() < -1 or aligned.max() >= len(teacher_ids):
        raise ValueError('Teacher prefix index is out of bounds')
    if not torch.isfinite(student_logps).all() or not torch.isfinite(teacher_logps).all():
        raise ValueError('Non-finite candidate log probabilities')
    prefix=aligned.clamp_min(0).long()
    valid=(teacher_ids>=0) & (teacher_ids<len(mapping))
    mapped=mapping[teacher_ids.long().clamp(0,len(mapping)-1)].masked_fill(~valid,-1)
    same=student_ids[:,:,None]==mapped[prefix,None,:]
    match= same.any(2) & (aligned[:,None]>=0)
    if (same.sum(2)>1).any() or (same.sum(1)>1).any():
        raise ValueError('Ambiguous byte mapping in top-k candidates')
    s=student_logps.float().exp()*match
    rank=same.to(torch.int8).argmax(2)
    t=teacher_logps[prefix].float().gather(1,rank).exp()*match
    delta=t*s.sum(1,keepdim=True)-s*t.sum(1,keepdim=True)
    delta.masked_fill_(match.sum(1,keepdim=True)<2,0.)
    return delta,match


def load_panel(folder):
    packet=folder/'prefixes.pt'
    data=torch.load(packet,weights_only=True,map_location='cpu')
    scores=[]
    for role in ('student','teacher'):
        with gzip.open(folder/(role+'.pt.gz'),'rb') as f:
            res=torch.load(f,weights_only=True,map_location='cpu')
        assert res['sha']==sha256(packet.read_bytes()).hexdigest() and res['model']==data[role]['content']
        for (_,response),vals in zip(data[role]['rows'],res['scores'],strict=True):
            assert vals['ids'].shape==vals['logps'].shape==(len(response),16)
            assert vals['raw'].shape==(len(response),)
        scores.append(res['scores'])
    return data,*scores


def compute(folder):
    from tokenizers import Tokenizer
    root=Path(__file__).resolve().parents[2]
    tok=Tokenizer.from_file(str(root/'assets/models/Qwen3-4B/tokenizer.json'))
    rows=torch.load(folder.parent.parent/'dapo_v1/v6_cs_opd_tau_calib32/student_rollouts.pt',
                    weights_only=True,map_location='cpu')['records']
    base=torch.load(folder.parent/'probe32.pt',weights_only=True,map_location='cpu')['rows']
    data,student,teacher=load_panel(folder)
    metrics=[]
    targets=[]
    examples=[]
    for i,(r,b,s,t,index) in enumerate(zip(rows,base,student,teacher,data['strict'],strict=True)):
        assert r['id']==b['id'] and (r['prompt_token_ids'],r['token_ids'])==data['student']['rows'][i]
        delta,match=shared_delta(s['ids'],s['logps'],t['ids'],t['logps'],index,data['mapping'])
        assert delta.sum(1).abs().max()<1e-6 and not delta[~b['mask']].any()
        targets.append(dict(ids=s['ids'],delta=delta))
        n=len(index)
        strict=index>=0
        seq=torch.tensor(r['token_ids'])
        pos=torch.arange(n)
        observed=(s['ids']==seq[:,None])
        mass=delta.double().square().sum(1)
        assert (observed.sum(-1)<=1).all()
        old=r['student_logps'].float()
        vanilla=((1-old.exp()).double()*b['raw']).square()*b['mask']
        teacher_error=((t['raw'][index.clamp_min(0).long()]-old)-b['raw']).abs()
        near=torch.nn.functional.max_pool1d((seq==79075).float().view(1,1,-1),33,1,16).flatten().bool()
        fields=dict(strict=strict,eligible=match.sum(1)>=2,mask=b['mask'],mass=mass,old=vanilla,
                    correct=torch.full((n,),r['label']=='positive'),invalid=torch.full((n,),r['label']=='invalid'),
                    first32=pos<32,late4k=pos>=4096,end32=(pos>=n-32)&(r['label']!='invalid'),box16=near,
                    three_markers=(seq==1654)|(seq==3070)|(seq==1447),large_negative=b['raw'] < -4,
                    student_err=(s['raw']-old).abs(),teacher_err=teacher_error,
                    actual_up=(delta*observed).sum(1)>0,actual_down=(delta*observed).sum(1)<0,
                    no_sample_increase=(delta.clamp_min(0)*~observed).double().square().sum(1))
        metrics.append(fields)
        decode=lambda ids:tok.decode(ids,skip_special_tokens=False)
        for j in mass.topk(min(6,n)).indices.tolist():
            up=int(delta[j].argmax())
            down=int(delta[j].argmin())
            examples.append(dict(id=r['id'],label=r['label'],pos=j,gold=r['gold'],before=decode(r['token_ids'][max(j-36,0):j]),
                sampled=decode([r['token_ids'][j]]),after=decode(r['token_ids'][j+1:j+22]),
                promote=decode([int(s['ids'][j,up])]),suppress=decode([int(s['ids'][j,down])]),
                gain=float(delta[j,up]),loss=float(delta[j,down]),mass=float(mass[j]),raw=float(b['raw'][j])))
    m={k:torch.cat([v[k] for v in metrics]) for k in metrics[0]}
    valid=m['mask']
    strict=m['strict']
    report={k:int(m[k].sum()) for k in ['mask','strict','eligible']}
    report.update(student_mae=float(m['student_err'][valid].mean()),teacher_mae=float(m['teacher_err'][strict].mean()))
    for name in ['mass','old']:
        x=m[name]
        stats={k:float(x[m[k]].sum()/x.sum()) for k in ['strict','eligible','first32','late4k','end32','box16',
                  'three_markers','large_negative','correct','invalid','actual_up','actual_down']}
        stats['largest_row']=max(float(v[name].sum()/x.sum()) for v in metrics)
        stats['top_pct']=float(x.topk(int(valid.sum())//100).values.sum()/x.sum())
        stats['sum']=float(x.sum())
        report[name]=stats
    report['other_positive_share']=float(m['no_sample_increase'].sum()/m['mass'].sum())
    report['examples']=sorted(examples,key=lambda x:-x['mass'])[:100]
    torch.save(targets,folder/'targets.pt')
    (folder/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return report


def sparse_update(model, rows, keep, targets):
    """Use precomputed top-k directions and the exact original count for one pilot AdamW step."""
    import torch.utils.checkpoint
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    count=int(torch.cat(keep).sum())
    for i,(r,mask,target) in enumerate(zip(rows,keep,targets,strict=True)):
        p,tokens=r['prompt_token_ids'],r['token_ids']
        n=len(tokens)
        x=torch.tensor([p+tokens],device='cuda')
        idx=target['ids'].long().cuda()
        d=target['delta']
        assert d.shape==idx.shape==(n,16) and not d[~mask].any()
        d=d.cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            h=model.model(input_ids=x,use_cache=False).last_hidden_state[0,len(p)-1:-1]
            def loss_part(z,indices,weights):
                logits=model.lm_head(z).gather(-1,indices).float()
                return -(logits*weights).sum()
            losses=[torch.utils.checkpoint.checkpoint(loss_part,h[j:j+1024],idx[j:j+1024],d[j:j+1024],
                         use_reentrant=False) for j in range(0,n,1024)]
            loss=sum(losses)/count
        loss.backward()
        if (i+1)%16==0:
            print('backward',i+1,'peak GiB',round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    with torch.no_grad():
        for param in model.parameters():
            if param.grad is not None:
                grad=param.grad
                param.mul_(1-1e-5*0.01).addcdiv_(grad,grad.abs().add_(1e-8),value=-1e-5)
                param.grad=None
    return float(norm)


if __name__=='__main__':
    panel=Path(__file__).resolve().parents[2]/'outputs/step_6_summary/v7/pairs32'
    report=compute(panel)
    examples=report.pop('examples')
    print(report)
    for x in examples[:4]:print(x)
