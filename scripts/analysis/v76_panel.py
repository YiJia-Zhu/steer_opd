"""Prepare the archived arithmetic/style edits and whole math branches for frozen student scoring."""
from pathlib import Path
from hashlib import sha256
import sys
import json
import torch

from steer_opd.resumable_core import digest
from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.math_data import prompt_ids
from steer_opd.compass_alignment import ByteLevelCodec
from transformers import AutoTokenizer
from fork_cases import inputs, split_tokens, DIAG, OUT
from v7_gradient import ROOT, DEST, SIDE


def load(f):
    return json.loads(f.read_text())


def aligned_ranges(s,t,sids,tids):
    if s.bytes(sids)!=t.bytes(tids):return None
    def bounds(codec,ids):
        out={0:0}
        k=0
        for i,x in enumerate(ids):
            k+=len(codec.raw[x])
            out[k]=i+1
        return out
    l,r=bounds(s,sids),bounds(t,tids)
    points=sorted(set(l)&set(r))
    return [[l[a],l[b],r[a],r[b]] for a,b in zip(points,points[1:])]


def style_pair(s,rec,fmt):
    tag,preferred,other=('$',' ','') if fmt=='inline' else ('$$','\n',' ')
    def version(space,answer):
        return s.encode_verbatim(rec['prefix']+'\n\n'+tag+space+rec['expr']+' = '+rec[answer]+space+tag)
    a,b,c=version(preferred,'good'),version(preferred,'bad'),version(other,'good')
    p,u,v=split_tokens(c,a)
    z,f,g=split_tokens(a,b)
    assert a[:len(z)]==z and z[:len(p)]==p
    return [(p,[u[0],v[0]]),(z,[f[0],g[0]])]


def main():
    sys.path.insert(0,str(SIDE))
    import analysis as stored
    s=ByteLevelCodec(stored.tok)
    t=ByteLevelCodec(AutoTokenizer.from_pretrained(ROOT/'assets/metadata/Qwen3.5-35B-A3B',local_files_only=True))
    old=load(SIDE/'fork_scores.json')
    teacher={r['j']:r for b in range(4) for r in load(OUT/f'teacher_{b}.json')['records'] if r['kind']=='branch'}
    qs={r['id']:r for r in load(DIAG)}
    work=[]
    notes=[]
    skips=[]
    cases=load(OUT/'cases.json')
    for case,prior in zip(stored.fork_inputs(),old,strict=True):
        assert all(case[k]==prior[k] for k in ['id','index','permuted_id','source','first'])
        j,r=next((j,r) for j,r in enumerate(cases) if r['id']==prior['id'] and r['primary'])
        _,p,u,v=next(inputs(r,s.encode_verbatim))
        _,pc,x,y=next(inputs(r,t.encode_verbatim))
        assert s.bytes(p)==t.bytes(pc)
        # Historical tokenizer-specific suffix padding differs by a newline or a period.
        # Rescore the complete bytes available in the frozen external teacher cache.
        def at_teacher_end(target,original):
            ids=s.encode_verbatim(t.bytes(pc+target).decode('utf-8'))
            assert ids[:len(p)]==p and ids[len(p)]==original[0]
            return ids[len(p):]
        u,v=at_teacher_end(x,u),at_teacher_end(y,v)
        bounds=[aligned_ranges(s,t,u,x),aligned_ranges(s,t,v,y)]
        if not all(bounds):
            skips.append([r['index'],'nonidentical end bytes'])
            continue
        tv=teacher[j]['raw_span']
        assert [len(z) for z in tv]==[len(x),len(y)]
        for arm,seq in enumerate([u,v]):
            work.append(dict(prompts=case['prompts'],tail=seq[:-1],offsets=list(range(len(seq))),targets=[[i] for i in seq]))
            notes.append(dict(kind='branch',arm=arm,index=case['index'],source=case['source'],sensitive=r['sensitive'],
                              ranges=bounds[arm],teacher=tv[arm],tokens=seq))
    style=OUT.parent/'style_holdout'
    design=load(style/'design.json')
    raw=load(style/'pairs_raw.json')
    assert raw['binding']==digest(design) and raw['alpha']==0.0
    records=design['selected']
    refs={}
    manifest=load(ROOT/'data/opd/dapo_tpass_splits_manifest_v1.json')
    h=sha256()
    with (ROOT/manifest['teacher_reference_rollouts']).open('rb') as f:
        for line in f:
            h.update(line)
            if len(line)<12 or line.split(b'"',4)[3].decode() not in records:continue
            r=json.loads(line.strip().rstrip(b','))
            q=r['id']
            assert qs[q]['question']==r['question'] and r['model_content_id']==manifest['teacher_model_content_id']
            gold=str(qs[q]['answer'])
            if (r['finish_reason']=='stop' and r['stop_reason']!='repetition_detected' and
                    str(r['answer'])==gold and r['text'].strip().endswith('\\boxed{'+gold+'}')):
                refs[q]=('T',r['text'])
    assert h.hexdigest()==manifest['teacher_reference_sha256']
    control=stored.mismatch(refs)
    pos=0
    for q,r in records.items():
        if q not in refs:
            pos+=4
            continue
        question=qs[q]['question']
        prompts=dict(original=list(prompt_ids(s.tokenizer,question,False)),
                     same=stored.prompt(question,refs[q][1]),shuffled=stored.prompt(question,refs[control[q]][1]))
        for fmt in ('inline','display'):
            student=style_pair(s,r,fmt)
            external=style_pair(t,r,fmt)
            valid=True
            for k,((p,a),(pc,b)) in enumerate(zip(student,external,strict=True)):
                assert design['probes'][pos+k]==dict(id=q,fmt=fmt,kind=('style','math')[k],pos=len(pc),tokens=b)
                if (s.bytes(p)!=t.bytes(pc) or [s.raw[i] for i in a]!=[t.raw[i] for i in b]):valid=False
            if valid:
                p,a=student[0]
                z,b=student[1]
                work.append(dict(prompts=prompts,tail=z,offsets=[len(p),len(z)],targets=[a,b]))
                notes.append(dict(kind='contrast',id=q,fmt=fmt,expr=r['expr'],answer=r['good'],wrong=r['bad'],
                                  teacher=raw['scores'][pos:pos+2],control=control[q],tokens=[a,b]))
            else:skips.append([q,fmt])
            pos+=2
    assert pos==len(raw['scores'])
    lengths=[len(p)+len(item['tail']) for item in work for p in item['prompts'].values()]
    assert max(lengths)<40960 and len(work)==len(notes)
    DEST.mkdir(exist_ok=True)
    torch.save(dict(work=work,model=checkpoint_content_id(ROOT/'assets/models/Qwen3-4B')),DEST/'tasks.pt')
    report=dict(teacher_refs=len(refs),skips=skips,maximum=max(lengths),prefill=sum(lengths),records=notes,
                binding=sha256((DEST/'tasks.pt').read_bytes()).hexdigest())
    (DEST/'cases.json').write_text(json.dumps(report,ensure_ascii=False,indent=1)+'\n')
    print(len(work),len(refs),len(skips),max(lengths),sum(lengths),skips[:4])


if __name__=='__main__':main()
