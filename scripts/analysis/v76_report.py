"""Measure parameter angles, candidate margins and exposure to equivalent formatting choices."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'outputs/step_6_summary/v76_checks'
SIDE=D.parent/'v76_solution'


def read(path):
    return json.loads(path.read_text())


def rules(a,b,u):
    clip=lambda x,y:np.clip(x,np.minimum(y,0),np.maximum(y,0))
    return dict(external=a,self=b,average=.5*(a+b),projected=clip(a,b),shuffled=clip(a,u),
                reference_lift=a+b,reference_lift_null=a+u,
                soft_vote=.5*(np.tanh(a*.5)+np.tanh(b*.5)),
                soft_vote_null=.5*(np.tanh(a*.5)+np.tanh(u*.5)),
                soft_vote_external=.5*np.tanh(a*.5),
                placebo=a-u,common=a-clip(b,u),reverse=a-b,
                agreement=a*(a*b>0),average_shuffled=.5*(a+u),
                half=.5*(a+b)*((a+b)*a>0),half_shuffled=.5*(a+u)*((a+u)*a>0),
                discount=a-np.minimum(np.abs(a),np.maximum(0,-b)),
                discount_shuffled=a-np.minimum(np.abs(a),np.maximum(0,-u)),
                cancel=clip(a+b,a),cancel_shuffled=clip(a+u,a),
                bonus=a+clip(b,a),bonus_shuffled=a+clip(u,a),
                penalty=a+np.minimum(0,clip(b,a)),penalty_shuffled=a+np.minimum(0,clip(u,a)),
                anchored=a+np.clip(b,-abs(a),abs(a)),anchored_shuffled=a+np.clip(u,-abs(a),abs(a)))


def stats(x):
    x=np.asarray(x,dtype=float)
    means=np.random.default_rng(42).choice(x,(20000,len(x))).mean(1)
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),positive=int((x>1.e-10).sum()),
                negative=int((x< -1.e-10).sum()),ci95=np.quantile(means,[.025,.975]).tolist(),
                var_mean=float(x.var(ddof=1)/len(x)))


def gradients(folder=D):
    g=read(folder/'gradients.json')['gram']
    keys=list(g)
    gram=np.array([[g[k][v] for v in keys] for k in keys])
    vec=dict(zip(keys,np.eye(len(keys)),strict=True))
    def norm(x):return float(np.sqrt(max(0.,x@gram@x)))
    def cos(x,y):return float(x@gram@y/(norm(x)*norm(y))) if norm(x)*norm(y)>0 else None
    plus=vec['positive']
    ref=vec['external']
    g2=plus+ref
    van=vec['vanilla']
    ans=dict(positive=norm(plus),vanilla=norm(van),gradients={})
    for key,v in vec.items():
        if key in ('positive','vanilla'):continue
        total=v+plus
        ans['gradients'][key]=dict(negative=norm(v),total=norm(total),pos_neg_cos=cos(plus,v),
            wrong_to_g2=cos(v,ref),wrong_to_vanilla=cos(v,van),total_to_g2=cos(total,g2),
            total_to_vanilla=cos(total,van),wrong_relative_change=norm(v-ref)/norm(ref),
            relative_change=norm(total-g2)/norm(g2),equalization=norm(ref)/norm(v))
    if 'projected' in vec:
        ans['projected_to_shuffle']=cos(vec['projected'],vec['shuffled'])
        ans['linear_mixing_norm_ratio']=norm(vec['average'])/norm(.5*(ref+vec['self']))
    if 'half' in vec:
        ans['half_to_average']=cos(vec['average'],vec['half'])
        ans['half_to_shuffle']=cos(vec['half'],vec['half_shuffled'])
    return ans


def segment(rec,student):
    s,b,u=[np.array(student[k]).ravel() for k in ('original','same','shuffled')]
    t=np.array(rec['teacher'])
    signal=np.zeros((3,len(s)))
    for i,j,k,l in rec['ranges']:
        mean=s[i:j].mean()
        signal[:,i:j]=np.array([t[k:l].mean()-mean,b[i:j].mean()-mean,u[i:j].mean()-mean])[:,None]
    return s,rules(*signal)


def compare():
    info=read(D/'cases.json')
    out=read(D/'scores.json')
    assert out['sha']==info['binding']==sha256((D/'tasks.pt').read_bytes()).hexdigest()
    old=read(SIDE/'fork_scores.json')
    branch={}
    style={}
    faithful=[]
    for r,z in zip(info['records'],out['scores'],strict=True):
        if r['kind']=='branch':
            branch.setdefault(r['index'],[]).append((r,z))
        else:
            style.setdefault(r['id'],[]).append((r,z))
    arms=list(rules(np.ones(2),np.ones(2),np.ones(2)))
    detail=[]
    for prev,(idx,group) in zip(old,branch.items(),strict=True):
        assert idx==prev['index'] and [r['arm'] for r,z in group]==[0,1]
        for k in ('original','same','shuffled'):
            faithful.extend(abs(np.array([z[k][0][0] for r,z in group])-prev[k]))
        # Reuse exact single-prefix scores at the shared first decision. Remaining
        # positions come from the isolated complete-span forwards.
        first=rules(*(np.array(prev[k])-prev['original'] for k in ('t','same','shuffled')))
        first_factor=1+np.exp(prev['original'][0])-np.exp(prev['original'][1])
        (sg,vg),(sd,vd)=[segment(r,z) for r,z in group]
        d=dict(index=idx,sensitive=prev['sensitive'],source=prev['source'],lengths=[len(sg),len(sd)])
        for name in arms:
            g,b=vg[name],vd[name]
            d[name]=dict(C=-float(first[name][1])*first_factor,first=float(first[name][0]-first[name][1]),
                       D=float(g.mean()-b.mean()),Dsum=float(g.sum()-b.sum()),
                       suppress=float((-b*(1-np.exp(sd))).mean()))
        detail.append(d)
    cx={}
    for q,pairs in style.items():
        assert [r['fmt'] for r,z in pairs]==['inline','display']
        cx[q]={k:[] for k in arms}
        for r,z in pairs:
            s,b,u=[np.array(z[k]) for k in ('original','same','shuffled')]
            t=np.array(r['teacher'])
            for name,v in rules(t-s,b-s,u-s).items():
                # Order within style is teacher-format, student-format. Within math it is correct, wrong.
                cf=-v[:,1]*(1+np.exp(s[:,0])-np.exp(s[:,1]))
                cx[q][name].append([abs(v[0,0]-v[0,1]),abs(cf[0]),v[1,0]-v[1,1],cf[1]])
    grads=gradients()
    if (D/'controls/gradients.json').exists():
        more=gradients(D/'controls')
        for key in ['external','average']:
            assert abs(grads['gradients'][key]['negative']-more['gradients'][key]['negative'])<.002
        grads['gradients'].update(more['gradients'])
        grads.update({k:v for k,v in more.items() if k.startswith('half_')})
    if (D/'discount/gradients.json').exists():
        extra=gradients(D/'discount')
        assert abs(grads['gradients']['external']['negative']-extra['gradients']['external']['negative'])<.002
        grads['gradients'].update({k:v for k,v in extra['gradients'].items() if k.startswith('discount')})
    report=dict(params=grads,arms={},details=detail,style_values=cx,
                repeat_error=dict(n=len(faithful),mae=float(np.mean(faithful)),max=float(np.max(faithful))))
    ext=np.array([x['external']['C'] for x in detail])
    valid=ext>0
    for key in arms:
        vals={name:np.array([r[key][name] for r in detail]) for name in ('C','D','Dsum','suppress','first')}
        c=vals['C']
        y=np.array([np.mean(q[key],axis=0) for q in cx.values()])
        scale=grads['gradients'].get(key,{}).get('equalization')
        entry={name:stats(arr) for name,arr in vals.items()}
        entry['style']={k:stats(y[:,i]) for i,k in enumerate(('abs_D','abs_C','math_D','math_C'))}
        entry['retained']=float(c[valid].clip(min=0).sum()/ext[valid].sum())
        entry['preserved']=int((c[valid]>0).sum())
        entry['subgroups']={}
        for flag,keep in [('low',[not r['sensitive'] for r in detail]),('S',[r['source']=='S' for r in detail]),
                            ('T',[r['source']=='T' for r in detail])]:
            entry['subgroups'][flag]=dict(C=stats(c[keep]),D=stats(vals['D'][keep]))
        if scale is not None:
            entry['equal']=dict(factor=scale,retained=scale*entry['retained'],C=stats(scale*c),
                D=stats(scale*vals['D']),style_abs=stats(scale*y[:,1]),math=stats(scale*y[:,3]))
        report['arms'][key]=entry
    comparisons={}
    for x,y in [('reference_lift','reference_lift_null'),('reference_lift','external'),
                ('soft_vote','soft_vote_null'),('soft_vote','soft_vote_external'),
                ('projected','shuffled'),('projected','external'),('projected','average'),
                ('half','half_shuffled'),('half','average'),('half','external'),
                ('common','external'),('common','placebo'),('common','reverse'),
                ('discount','discount_shuffled'),('discount','external'),
                ('cancel','cancel_shuffled'),('bonus','bonus_shuffled'),('penalty','penalty_shuffled'),
                ('average','average_shuffled'),('anchored','anchored_shuffled'),('anchored','external')]:
        def norm(k):return grads['gradients'].get(k,{}).get('equalization',1.)
        pair={}
        for mode in ['raw','equal']:
            if mode=='equal' and not all(k in grads['gradients'] for k in [x,y]):continue
            left,right=(1,1) if mode=='raw' else (norm(x),norm(y))
            result={k:stats([left*d[x][k]-right*d[y][k] for d in detail]) for k in ('C','D','suppress')}
            result.update({k:stats([left*np.mean(q[x],0)[i]-right*np.mean(q[y],0)[i] for q in cx.values()])
                           for k,i in [('style',1),('math',3)]})
            pair[mode]=result
        comparisons[x+'_minus_'+y]=pair
    report['contrasts']=comparisons
    return report


if __name__=='__main__':
    result=compare()
    (D/'report.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    print(result['repeat_error'])
    for k,v in result['arms'].items():
        print(k,v['preserved'],round(v['retained'],3),[round(v[a]['mean'],4) for a in ('C','D','suppress')],
              v['D']['positive'],[round(x['mean'],4) for x in v['style'].values()],
              [round(v['equal'][a]['mean'],4) for a in ('C','D','style_abs','math')] if 'equal' in v else '')
