"""Isolate the FP32 rotary ablation between two vanilla controls, outside method comparisons."""
from pathlib import Path
import json

from v7_compare import (PILOT, panel, compare_scores, variances, training_receipts,
                        transition_counts, completed_only)

ROOT=Path(__file__).resolve().parents[2]


def evaluate():
    folders=[]
    for tag in ('v1','rope32'):
        folder,=(ROOT/'outputs/step_5_eval/v7').glob(f'quick_dapo_tpass_vanilla_step2_*_{tag}_shared60')
        folders.append(folder)
    a,b=(panel(p,2) for p in folders)
    if a[1]!=b[1] or a[3].keys()!=b[3].keys():
        raise ValueError('Pilot prompts or sample slots differ')
    left,right=(training_receipts(x[4]['run_dir'],2) for x in (a,b))
    assert left.pop('actor_rope_fp32') is False and right.pop('actor_rope_fp32') is True and left==right
    methods={'vanilla':a,'vanilla_fp32_outer':b}
    for _,_,_,_,r in methods.values():
        plan=json.loads((Path(r['run_dir'])/'metadata/plan.json').read_text())
        assert plan['baseline_method']=='vanilla' and not plan.get('v7_pool') and not plan['settings']['alpha']
    result=compare_scores(2,{k:v[0] for k,v in methods.items()})
    result.update(control_only=True,common_settings=left)
    for k,v in methods.items():
        result['methods'][k].update(variance_of_mean_pp2=variances(v[0]),benchmarks=v[4]['benchmarks'],
           aime_slot_pct=(100*v[2]['AIME2025']).tolist(),aime_slot_var_pp2=float((100*v[2]['AIME2025']).var(ddof=1)))
    comp=result['comparisons']['vanilla_fp32_outer']
    for key in ('meets_5pp','clear_gain'):
        comp.pop(key)
    comp.update(variance_of_paired_mean_pp2=variances({bmk:b[0][bmk]-a[0][bmk] for bmk in PILOT}),
                normal_stop_transitions=transition_counts(a[3],b[3]),
                aime_slot_delta_pp=(100*(b[2]['AIME2025']-a[2]['AIME2025'])).tolist(),
                normal_correct_pct={k:{bmk:float(x.mean()*100) for bmk,x in completed_only(v[3]).items()}
                                    for k,v in methods.items()})
    return result


if __name__=='__main__':
    results=evaluate()
    (ROOT/'outputs/step_6_summary/v7/rope_ablation.json').write_text(json.dumps(results,indent=2)+'\n')
    for k,v in results['methods'].items():print(k,v['accuracy_pct'],v['macro_pct'])
    print(results['comparisons'])
