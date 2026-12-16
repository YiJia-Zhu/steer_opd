"""Check scoring on the exact first VERL batch under mixed precision and packed attention."""
import json
from pathlib import Path
import os

import numpy as np
import torch

from steer_opd.resumable_core import require_gpu
from steer_opd.training.verl_entry import activate_verl
from v7_logprob_check import describe, score
from v7_batch import gather, ROOT

OUT = ROOT/'outputs/step_6_summary/v7'
PANEL = OUT/'quick_vanilla_1'


def inputs():
    records = gather(PANEL)
    x = np.load(next(PANEL.glob('*.npz')))
    array, offsets = x['source_prompt_token_ids'], x['source_prompt_token_ids_offsets']
    for i, r in enumerate(records):
        r['prompt_token_ids'] = array[offsets[i]:offsets[i+1]].tolist()
    return records


@torch.no_grad()
def main():
    require_gpu()
    torch.cuda.set_per_process_memory_fraction(float(os.environ['V7_MEMORY_FRACTION']))
    activate_verl()
    from transformers import AutoModelForCausalLM
    from verl.models.transformers.monkey_patch import apply_monkey_patch
    from verl.utils.torch_functional import logprobs_from_logits
    from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, calculate_workload
    rows = inputs()
    flat = [r['prompt_token_ids']+r['token_ids'] for r in rows]
    lengths = torch.tensor(list(map(len,flat)))
    work = calculate_workload(lengths).tolist()
    for n in range((sum(lengths.tolist())+17407)//17408,len(flat)+1):
        groups = get_seqlen_balanced_partitions(work,n,equal_size=False)
        if all(int(lengths[g].sum())<=17408 for g in groups):
            break
    model = AutoModelForCausalLM.from_pretrained(ROOT/'assets/models/Qwen3-4B',dtype=torch.bfloat16,
        local_files_only=True,device_map='cuda:0',attn_implementation='flash_attention_2')
    model.eval()
    single = score(model, rows, [[i] for i in range(len(rows))])
    print('single',describe(single),flush=True)
    variant = os.environ.get('REPLAY_IMPL','plain')
    assert variant in ('plain','actor','rope','outer','ieee')
    invariant = variant in ('actor','outer','ieee')
    check = {}
    if invariant:
        from verl.workers.engine.utils import enable_batch_invariance
        enable_batch_invariance()
        module = model.model.rotary_emb
        positions = torch.arange(17408, device='cuda')[None,None,:].float()
        inverse = module.inv_freq[None,:,None].float()
        via_kernel = inverse @ positions
        exact = inverse * positions
        equal = via_kernel[0,0,:-1]==via_kernel[0,0,1:]
        check = dict(first_channel=via_kernel[0,0,2046:2055].tolist(),
            unique=[int(via_kernel[0,0,a:b].unique().numel()) for a,b in
                    [(0,2048),(2048,4096),(4096,8192),(8192,16384)]],
            collisions=int(equal.sum()), max_phase_error=float((via_kernel-exact).abs().max()))
        print('positions',check,flush=True)
        if variant == 'outer':
            import sys
            sys.path.insert(0, str(ROOT/'runtime/training'))
            from actor_linear_backward import configure_actor_rope
            configure_actor_rope(model)
    if variant == 'rope':
        module = model.model.rotary_emb
        module.inv_freq = module.inv_freq.bfloat16().float()
    apply_monkey_patch(model)
    model.train()
    packed = {}
    for g in groups:
        ids = torch.tensor([t for i in g for t in flat[i]],device='cuda')
        pos = torch.cat([torch.arange(len(flat[i]),device='cuda') for i in g])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z = model(input_ids=ids[None,:],position_ids=pos[None,:],use_cache=False).logits[0]
        y = ids.roll(-1)
        a = logprobs_from_logits(z,y,batch_invariant=invariant).float().cpu()
        b = torch.cat([-torch.nn.functional.cross_entropy(v.float(),w,reduction='none')
                       for v,w in zip(z.split(512), y.split(512))]).cpu()
        del z
        start = 0
        for i in g:
            end = start+len(flat[i])-1
            window = slice(end-len(rows[i]['token_ids']),end)
            packed[i] = (a[window],b[window])
            start=end+1
    p, ref = [torch.cat([packed[i][j] for i in range(len(flat))]) for j in (0,1)]
    assert len(single)==len(p)==len(ref)==293889
    report={'position_check':check, 'sequences':len(flat), 'packs':len(groups), 'single':describe(single),
            'packed':describe(p), 'ce_difference':describe(p-ref),
            'attention_difference':describe(ref-single),'packed_vs_single':describe(p-single)}
    print(report,flush=True)
    stem = 'replay' if variant == 'plain' else f'replay_{variant}'
    torch.save(dict(single=single,packed=p,packed_torch=ref,groups=groups),OUT/f'{stem}.pt')
    (OUT/f'{stem}.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
