"""Independent frozen forwards, retaining only logits at the decision and fragment positions."""
from hashlib import sha256
import os
import time
import torch
from transformers import AutoModelForCausalLM
from steer_opd.resumable_core import require_gpu,atomic_json
from v7_gradient import DEST,ROOT


@torch.inference_mode()
def main():
    from steer_opd.checkpoint_identity import checkpoint_content_id
    require_gpu()
    torch.cuda.set_per_process_memory_fraction(float(os.environ['V7_MEMORY_FRACTION']))
    torch.backends.cuda.matmul.allow_tf32=False
    obj=torch.load(DEST/'tasks.pt',weights_only=True,map_location='cpu')
    path=ROOT/'assets/models/Qwen3-4B'
    assert checkpoint_content_id(path)==obj['model']
    assert not (DEST/'scores.json').exists()
    model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,device_map='cuda:0',
            local_files_only=True,attn_implementation='flash_attention_2').eval()
    scores=[]
    begin=time.monotonic()
    for i,r in enumerate(obj['work']):
        row={}
        for k,prompt in r['prompts'].items():
            ids=torch.tensor([prompt+r['tail']],device='cuda')
            assert ids.size(1)<=model.config.max_position_embeddings
            positions=[len(prompt)-1+j for j in r['offsets']]
            h=model.model(input_ids=ids,use_cache=False).last_hidden_state[0,positions]
            lp=model.lm_head(h).float().log_softmax(-1)
            assert all(len(a)==len(r['targets'][0]) for a in r['targets'])
            row[k]=lp.gather(1,torch.tensor(r['targets'],device='cuda')).tolist()
        scores.append(row)
        if i%32==31:print(i+1,time.monotonic()-begin,flush=True)
    atomic_json(DEST/'scores.json',dict(scores=scores,sha=sha256((DEST/'tasks.pt').read_bytes()).hexdigest(),
                 model=obj['model'],isolated=True,peak_gib=torch.cuda.max_memory_allocated()/2**30))
    print('done',len(scores),time.monotonic()-begin)


if __name__=='__main__':main()
