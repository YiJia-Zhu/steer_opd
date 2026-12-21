"""Replay archived Olmo actions with the rollout bmm kernel and the actor's FP32 RoPE."""

from hashlib import sha256
import os

import numpy as np
import torch

from v76_paths import BASE, ROOT, student
from v7_logprob_check import describe, score
from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.resumable_core import atomic_json, read_json, require_gpu


@torch.inference_mode()
def main():
    from transformers import AutoModelForCausalLM
    from vllm.model_executor.determinism import batch_invariant
    from actor_linear_backward import configure_actor_rope

    require_gpu()
    assert os.environ['VLLM_BATCH_INVARIANT'] == '1'
    mode = os.environ.get('TRITON_F32_DEFAULT', 'default')
    assert mode in ('default', 'ieee')
    torch.cuda.set_per_process_memory_fraction(0.48)
    key = 'olmo_low_sft54'
    path = BASE / key
    panel = path / 'steps2_lr1e6/vanilla/01'
    manifest, = panel.glob('?' * 64 + '.json')
    arrays, = panel.glob('*.npz')
    assert sha256(arrays.read_bytes()).hexdigest() == read_json(manifest)['payload']['sha256']
    with np.load(arrays) as z:
        def split(field):
            return np.split(z[field], z[field + '_offsets'][1:-1])
        rows = [dict(prompt_token_ids=p.tolist(), token_ids=y.tolist()) for p, y in
                zip(split('source_prompt_token_ids'), split('source_token_ids'), strict=True)]
        aligned = torch.from_numpy(z['alignment_mask']).bool()
    assert len(rows) == 128
    plan = read_json(path / 'first/plan.json')
    model_path = ROOT / student(key)
    assert checkpoint_content_id(model_path) == plan['assets']['model_content_ids']['student']
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16, device_map='cuda:0',
        attn_implementation='flash_attention_2',
    ).eval()
    batch_invariant.init_batch_invariance()
    assert batch_invariant._batch_invariant_MODE
    positions = torch.arange(17408, dtype=torch.float32, device='cuda')[None, None, :]
    freq = model.model.rotary_emb.sliding_attention_inv_freq[None, :, None]
    legacy = freq @ positions
    ranges = [(0, 2048), (2048, 4096), (4096, 8192), (8192, 16384)]
    result = dict(
        request=manifest.stem, mode=mode, model=plan['assets']['model_content_ids']['student'],
        phases=legacy[0, 0, 2046:2055].tolist(),
        unique=[int(legacy[0, 0, l:r].unique().numel()) for l, r in ranges],
        phase_error=float((legacy - freq * positions).abs().max()),
    )
    print(result, flush=True)
    groups = [[i] for i in range(len(rows))]
    original = score(model, rows, groups)
    configure_actor_rope(model)
    fixed = score(model, rows, groups)
    diff = fixed - original
    pos = torch.cat([torch.arange(len(r['token_ids'])) + len(r['prompt_token_ids']) - 1 for r in rows])
    assert torch.isfinite(diff).all() and diff.shape == aligned.shape == pos.shape
    result['all'] = describe(diff[aligned])
    result['by_position'] = {
        str(l): describe(diff[m]) for l, r in ranges if (m := (pos >= l) & (pos < r) & aligned).any()
    }
    print(result['all'], result['by_position'], flush=True)
    atomic_json(path / ('precision_' + mode + '.json'), result)


if __name__ == '__main__':
    main()
