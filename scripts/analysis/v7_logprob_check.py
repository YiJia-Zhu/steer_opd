"""Score the exact cached tokens in isolation and in packs with reset position IDs."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch


def pack(rows, limit):
    group, size = [], 0
    for i, row in enumerate(rows):
        n = len(row['prompt_token_ids']) + len(row['token_ids'])
        if n > limit:
            raise ValueError('Row exceeds pack limit')
        if size + n > limit:
            yield group
            group, size = [], 0
        group.append(i)
        size += n
    if group:
        yield group


def describe(d):
    return dict(n=len(d), signed=float(d.mean()), mae=float(d.abs().mean()), peak=float(d.abs().max()),
                gt1=int((d.abs() > 1).sum()), gt4=int((d.abs() > 4).sum()))


@torch.inference_mode()
def score(model, rows, groups):
    values = []
    for group in groups:
        pieces = [rows[i]['prompt_token_ids'] + rows[i]['token_ids'] for i in group]
        seq = torch.tensor([t for piece in pieces for t in piece], device='cuda')[None, :]
        positions = torch.cat([torch.arange(len(piece), device='cuda') for piece in pieces])[None, :]
        h = model.model(input_ids=seq, use_cache=False, position_ids=positions).last_hidden_state[0]
        logits = []
        for i in range(0, len(h)-1, 512):
            y = seq[0,i+1:i+513]
            loss = torch.nn.functional.cross_entropy(model.lm_head(h[i:i+len(y)]).float(), y, reduction='none')
            logits.append(-loss)
        lp = torch.cat(logits).cpu()
        start = 0
        for idx, piece in zip(group, pieces, strict=True):
            n = len(rows[idx]['token_ids'])
            end = start + len(piece)-1
            values.append(lp[end-n:end].clone())
            start += len(piece)
    assert len(rows) == len(values)
    return torch.cat(values)


def main():
    from transformers import AutoModelForCausalLM
    p = argparse.ArgumentParser()
    p.add_argument('model', type=Path)
    p.add_argument('packet', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expected one assigned GPU')
    packet = torch.load(args.packet, map_location='cpu', weights_only=True)
    rows = packet['rows']
    groups = list(pack(rows, 17408))
    assert len(rows) == 128
    old = torch.cat(packet['logps']).float()
    mask = torch.cat(packet['keep']).bool()
    length = torch.cat([torch.arange(len(r['token_ids'])) for r in rows])
    ids = torch.cat([torch.tensor(r['token_ids']) for r in rows])
    result = dict(sha=sha256(args.packet.read_bytes()).hexdigest(), gpu=torch.cuda.get_device_name(),
                  groups=[len(g) for g in groups], comparisons={})
    for backend in ('sdpa', 'flash_attention_2'):
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map='cuda:0',
                    local_files_only=True, attn_implementation=backend).eval()
        isolated = score(model, rows, [[i] for i in range(len(rows))])
        if backend == 'sdpa':
            reference = isolated
            tests = {'independent_vs_rollout': isolated-old}
        else:
            packed = score(model, rows, groups)
            tests = {'flash_vs_rollout': isolated-old, 'flash_vs_sdpa': isolated-reference,
                     'packed_vs_rollout': packed-old, 'packed_vs_isolated': packed-isolated}
        for name,d in tests.items():
            assert torch.isfinite(d).all()
            bins = {'all': mask, 'first32': mask & (length<32), 'body': mask & (length>=32) & (length<4096),
                    'late': mask & (length>=4096), 'eos': mask & (ids == 151645)}
            report = {k:describe(d[m]) for k,m in bins.items() if m.any()}
            report['worst'] = [dict(i=i, token=int(ids[i]), pos=int(length[i]), old=float(old[i]), delta=float(d[i]))
                               for i in d.abs().masked_fill(~mask,-1).topk(10).indices.tolist()]
            result['comparisons'][name] = report
            print(name, report['all'], flush=True)
            args.out.write_text(json.dumps(result, indent=2)+'\n')
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
