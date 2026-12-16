"""One in-memory AdamW step per method on the same 32 questions. No test benchmarks."""
from collections import defaultdict
from hashlib import sha256
import json
import os
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from fork_student import make_work, score
from steer_opd.math_data import prompt_ids
from steer_opd.resumable_core import atomic_json, require_gpu
from v7 import apply_v7
from v7_scores import DATA, OUT, ROOT

STUDENT = ROOT / 'assets/models/Qwen3-4B'
SOURCE = DATA / 'v6_cs_opd_tau_calib32/student_rollouts.pt'


def inputs(*, rule=True):
    cache = torch.load(OUT / 'probe32.pt', map_location='cpu', weights_only=True)
    assert cache['source_sha'] == sha256(SOURCE.read_bytes()).hexdigest()
    rows = torch.load(SOURCE, map_location='cpu', weights_only=True)['records']
    for r, t in zip(rows, cache['rows'], strict=True):
        assert r['id'] == t['id'] and len(r['token_ids']) == len(t['raw']) == len(t['mask'])
    pad = torch.nn.utils.rnn.pad_sequence
    raw = pad([r['raw'] for r in cache['rows']], batch_first=True)
    mask = pad([r['mask'] for r in cache['rows']], batch_first=True)
    batch = SimpleNamespace(batch={'advantages': raw, 'response_mask': mask})
    labels = [dict(question_id=r['question_id'], sv_student_positive=r['label']=='positive') for r in rows]
    metrics = apply_v7(batch, labels, group_size=4, rule=rule)
    method = {True: 'v7', 'smooth': 'v71', 'odds': 'v72', 'ties': 'v73'}[rule]
    return rows, mask, {'vanilla': raw, method: batch.batch['advantages']}, metrics


def held_out(tok, ids):
    forks = [r for r in json.loads((DATA / 'sphvmf_forks/cases.json').read_text()) if r['primary']]
    assert len(forks) == 28 and not ids.intersection(r['id'] for r in forks)
    work = [x for x in make_work(tok, forks) if x[0]['kind'] == 'branch']
    questions = json.loads((ROOT / 'data/opd/dapo_diag_n1024_v1/questions_source.json').read_text())
    prompts = {q['id']: prompt_ids(tok, q['question'], enable_thinking=False) for q in questions[:128]}
    assert not ids.intersection(prompts)
    # One original correct/wrong pair per question, fixed before the update.
    rows = json.loads((DATA / 'sphvmf_centroids/base.json').read_text())['rows']
    labels = json.loads((DATA / 'sphvmf_centroids/base_labels.json').read_text())['labels']
    pairs = defaultdict(dict)
    for r, y in zip(rows, labels, strict=True):
        if y in ('right', 'wrong'):
            pairs[r['id']].setdefault(y, r['text'])
    matched = [(q, prompts[q], [tok.encode(b[k], add_special_tokens=False) for k in ('right','wrong')])
               for q, b in sorted(pairs.items()) if len(b) == 2]
    assert len(matched) == 50
    return work, matched


@torch.no_grad()
def evaluate(model, held):
    model.eval()
    work, matched = held
    records = []
    for meta, seq, pair in work:
        first, span = score(model, seq, pair)
        records.append(dict(index=meta['j'], first=first[0]-first[1], span=sum(span[0])-sum(span[1]),
                            normalized=np.mean(span[0])-np.mean(span[1])))
    scores = []
    for q, prompt, traces in matched:
        observed, eos = [], []
        for ids in traces:
            full_ids = torch.tensor([prompt+ids], device='cuda')
            h = model.model(input_ids=full_ids, use_cache=False).last_hidden_state[0, len(prompt)-1:]
            lps = []
            for i in range(0, len(ids), 512):
                targets = full_ids[0, len(prompt)+i:len(prompt)+i+512]
                logits = model.lm_head(h[i:i+len(targets)]).float()
                lps.append(-torch.nn.functional.cross_entropy(logits, targets, reduction='none'))
            observed.append(float(torch.cat(lps).mean()))
            eos.append(float(model.lm_head(h[-1]).float().log_softmax(-1)[151645]))
        scores.append(dict(q=q, right=observed[0], wrong=observed[1], gap=observed[0]-observed[1],
                           eos_right=eos[0], eos_wrong=eos[1]))
    return dict(forks=records, pairs=scores)


def update(model, rows, mask, advantages):
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    count = int(mask.sum())
    for i, r in enumerate(rows):
        p, tokens = r['prompt_token_ids'], r['token_ids']
        n = len(tokens)
        x = torch.tensor([p+tokens], device='cuda')
        a = advantages[i, :n].masked_fill(~mask[i, :n], 0.).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, len(p)-1:-1]
            losses = []
            def chunk_loss(z, target, w):
                nll = torch.nn.functional.cross_entropy(model.lm_head(z).float(), target, reduction='none')
                return torch.dot(nll, w)
            for j in range(0, n, 1024):
                losses.append(torch.utils.checkpoint.checkpoint(
                    chunk_loss, h[j:j+1024], x[0, len(p)+j:len(p)+j+1024], a[j:j+1024], use_reentrant=False))
            loss = sum(losses)/count
        loss.backward()
        if (i+1) % 16 == 0:
            print('backward', i+1, 'peak GiB', round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    # First bias-corrected AdamW step, applied parameter by parameter without persistent moments.
    with torch.no_grad():
        for param in model.parameters():
            if param.grad is not None:
                grad = param.grad
                param.mul_(1-1e-5*0.01).addcdiv_(grad, grad.abs().add_(1e-8), value=-1e-5)
                param.grad = None
    return float(norm)


def compare(a, b):
    result = {}
    for panel, keys in [('forks', ['first','span','normalized']), ('pairs', ['gap','right','wrong','eos_right','eos_wrong'])]:
        for key in keys:
            d = np.array([x[key]-y[key] for x, y in zip(a[panel], b[panel], strict=True)])
            boot = np.random.default_rng(42).choice(d, (20000,len(d))).mean(1)
            result[key] = dict(mean=float(d.mean()), wins=int((d>0).sum()), n=len(d),
                               ci95=np.quantile(boot, [.025,.975]).tolist())
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--smooth', action='store_true')
    group.add_argument('--odds', action='store_true')
    args = parser.parse_args()
    require_gpu()
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('V7_MEMORY_FRACTION', '0.55')))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    rule = 'odds' if args.odds else ('smooth' if args.smooth else True)
    rows, mask, variants, metrics = inputs(rule=rule)
    tokenizer = AutoTokenizer.from_pretrained(STUDENT, local_files_only=True)
    held = held_out(tokenizer, {r['question_id'] for r in rows})
    print(metrics, flush=True)
    out = dict(stats=metrics, probes={}, norms={}, comparison={})
    for method, adv in variants.items():
        model = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.float32, device_map='cuda:0',
                                                     local_files_only=True, attn_implementation='sdpa')
        if 'base' not in out['probes']:
            out['probes']['base'] = evaluate(model, held)
        print('update', method, flush=True)
        out['norms'][method] = update(model, rows, mask, adv)
        out['probes'][method] = evaluate(model, held)
        for other in ('base','vanilla'):
            if method != other:
                result = compare(out['probes'][method], out['probes'][other])
                out['comparison'][f'{method}_minus_{other}'] = result
                print(method, other, result, flush=True)
        suffix = {True: '', 'smooth': '_v71', 'odds': '_v72'}[rule]
        atomic_json(OUT / f'update32{suffix}.json', out)
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
