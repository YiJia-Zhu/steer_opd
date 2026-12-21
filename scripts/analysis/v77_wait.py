"""Independent controls for the contribution of standalone Wait actions on Qwen."""
import argparse
from collections import Counter
import re

import torch

from v77_stage import (BASE, MODELS, TEACHER, ByteLevelCodec, activate_verl, packet,
                       rewards, rows_for, save, tokenizer)

ROOT = BASE / 'qwen'
ARM = 'wait_only'
WAIT = re.compile(r'\bwait\b', re.IGNORECASE)
# Qwen3-4B encodes these words with or without one leading space.
WAIT_IDS = {14190, 13824, 11489, 3783, 71032, 54390}
SPLITS = ("no_wait_sum", "raw_wait_sum")


def wait_indices(y, decode):
    """Use original action indices, including when re-encoding would change the prefix."""
    text = decode(y)
    ends = {m.end() for m in WAIT.finditer(text)}
    hits = []
    for j, token in enumerate(y):
        if token in WAIT_IDS and len(decode(y[:j+1])) in ends:
            hits.append(j)
    if len(hits) != len(ends):
        raise ValueError('Standalone wait did not align to a single Qwen token')
    return hits


def split_wait(y, full, decode):
    """Partition original signed weights without changing either scale or prefix."""
    if full.shape != (len(y),) or not torch.isfinite(full).all():
        raise ValueError("One finite weight required per token")
    mask = torch.zeros_like(full, dtype=torch.bool)
    mask[wait_indices(y, decode)] = True
    removed = full.masked_fill(mask, 0.)
    kept = full.masked_fill(~mask, 0.)
    assert torch.equal(removed + kept, full) and not (removed * kept).any()
    return removed, kept, mask


def partition(arm, rows, flags, full, tok):
    """Apply the specified intervention only to normal wrong answers in this batch."""
    index = SPLITS.index(arm)
    selected, counts = [], Counter()
    energy = total = 0.
    for row, (_, good, wrong), w in zip(rows, flags, full, strict=True):
        if not wrong:
            assert not w.any()
            selected.append(w)
            continue
        assert not good
        parts = split_wait(row["token_ids"], w, tok.decode)
        selected.append(parts[index])
        wait, mask = parts[1:]
        counts.update(matched=int(mask.sum()), positive=int((wait > 0).sum()),
                      negative=int((wait < 0).sum()), active_rows=int(bool(wait.any())))
        energy += float(wait.double().square().sum())
        total += float(w.double().square().sum())
    if not total or not any(v.any() for v in selected):
        raise ValueError("No nonzero actions for this intervention")
    return selected, dict(**counts, token_energy_share=energy/total)


def prepare(step):
    from dynamic_sv import repetitive_suffix_keep_length
    from steer_opd.training.losses import training_alignment
    tok = tokenizer(MODELS['qwen'])
    student, teacher = ByteLevelCodec(tok), ByteLevelCodec(tokenizer(TEACHER))
    rows, _ = rows_for('qwen', tok, None if step == 1 else ARM)
    pos, _ = rewards(rows, positive_only=True)
    # Match bare_sum's denominator even though only the selected actions get gradients.
    n = sum(p.numel() for p in pos if p.any())
    weights = [torch.zeros_like(p) for p in pos]
    questions, selected = set(), Counter()
    normal_wrong = total = 0
    for r, w in zip(rows, weights, strict=True):
        if not r['sv_student_negative']:
            continue
        normal_wrong += 1
        y, stop = r['token_ids'], r['sampled_stop_id']
        align = training_alignment(y, student, teacher, sampled_stop_id=stop)
        keep = repetitive_suffix_keep_length(y, student.eos, sampled_stop_id=stop)
        mask = torch.tensor(align['alignment_mask']) & (torch.arange(len(y)) < keep)
        n += int(mask.sum())
        for j in wait_indices(y, tok.decode):
            total += 1
            if mask[j]:
                assert tok.decode([y[j]]).strip().lower() == 'wait'
                w[j] = 1.
                selected[str(y[j])] += 1
                questions.add(r['question_id'])
    stats = dict(step=step, normal_wrong=normal_wrong, matched=total, actions=sum(selected.values()),
                 rows=sum(int(w.any()) for w in weights), questions=len(questions),
                 ids=dict(selected), denominator=max(n, 40000))
    print(stats, flush=True)
    if step == 1:
        assert (n, stats['actions'], stats['rows'], len(questions)) == (191811, 32, 15, 8)
    if not selected:
        raise ValueError('No rewarded tokens in batch')
    packet('qwen', rows, ARM, weights, stats['denominator'], step=step, lr=1e-5)
    save(ROOT/ARM/f'wait{step}.json', stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', type=int, choices=(1, 2))
    args = parser.parse_args()
    torch.set_num_threads(2)
    activate_verl()
    prepare(args.step)
