"""Freeze vanilla span advantages on the disjoint V6 32-question probe, including unfinished traces."""
from collections import Counter
from hashlib import sha256
import os

import torch

from dynamic_sv import repetitive_suffix_keep_length
from steer_opd.easysteer_static import fixed_prefix_scores
from steer_opd.experiment_runtime import configure_seed
from steer_opd.math_data import prompt_ids
from steer_opd.p0_reference import TOKENIZER, TEACHER, CONTEXT
from steer_opd.p0_screen import STUDENT, load_codec
from steer_opd.resumable_core import atomic_torch
from steer_opd.training.losses import training_alignment, distillation_loss
from steer_opd.training.sleep_engine import create_sleep_engine
from v7_scores import DATA, OUT, ROOT

SOURCE = DATA / 'v6_cs_opd_tau_calib32/student_rollouts.pt'


def main():
    configure_seed(42)
    records = torch.load(SOURCE, map_location='cpu', weights_only=True)['records']
    assert len(records) == 128 and set(Counter(r['question_id'] for r in records).values()) == {4}
    student = load_codec(STUDENT)
    teacher = load_codec(TOKENIZER)
    engine = create_sleep_engine(
        ROOT / TEACHER, teacher.support_size, max_model_len=CONTEXT, tensor_parallel_size=1,
        memory=float(os.environ.get('V7_MEMORY_FRACTION', '0.60')), enforce_eager=True,
        disable_autotune=True, startup_seconds=1800,
    )
    cached = []
    for start in range(0, len(records), 12):
        chunk = records[start:start+12]
        plans, native = [], []
        for r in chunk:
            plan = training_alignment(r['token_ids'], student, teacher, sampled_stop_id=r['sampled_stop_id'])
            prompt = prompt_ids(teacher.tokenizer, r['question'], enable_thinking=False)
            assert r['prompt_token_ids'] == prompt_ids(student.tokenizer, r['question'], enable_thinking=False)
            plans.append(plan)
            native.append(dict(id=r['id'], prompt_token_ids=prompt, token_ids=plan['native_response_ids']['teacher']))
        replies = fixed_prefix_scores(engine, native, [False]*len(chunk), include_sampled=True)
        for r, plan, reply in zip(chunk, plans, replies, strict=True):
            keep = repetitive_suffix_keep_length(r['token_ids'], student.eos, sampled_stop_id=r['sampled_stop_id'])
            scored = distillation_loss(plan, r['student_logps'].float(), reply['sampled_logps'].float().cpu(),
                                       response_mask=torch.arange(len(r['token_ids'])) < keep)
            cached.append(dict(id=r['id'], mask=scored.alignment_mask, raw=scored.advantages))
        print('scored', len(cached), flush=True)
    atomic_torch(OUT / 'probe32.pt', dict(source_sha=sha256(SOURCE.read_bytes()).hexdigest(), rows=cached))


if __name__ == '__main__':
    main()
