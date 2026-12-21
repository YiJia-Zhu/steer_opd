"""Audit real training trajectories saved from scorer/batch before retention removes them."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def gather(folder):
    request, = folder.glob('?'*64+'.json')
    manifest = json.loads(request.read_text())
    path = folder / Path(manifest['payload']['path']).name
    if sha256(path.read_bytes()).hexdigest() != manifest['payload']['sha256']:
        raise ValueError('Corrupt scorer input')
    buf = np.load(path)
    meta = json.loads(buf['metadata_utf8'].tobytes())
    offsets = buf['source_token_ids_offsets']
    prompt_offsets = buf['source_prompt_token_ids_offsets']
    prompts = buf['source_prompt_token_ids']
    responses = buf['source_token_ids']
    rows = []
    for i, item in enumerate(meta['rows']):
        tokens = responses[offsets[i]:offsets[i+1]]
        prompt = prompts[prompt_offsets[i]:prompt_offsets[i+1]]
        rows.append(dict(item['source'], prompt_token_ids=prompt.tolist(), token_ids=tokens.tolist(),
                         student_sha256=sha256(tokens.tobytes()).hexdigest()))
    buf.close()
    if len(rows)!=128 or set(Counter(r['question_id'] for r in rows).values())!={4}:
        raise ValueError('Incomplete training rollout')
    return rows


def analyze(folder, step, student='assets/models/Qwen3-4B'):
    sys.path.insert(0, str(ROOT/'runtime/training'))
    from steer_opd.training.verl_entry import activate_verl
    activate_verl()
    from dynamic_sv import grade_inbatch_student_rollouts
    from transformers import AutoTokenizer
    from steer_opd.compass_alignment import ByteLevelCodec
    from steer_opd.sft_baseline import final_boxed_answer
    rows = gather(folder)
    path = ROOT/'data/opd/dapo_tpass_n10336_opd_train_v1/questions_source.json'
    qs = json.loads(path.read_text())[(step-1)*32:step*32]
    gold = {q['id']:str(q['answer']) for q in qs}
    assert set(gold)=={r['question_id'] for r in rows}
    t = AutoTokenizer.from_pretrained(ROOT/student,local_files_only=True)
    from steer_opd.math_data import prompt_ids
    for row in rows:
        if row['prompt_token_ids'] != prompt_ids(t, row['question'], enable_thinking=False):
            raise ValueError('Scorer prompt and student tokenizer do not match')
    counts = grade_inbatch_student_rollouts(rows,t,ByteLevelCodec(t).eos,gold,classify_wrong=True)
    records=[]
    for r in rows:
        tokens=r['token_ids']
        text=t.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        records.append(dict(q=r['question_id'],length=len(tokens),sha256=r['student_sha256'],
                            correct=r['sv_student_positive'],wrong=r['sv_student_negative'],
                            eos=r['sv_student_normal_eos'],answer=final_boxed_answer(text),gold=gold[r['question_id']],
                            opening=text[:120],tail=text[-140:]))
    counts['over8k']=sum(r['length']>8192 for r in records)
    counts['length_limit']=sum(r['length']==16384 for r in records)
    counts['tokens']=sum(r['length'] for r in records)
    counts['first32_distinct']=len({r['opening'][:32] for r in records})
    (folder/'outcomes.json').write_text(json.dumps(dict(counts=counts,rows=records),indent=2,ensure_ascii=False)+'\n')
    print(counts)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('step',type=int)
    parser.add_argument('--student', default='assets/models/Qwen3-4B')
    args=parser.parse_args()
    analyze(args.folder,args.step,args.student)
