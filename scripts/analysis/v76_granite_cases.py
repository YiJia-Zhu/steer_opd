"""CPU replay of six hand-labelled math fragments from the original Granite first batch."""

import json

import numpy as np
import torch

from v76_sources import ROOT, activate_verl, build_solution_inputs, load_solutions, gather, atomic_json

# Inclusive byte spans selected by their text, before evaluating the three score differences.
CASES = {
    0: (r'3 \times 75 = 225', 'Locate the largest palindrome ≤\u202f225'),
    5: (r'divisible by both \(2\) and \(3\)', r'a\in\{2,3,4,5,6\}\ \text{or}\ b\in\{2,3,4,5,6\}'),
    7: (r'\frac23\) of 24 = \(16\)', r'|A\cup B\cup C\cup D|_{\min}=24-4=20'),
    13: (
        r'H = 0.360\,N = \frac{360}{1000}N = \frac{9}{25}N',
        r'So she got \(0.400 \times 5 = 2\) hits in those 5 at\u2011bats.'.replace(r'\u2011', '‑'),
    ),
    14: (r'r_{1}+r_{2}=m,\qquad r_{1}r_{2}=n', 'No other prime pair can give a sum'),
    111: (r'2\pi(60)=120\pi', 'its circumference is the difference of the outer and inner circumferences'),
}


@torch.inference_mode()
def main():
    activate_verl()
    from transformers import AutoTokenizer, AutoModelForCausalLM

    base = ROOT / 'outputs/step_6_summary'
    path = base / 'granite41_3b/steps24/v76g/01'
    (planfile,) = ROOT.glob(
        'outputs/step_4_train/ablation/*/*/shared/formal_granite41_3b_dapo_tpass_v76g_step24_*/metadata/plan.json'
    )
    plan = json.loads(planfile.read_text())
    (manifest,) = path.glob('?' * 64 + '.json')
    assert plan['binding'] == json.loads(manifest.read_text())['plan_binding']
    rows = gather(path)
    gold = {
        q['id']: str(q['answer'])
        for q in json.loads((ROOT / plan['input_data_dir'] / 'questions_source.json').read_text())
    }
    tok = AutoTokenizer.from_pretrained(ROOT / plan['student'], local_files_only=True)
    cache = load_solutions(plan, gold)
    tasks, stats = build_solution_inputs(rows, tok, gold, cache, 4, rule='solution_reverse')
    prompts = {i: p for i, p, y in tasks}
    teacher = torch.load(path / 'observed_logps.pt', map_location='cpu', weights_only=True)
    with np.load(next(path.glob('*.npz'))) as z:
        data = {k: z[k] for k in z.files if k.startswith(('unit_', 'response_utf8'))}

    def get(k, i):
        return data[k][slice(*data[k + '_offsets'][i : i + 2])]

    for i, fragments in CASES.items():
        raw = get('response_utf8', i).tobytes()
        for text in fragments:
            assert raw.count(text.encode()) == 1, (i, text)
    model = AutoModelForCausalLM.from_pretrained(
        ROOT / plan['student'], local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa'
    ).eval()

    def scores(p, y):
        ids = torch.tensor([p + y])
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(y) + 1).logits[0, :-1].float()
        return -torch.nn.functional.cross_entropy(logits, ids[0, len(p) :], reduction='none')

    report = {}
    for i, fragments in CASES.items():
        row = rows[i]
        raw = get('response_utf8', i).tobytes()
        ids = row['token_ids']
        lp, conditional = (scores(p, ids) for p in (row['prompt_token_ids'], prompts[i]))
        q = row['question_id']
        ref = 'S+' if any(x['question_id'] == q and x['sv_student_positive'] for x in rows) else 'T+'
        report[i] = dict(reference=ref, question=q)
        for name, fragment in zip(('correct', 'error'), fragments, strict=True):
            lo = raw.index(fragment.encode())
            hi = lo + len(fragment.encode())
            boundaries = get('unit_bytes', i)
            included = (boundaries[:, 1] > lo) & (boundaries[:, 0] < hi) & get('unit_valid', i)
            pairs = []
            for (a, b), (c, d) in get('unit_ranges', i)[included]:
                x = lp[a:b].mean()
                pairs.extend(
                    [(float(teacher[i][c:d].mean() - x), float(conditional[a:b].mean() - x))] * int(b - a)
                )
            a, b = np.array(pairs).T
            report[i][name] = dict(
                text=fragment,
                tokens=len(a),
                a=float(a.mean()),
                b=float(b.mean()),
                reverse=float((a - b).mean()),
                median=float(np.median([a, b, 0 * a], axis=0).mean()),
                flip_neg_to_pos=int(((a < 0) & (a - b > 0)).sum()),
                flip_pos_to_neg=int(((a > 0) & (a - b < 0)).sum()),
            )
        print(
            i,
            ref,
            [(k, [round(report[i][k][j], 4) for j in ('a', 'b', 'reverse')]) for k in ('correct', 'error')],
            flush=True,
        )
    atomic_json(base / 'transfer/granite/cases.json', report)


if __name__ == '__main__':
    main()
