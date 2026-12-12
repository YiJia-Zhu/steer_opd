"""Additional local repairs on archived SphVMF failures, separate from DAPO."""

import json
from fork_cases import OUT, ROOT
from steer_opd.math_data import prompt_ids, TASK_SUFFIX

AIME = [
    (
        "I",
        5,
        45,
        "279",
        "Total of 6 subsets.",
        "Two more subsets are {1,3,6,8} and {1,4,5,8}. Total of 8 subsets.",
        "补上遗漏的两组，八组的和均为 18。",
    ),
    (
        "II",
        6,
        43,
        "293",
        r"(9, 0) + (-6, 0) = (3, 0)$.",
        r"(9, 0) + (6, 0) = (15, 0)$.",
        "内切点在大圆上。",
    ),
    (
        "II",
        6,
        44,
        "293",
        r"the point $D$ is at $(9, 15)$ or $(9, -15)$.",
        r"the point $D$ is at $(9, 12)$ or $(9, -12)$.",
        "9²+12²=15²。",
    ),
    (
        "II",
        7,
        43,
        "237",
        r"(9 \cdot 5)^2 = 3^2 \cdot 5^2",
        r"(9 \cdot 5)^2 = 3^4 \cdot 5^2",
        "9²=3⁴。",
    ),
    (
        "II",
        7,
        44,
        "237",
        "But this counts all subsets (including the empty set) that have at least one element with $ a = 4 $ and at least one with $ b = 2 $. Since we want nonempty subsets, we subtract 1 (the empty set) from the total.",
        "This counts all subsets (excluding the empty set) that have at least one element with $ a = 4 $ and at least one with $ b = 2 $. Since these subsets are already nonempty, we do not subtract 1 from the total.",
        "满足两个存在性条件的交集已经排除空集。",
    ),
    (
        "II",
        11,
        43,
        "113",
        r"the graph formed by connecting each vertex to $ v_{i+k} $ is a perfect matching.",
        r"the graph formed by connecting each vertex to $ v_{i+k} $ contains a perfect matching.",
        "固定步长图只需包含完美匹配。",
    ),
    (
        "II",
        11,
        44,
        "113",
        r"\gcd(d, 24) \text{ is divisible by } 12.",
        r"\gcd(d, 24) \text{ divides } 12.",
        "24/g 为偶数等价于 g 整除 12。",
    ),
]


def prepare():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        ROOT / "assets/models/Qwen3-4B", local_files_only=True
    )
    suite = ROOT / "outputs/step_5_eval/math500_suite"

    def read(method):
        return {
            (r["question_id"], r["seed"]): r
            for r in json.loads(
                (
                    suite / f"dapo_formal_{method}_lr1e6_step24/responses.json"
                ).read_text()
            )
        }

    base = read("vanilla")
    treated = read("spherical_vmf_axis_a020")
    cases = []
    for paper, num, seed, gold, wrong, good, reason in AIME:
        key = f"AIME2025/aime2025-{paper}.jsonl:{num - 1}"
        r = treated[key, seed]
        assert not r["correct"] and base[key, seed]["correct"]
        question = (
            tok.decode(r["prompt_token_ids"])
            .split("user\n", 1)[1]
            .split(TASK_SUFFIX)[0]
        )
        assert prompt_ids(tok, question, enable_thinking=False) == r["prompt_token_ids"]
        pre, _, after = r["text"].partition(wrong)
        assert _ and after, (key, seed)
        cases.append(
            dict(
                id=key,
                index=f"{paper}-{num}",
                seed=seed,
                question=question,
                prefix=pre,
                wrong=wrong,
                good=good,
                after=after[:140],
                reason=reason,
                gold=gold,
            )
        )
    target = OUT / "aime_cases.json"
    content = json.dumps(cases, ensure_ascii=False, indent=2)
    if target.exists():
        assert target.read_text() == content
    else:
        target.write_text(content)
    print(len(cases))


if __name__ == "__main__":
    prepare()
