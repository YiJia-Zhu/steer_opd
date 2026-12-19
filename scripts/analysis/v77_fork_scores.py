"""Compare frozen actions of original and verified alternative branches from v77_forks."""

import argparse
from collections import defaultdict
import json

import numpy as np

from v77_natural import DEST, ROOT, result, read
from v77_fusion import methods
from v77_positions import ORDER, OUT

STEM = "fig_v77_natural_forks"
ARMS = ("a", "b", "u", "text", "wa", "shuffled")
TIE = 1e-5  # FP32 cross-entropy differences can leave tiny residuals at tied BF16 margins.


def extract():
    records = read(DEST / "branch_labels.json")
    t = result("branch_teacher")
    assert (
        t["model"] == read(ROOT / "data/opd/dapo_tpass_splits_manifest_v1.json")["teacher_model_content_id"]
    )
    teacher = read(DEST / "branch_teacher.json")["inputs"]
    s = {k: result(k + "_branches") for k in ORDER}
    students = {k: read(DEST / f"{k}_branches.json")["inputs"] for k in ORDER}
    for k, v in s.items():
        assert v["model"] == result(k + "_fork")["model"]
        assert students[k].keys() == v["scores"].keys()
    assert set(teacher) == set(t["scores"]) == {a["name"] for r in records for a in r.get("arms", [])}
    for r in records:
        if not r["aligned"]:
            continue
        k = r["key"]
        contexts = []
        for arm in r["arms"]:
            name = arm["name"]
            a = students[k][name]
            d = teacher[name]
            contexts.append((a["prompts"], a["y"][: -arm["s"]], d["p"], d["y"][: -arm["t"]]))
            assert a["positions"] == list(range(r["pos"], r["pos"] + arm["s"]))
            assert len(a["y"]) == r["pos"] + arm["s"] and len(t["scores"][name]) == len(d["y"])
            raw = s[k]["scores"][name]
            assert all(len(raw[f]) == arm["s"] for f in ("plain", "same", "shuffled"))
            v = [np.mean(raw[f]) for f in ("plain", "same", "shuffled")]
            v.append(np.mean(t["scores"][name][-arm["t"] :]))
            assert np.isfinite(v).all() and max(v) < 1e-5
            arm["logp"] = list(map(float, v))
        assert contexts[0] == contexts[1]
    return records


def differences(r):
    out = []
    for side in r["arms"]:
        s, b, u, t = side["logp"]
        out.append(methods(t - s, b - s, u - s, side["fmt"]))
    return {k: float(out[1][k] - out[0][k]) for k in out[0]}


def coverage(rows):
    out = {"n": len(rows)}
    for col in ["different", "verified"]:
        out[col] = [
            sum(any(lo <= j < hi for j in r[col]) for r in rows) for lo, hi in [(0, 8), (8, 16), (0, 16)]
        ]
    return out


def summarize(records):
    stats = {}
    for label in ["error", "style"]:
        group = [r for r in records if r["label"] == label and r["origin"] == "resample"]
        stats[label + "_coverage"] = {
            k: coverage([r for r in group if k == "all" or r["key"] == k]) for k in (*ORDER, "all")
        }
    scored = [r for r in records if r["aligned"]]
    math = [r for r in scored if r["label"] == "error"]
    style = [r for r in scored if r["label"] == "style"]
    for name, rows in [
        ("error", math),
        ("standard", [r for r in math if min(r["verified"]) < 8]),
        ("calculation", [r for r in math if r["kind"] == "calculation"]),
        ("style", style),
    ]:
        scores = [differences(r) for r in rows]
        res = {"n": len(rows), "questions": len({r["q"] for r in rows})}
        for key in scores[0]:
            d = np.array([s[key] for s in scores])
            byq = defaultdict(list)
            for x, r in zip(d, rows, strict=True):
                byq[r["q"]].append(abs(x) if name == "style" else float(x > TIE) + 0.5 * (abs(x) <= TIE))
            res[key] = dict(
                positive=int((d > TIE).sum()),
                equal=int((abs(d) <= TIE).sum()),
                abs_mean=float(abs(d).mean()),
                by_question=float(np.mean([np.mean(v) for v in byq.values()])),
            )
        stats[name] = res
    return stats


DESCRIBE = {
    "granite_9": "纳入 (2, 17)",
    "granite_12": "8250 → 8268",
    "granite_19": "822 → 8214",
    "granite_25": "56 → 44",
    "granite_31": "求最大回文数",
    "deepseek_0": "顶点 3 → 6",
    "deepseek_5": "算式 6 → 4",
    "deepseek_8": "顶点 9 → 6",
    "deepseek_9": "39 → 40",
    "deepseek_13": "44 → 40",
    "deepseek_14": "4912 → 5012",
    "olmo_0": "29917 → 30017",
    "olmo_14": "四棱锥 (1)",
    "olmo_16": "四棱锥 (2)",
    "olmo_18": "四棱锥 (3)",
    "olmo_20": "52 → 16",
    "olmo_21": "等比数列",
    "qwen_2": "按集合求和",
    "granite_30": "段落换行",
    "granite_s1": "集合前空格",
    "granite_s2": "等号前空格",
    "granite_s3": "标题空格",
    "qwen_13": "强调位置",
    "qwen_s1": "短语加粗",
    "qwen_s2": "题名加粗",
}


def draw(records, stats):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle

    navy, muted = "#122D45", "#435F78"
    plt.rcParams.update(
        {"font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"], "text.color": navy, "pdf.fonttype": 42}
    )
    fig = plt.figure(figsize=(17.5, 10))
    fig.text(0.032, 0.935, "V7.7    从真实前缀续写，两位教师会偏向哪一边？", fontsize=22, weight="bold")
    fig.text(
        0.033,
        0.885,
        "每行一个分叉，只比较首个对齐跨度    /    题号从 0 起    /    星号表示仅在未截断的采样中找到合格替代    /    单位 nat",
        fontsize=12,
        color=muted,
    )
    for name, left, title in [
        ("error", 0.032, "A   数学修正    正确分支 − 原错误分支"),
        ("style", 0.526, "B   局部等价写法    两个分支的绝对分差"),
    ]:
        rows = [r for r in records if r["label"] == name and r["aligned"]]
        n = len(rows)
        is_math = name == "error"
        fig.text(left, 0.819, title, fontsize=15.5, weight="bold")
        fig.text(
            left,
            0.781,
            "绿色表示更支持修正，橙色表示更支持原错误"
            if is_math
            else "数值越接近零，两种写法受干预的差别越小",
            size=11.5,
            color=muted,
        )
        ax = fig.add_axes([left, 0.755 - (n + 2) * 0.033, 0.45, (n + 2) * 0.033])
        ax.set(xlim=(-3.65, 6), ylim=(n + 1, -1))
        ax.axis("off")
        ax.text(-3.58, -0.52, "学生  /  题号", va="center", color=muted, fontsize=10)
        ax.text(-1.78, -0.52, "局部改动", va="center", color=muted, fontsize=10)
        for j, lab in enumerate(["外部 a", "同题 b", "错配 u", "文本", "同题 wa", "错配 wa"]):
            ax.text(j + 0.5, -0.52, lab, ha="center", va="center", color=muted, fontsize=10)
        for i, r in enumerate(rows):
            marker = " *" if r["origin"] == "resample" and min(r["verified"]) >= 8 else ""
            k = {"granite": "Granite", "deepseek": "DeepSeek", "olmo": "Olmo", "qwen": "Qwen"}[r["key"]]
            ax.text(-3.58, i + 0.5, f"{k}  /  {r['q']}{marker}", size=10.2, va="center")
            ax.text(-1.78, i + 0.5, DESCRIBE[r["name"]], size=10.2, va="center")
            delta = differences(r)
            for j, arm in enumerate(ARMS):
                value = delta[arm] if is_math else abs(delta[arm])
                color = ("#13826D" if value > 0 else "#DC5726") if is_math else "#276AB0"
                alpha = 0.055 + 0.88 * min(1, np.arcsinh(abs(value)) / np.arcsinh(8))
                ax.add_patch(
                    Rectangle((j, i), 0.995, 0.982, facecolor=color, alpha=alpha, edgecolor="none")
                )
                txt = f"{value:+.2f}" if is_math else f"{value:.2f}"
                if is_math and abs(value) <= TIE:
                    txt = "平"
                ax.text(
                    j + 0.5,
                    i + 0.5,
                    txt,
                    va="center",
                    ha="center",
                    size=10.5,
                    color="white" if alpha > 0.63 else navy,
                )
        ax.axhline(n, color="#A1AFBB", lw=1)
        ax.text(
            -3.58,
            n + 0.49,
            f"排对数量  /  {n}" if is_math else f"{n} 对的平均绝对分差",
            va="center",
            size=11,
            weight="bold",
        )
        for j, arm in enumerate(ARMS):
            v = stats[name][arm]
            txt = str(v["positive"]) if is_math else f"{v['abs_mean']:.2f}"
            ax.text(j + 0.5, n + 0.49, txt, ha="center", va="center", size=11, weight="bold")
    fig.text(0.529, 0.382, "怎样读这 25 行", size=14, weight="bold")
    for i, t in enumerate(
        [
            "51 处中间错误各采两组短续写，原设置下 12 处得到局部正确替代，",
            "放开截断、温度为 1 时有 17 处。合并后 18 处，覆盖 12 题。",
            "每处取第一条合格续写，原设置优先。其余 33 处没有纳入排序。",
            "右侧 2 对来自短续写，5 对来自原始同题回答。只验证局部等价。",
            "文本列对排版标记固定乘 0.2。两列加权分别用同题或错配参考恢复幅度。",
            "分数比较只反映局部偏好，无法据此推断整题正确率或训练效果。",
        ]
    ):
        fig.text(0.529, 0.337 - i * 0.041, t, color=muted, size=11.2)
    fig.text(
        0.033,
        0.036,
        "以续写内容判定局部正误。首个动作可能只是词首或加粗标记。绝对分差不超过 0.00001 记平，不计入排对数。同题多行并非独立证据。",
        size=11.2,
        color=muted,
    )
    for ext in ("png", "pdf"):
        fig.savefig(
            OUT / f"{STEM}.{ext}", dpi=200, metadata={"CreationDate": None} if ext == "pdf" else None
        )
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from-json", action="store_true")
    args = p.parse_args()
    path = OUT / (STEM + ".json")
    records = read(path)["records"] if args.from_json else extract()
    stats = summarize(records)
    audit = dict(logp_order=["plain", "same", "shuffled", "teacher"], records=records, stats=stats)
    if args.from_json:
        assert read(path) == audit
    else:
        path.write_text(json.dumps(audit, allow_nan=False) + "\n")
    for k in ("error", "standard", "calculation", "style"):
        print(k, stats[k])
    draw(records, stats)


if __name__ == "__main__":
    main()
