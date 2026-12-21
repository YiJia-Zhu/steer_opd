"""Refresh only the marked experiment tables. Run with --write to publish."""
import argparse
from pathlib import Path

from v78_report import BASE, BASELINES, acceptance, read, sha


DOCS = Path(__file__).resolve().parents[2]/"docs"
NAMES = {"granite": "Granite", "qwen": "Qwen", "deepseek": "DeepSeek", "olmo": "Olmo"}
REQUIRED = frozenset(("granite", "qwen", "deepseek"))
SCOPE = ("当前验收要求 Granite、Qwen、DeepSeek 在同一方案下均超过各自的 vanilla OPD，"
         "且比各自 Step 0 至少高 2 个百分点。Olmo 仅保留历史对照，不计入验收。")


def passing_recipes(passed):
    return [arm for arm, keys in passed.items() if REQUIRED.issubset(keys)]


PANELS = {
    "7.7": {"u77_h8": "统一原式", "u77_root": "按长度平方根缩放", "u77_residual": "扣跨题均值",
            "u77_hint": "仅教师读参考", "u77_examples": "教师读异题学生示例", "u77_med8": "统一 Med 8K"},
    "7.8": {"u78_g": "同分母 G", "u78_d": "分段 G+d", "u78_shared": "共享候选 KL",
            "u78_js": "共享候选 JS", "u78_prior": "按候选质量混合 JS", "u78_half": "标准 JS 系数减半",
            "u78_token": "按有效 token 求组内均值", "u78_valid": "半强度 JS 按可判回答求均值",
            "u78_fisher": "半强度 JS 按题内 Fisher 迹缩放结果项", "u78_pure": "仅半强度 JS",
            "u78_full": "半强度 JS 覆盖全部正文", "u78_skew": "偏斜 JS 加结果项",
            "u78_cold": "师生候选温度 0.7 加结果项", "u78_both": "候选降温加 JS 结果项",
            "u78_loo": "候选降温加留一基线"},
}


def job(folder, kind):
    path = folder/(kind+".json")
    if not path.is_file():
        return ""
    code = str(read(path)["job"])
    display = "H200" if code.startswith("v77-") else code
    if (folder/"reuse.json").is_file() and kind in ("update1", "pilot", "second"):
        return display+"（复用）"
    return display


def checked(folder, kind):
    grades = read(folder/(kind+"_grades.json"))
    if grades["source"] != sha(folder/(kind+".json")):
        raise ValueError(f"Grades refer to a different output in {folder}")
    rows = grades["rows"]
    if len(rows) != (128 if kind == "pilot" else 620):
        raise ValueError(f"Incomplete batch in {folder}")
    if kind == "pilot":
        n = sum(r["correct"] for r in rows)
        assert n == grades["stats"]["correct"]
        return f"{n}/128"
    m, a = (sum(r["correct"] for r in part) for part in (rows[:500], rows[500:]))
    b = 6*m+25*a
    assert b == grades["stats"]["correct_suite"]["numerator"]
    return m, a, b


def replace(doc, start, end, lines):
    text = doc.read_text()
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"Missing or duplicated table markers in {doc}")
    i = text.index(start)+len(start)
    j = text.index(end, i)
    return text[:i]+"\n"+"\n".join(lines)+"\n"+text[j:]


def table_row(cells):
    return "| "+" | ".join(cells)+" |"


def comparison():
    """Show joint recipes separately from per-student historical maxima."""
    recipes = {"u78_half": "半强度 JS 加结果项", "u78_pure": "纯 JS", "u78_full": "全正文 JS 加结果项"}
    if any((BASE/k/"u78_skew/update1.json").exists() for k in NAMES):
        recipes["u78_skew"] = "偏斜 JS 加结果项"
    if any((BASE/k/"u78_cold/update1.json").exists() for k in NAMES):
        recipes["u78_cold"] = "师生候选温度 0.7 加结果项"
    if any((BASE/k/"u78_both/update1.json").exists() for k in NAMES):
        recipes["u78_both"] = "候选降温加 JS 结果项"
    if any((BASE/k/"u78_loo/update1.json").exists() for k in NAMES):
        recipes["u78_loo"] = "候选降温加留一基线"
    earlier = {"pcgrad": "单向投影", "med_sum": "Med 相加", "exp_both": "Exp 投影后限幅",
               "u77_h8": "统一原式 8K", "u77_med8": "统一 Med 8K"}
    rows = ["# 跨家族 OPD 两步对比", "",
            "综合分为 MATH-500 和 AIME 2025 准确率的等权平均。括号内依次为相对 Step 0 和 vanilla OPD 的变化，单位为百分点。"
            "使用原始计数算差，粗体表示同一学生同时达到两项要求。"+SCOPE, "",
            table_row(["学生", "Step 0", "vanilla OPD", "最低综合分",
                       *(f"{name} `{arm}`" for arm, name in recipes.items())]),
            "|---|"+"---:|"*(3+len(recipes))]
    history, details, old = [], [], []
    counts = {a: [0, 0] for a in recipes}
    for k, display in NAMES.items():
        base = BASE/k
        start, vanilla = BASELINES[k]
        goal = acceptance(0, start, vanilla)["goal"]

        def show(b):
            v = f"{b/60:.2f}%"
            if b >= goal:
                v = f"**{v}**"
            return f"{v}（{(b-start)/60:+.2f} / {(b-vanilla)/60:+.2f}）"

        if k not in REQUIRED:
            display += "（对照）"
        line = [display, f"{start/60:.2f}%", f"{vanilla/60:.2f}%", f"{goal/60:.2f}%" if k in REQUIRED else "—"]
        for arm in recipes:
            d = base/arm
            if (d/"acceptance.json").exists():
                m, a, b = checked(d, "eval")
                line.append(show(b))
                if k in REQUIRED:
                    counts[arm][0] += int(b >= goal)
                    counts[arm][1] += 1
            elif (d/"update1.json").exists():
                line.append("待两步判分")
            else:
                line.append("未出首步" if k in REQUIRED else "—")
        rows.append(table_row(line))
        inputs = sha(base/"eval.json")
        scores = {}
        for path in base.glob("*/eval_grades.json"):
            grades = read(path)
            name = path.parent.name
            if grades["inputs"] != inputs or len(grades["rows"]) != 620:
                continue
            if name not in ("initial", "vanilla") and not (path.parent/"update2.json").is_file():
                continue
            if name.startswith(("u77_", "u78_")) and not (path.parent/"acceptance.json").is_file():
                continue
            scores[name] = grades["stats"]["correct_suite"]["numerator"]
        best = max((name for name in scores if name != "initial"), key=lambda name: (scores[name], name))
        m, a, b = checked(base/best, "eval")
        history.append(table_row([display, best, str(m), str(a), show(b), f"{(b-goal)/60:+.2f}" if k in REQUIRED else "—"]))
        prior = line[:3]
        for arm in earlier:
            if arm in scores:
                m, a, b = checked(base/arm, "eval")
                prior.append(show(b))
            elif (base/arm/"pilot_grades.json").exists():
                prior.append("仅一步 "+checked(base/arm, "pilot"))
            else:
                prior.append("—")
        old.append(table_row(prior))
        for arm, label in {"initial": "Step 0", "vanilla": "vanilla OPD", **recipes, **earlier}.items():
            if arm not in scores:
                continue
            s = read(base/arm/"eval_grades.json")["stats"]
            r = s["correct_suite"]
            assert 6*r["math"]+25*r["aime"] == scores[arm]
            details.append(table_row([display, f"[{label}](../{(base/arm).relative_to(DOCS.parent)}/)",
                                      str(r["math"]), str(r["aime"]), f"{scores[arm]/60:.2f}%",
                                      f"{s['strict_suite']['numerator']/60:.2f}%", str(s["stops"]["stop"]),
                                      str(round(s["length"]))]))
    rows.extend(["", "必测三人中，已通过人数 / 已完成两步人数为"+"，".join(
        f"{recipes[a]} {n}/{d}" for a, (n, d) in counts.items())+"。"
        "只有 3/3 才算方案通过。", "",
        "半强度 JS 和纯 JS 在前 8192 个动作内的共享字节起点做条件蒸馏。纯 JS 去掉整条回答的奖励。"
        "全正文方案保留结果项，将教师监督延至全部可判正文。这些 JS 方案均排除原生 EOS，不加 Med 或参数梯度投影。"
        + ("偏斜 JS 沿用 8K 和结果项，把教师混合系数由 .5 提至 .9，匹配相等分布附近的曲率。" if "u78_skew" in recipes else "")
        + ("温度组只对师生候选分布使用 0.7，半强度 JS 乘以温度抵消求导的倒数因子。" if "u78_cold" in recipes else "")
        + ("JS 结果组沿用候选降温，只把结果交叉熵换成实采词与原生分布的归一化 JS。" if "u78_both" in recipes else "")
        + ("留一组沿用候选降温与全长交叉熵，结果基线改为其余三条平均奖励，等价于原结果权重乘 4/3。" if "u78_loo" in recipes else ""), "",
        "## V7.7 投影、Med 和前 8K", "",
        table_row(["学生", "Step 0", "vanilla OPD", *earlier.values()]),
        "|---|"+"---:|"*(2+len(earlier)), *old, "",
        "vanilla 和前三项旧实验全长计 OPD。前三项分开处理正错答，仅作历史对照。单向投影组使用 a−b，"
        "Qwen 两步均未触发投影。Med 相加组取 median(0,a,b)，没有投影。Exp 组启用投影和限幅。"
        "统一原式只在前 8192 个动作的正文叠加 OPD，保留全长结果项，不含投影或 Med。"
        "统一 Med 8K 只将原式中有界函数的输入换成 median(0,a,b)，所有可判回答共用同一公式和独立参考，不加投影。生成上限均为 16K。"
        "未做三者联合训练。横线表示无该组训练分数。"
        "详见 [V7.7 第 30.66 节](改进V7.7-换学生实验复盘与无SFT梯度融合方案.md#3066-投影med-和前-8k-在实际训练中的组合)。", "",
        "## 分项和生成成本", "",
        "| 学生 | 方案 | MATH / 500 | AIME / 120 | 综合分 | 严格分 | 正常 / 620 | 平均 token |",
        "|---|---|---:|---:|---:|---:|---:|---:|", *details, "",
        "## 逐学生历史最高训练分", "",
        "覆盖 v77 目录已完成的同输入两步实验，含早期分流和门控对照。各行来自不同实验，仅作历史参照。"
        "同一套题反复比较存在选择偏差，不能用逐行最高分证明单一方案达标。", "",
        "| 学生 | 实验 | MATH / 500 | AIME / 120 | 综合分与两项变化 | 超过门槛 pp |",
        "|---|---|---:|---:|---:|---:|", *history, "",
        "每题 MATH 采一次，AIME 每题采四次。主判分沿用历史协议，严格分另要求正常结束与严格末框。"
        "若两项答对数为 M 和 A，综合百分数为 (6M+25A)/60。按整数分子至少达到起点加 120，且严格高于 vanilla。"
        "一步留出与第二批训练重采不计入表内。设备和配对区间见 V7.8 第 9 节。", ""])
    return "\n".join(rows)


def build():
    outputs, index, passed = {}, [], {}
    for k, (b0, bv) in BASELINES.items():
        for ref, score in (("initial", b0), ("vanilla", bv)):
            actual = read(BASE/k/ref/"eval_grades.json")["stats"]["correct_suite"]["numerator"]
            if actual != score:
                raise ValueError(f"Changed baseline {k} {ref}")
    for version, panel in PANELS.items():
        path, = DOCS.glob("改进V"+version+"-*md")
        title = path.read_text().split("<!-- quick-summary-start -->\n", 1)[1].splitlines()[0]
        headers = ["学生", "起点", "vanilla", "门槛分子", *(f"{name} `{arm}`" for arm, name in panel.items())]
        lines = [title, "", SCOPE, "", table_row(headers), "|---|---:|---:|---:|"+"---|"*len(panel)]
        for k, display in NAMES.items():
            b0, bv = BASELINES[k]
            goal = acceptance(0, b0, bv)["goal"]
            cells = [display if k in REQUIRED else display+"（对照）", f"{b0/60:.2f}%", f"{bv/60:.2f}%",
                     str(goal) if k in REQUIRED else "—"]
            for arm in panel:
                folder = BASE/k/arm
                pilot = checked(folder, "pilot") if (folder/"pilot_grades.json").exists() else ""
                full = ""
                if (folder/"acceptance.json").exists():
                    m, a, b = checked(folder, "eval")
                    result = acceptance(b, b0, bv)
                    if not pilot or result != read(folder/"acceptance.json"):
                        raise ValueError(f"Review incomplete or invalid result in {folder}")
                    full = f"{m}、{a}，{b/60:.2f}%"
                    status = "（过线）" if result["passed"] else f"（差 {goal-b}）"
                    cells.append(full+status if k in REQUIRED else full)
                    if result["passed"]:
                        passed.setdefault(arm, set()).add(k)
                elif pilot:
                    cells.append(("复用一步 " if (folder/"reuse.json").is_file() else "一步 ")+pilot)
                elif job(folder, "update1"):
                    cells.append("已更新，待判分")
                else:
                    cells.append("未扩组" if k in ("deepseek", "olmo") else "未出首步")
                if job(folder, "update1"):
                    directory = f"[{arm}](../{folder.relative_to(DOCS.parent)}/)"
                    index.append(table_row([k, directory, job(folder, "update1"), job(folder, "pilot"), pilot,
                                            job(folder, "second"), job(folder, "update2"), job(folder, "eval"), full]))
            lines.append(table_row(cells))
        outputs[path] = replace(path, "<!-- quick-summary-start -->", "<!-- quick-summary-end -->", lines)
    doc = DOCS/"实验数据.md"
    head, tail = "<!-- v78-record-start -->", "<!-- v78-record-end -->"
    old = doc.read_text().split(head+"\n", 1)[1].split("\n"+tail, 1)[0].splitlines()
    first = next(i for i, line in enumerate(old) if line.startswith("|---|"))+1
    last = next(i for i in range(first, len(old)) if not old[i].startswith("|"))
    outputs[doc] = replace(doc, head, tail, old[:first]+sorted(index)+old[last:])
    outputs[DOCS/"跨家族OPD两步对比.md"] = comparison()
    return outputs, passing_recipes(passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    opts = parser.parse_args()
    results, winners = build()
    for path, result in results.items():
        if not path.exists() or result != path.read_text():
            if opts.write:
                path.write_text(result)
            print("updated" if opts.write else "would update", path.name)
    print("Passing Granite, Qwen and DeepSeek", winners)
