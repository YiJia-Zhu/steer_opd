"""Build a self-contained, filterable case review with explicit verdicts and sources."""

from html import escape
import json
from hashlib import sha256
from collections import Counter
from fork_cases import OUT
from fork_summary import load


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def render(r, items, metrics=None):
    def label(row):
        if row["correct"]:
            return "答对"
        return {"length": "长度截止", "repetition": "重复停止", "stop": "答错"}[
            row["finish"]
        ]

    index = r["index"]
    arms = ["wrong", "good"]
    table = {(x["seed"], x["arm"]): x for x in items}
    assert len(table) == len(items) == 8
    a, b = [sum(x["correct"] for x in items if x["arm"] == arm) for arm in arms]
    category = "AIME" if metrics is None else ("主样本" if r["primary"] else "后续错误")
    tags = [category]
    if metrics:
        if metrics["weight"] > 0:
            tags.append("门控开启")
        if not r["sensitive"] and r["primary"]:
            tags.append("低歧义")
        if r["primary"] and metrics["raw_first"] > 0 >= metrics["s24_first"]:
            tags.append("教师选修正、学生选原文")
    if b > a:
        tags.append("答对增加")
    if b < a:
        tags.append("答对减少")
    body = f"""<details data-filter="{" ".join(tags)}"><summary>
    <b>{category}　{index} · seed {r["seed"]}</b>
    <span>{escape(r["reason"])}</span>
    <strong class="{"pos" if b > a else "neg" if a > b else ""}">{a}/4 → {b}/4</strong></summary>
    <main><h3>题目</h3><pre>{escape(r["question"])}</pre>
    <details class="context"><summary>查看共同上文</summary><pre>{escape(r["prefix"])}</pre></details>
    <div class="pair"><article><h3>原片段</h3><pre>{escape(r["wrong"])}</pre></article>
    <article><h3>局部修正</h3><pre>{escape(r["good"])}</pre></article></div>"""
    if metrics:
        body += f"""<p>教师在第 {metrics["t_pos"] + 1} 个预测位置分叉，估计旋转 {metrics["degrees"]:.3f}°。原教师与学生的分词可能不同。</p>
        <section><table><tr><th>修正减原文 · nat</th><th>原教师</th><th>引导教师</th><th>V16</th><th>S16</th><th>V24</th><th>S24</th></tr>"""
        for k, lbl in [
            ("first", "首个不同 token"),
            ("span", "完整片段"),
            ("choice", "交换顺序后平均"),
            ("robust", "两顺序中的较小值"),
        ]:
            body += f"<tr><th>{lbl}</th>"
            for name in ["raw", "full", "v16", "s16", "v24", "s24"]:
                v = metrics[name + "_" + k]
                body += f'<td class="{"pos" if v > 0 else "neg"}">{v:+.3f}</td>'
            body += "</tr>"
        body += "</table></section>"
    body += f"<h3>Step 24 SphVMF 续写　·　标准答案 {escape(str(items[0]['gold']))}</h3><section><table><tr><th>种子</th><th>原片段后续写</th><th>修正后续写</th></tr>"
    for seed in range(101, 105):
        body += f"<tr><th>{seed}</th>"
        for arm in arms:
            x = table[seed, arm]
            text = escape(str(x["answer"] or "")[:80]) if x["finish"] == "stop" else ""
            body += f'<td class="{"pos" if x["correct"] else ""}">{label(x)} {text} · {x["length"]} tokens</td>'
        body += "</tr>"
    return body + "</table></section></main></details>"


def main():
    content = []
    for prefix, rows in [("", load()), ("aime_", None)]:
        cases = read(prefix + "cases")
        result = read(prefix + "grades")
        assert (
            result["binding"]
            == sha256((OUT / (prefix + "cases.json")).read_bytes()).hexdigest()
        )
        for j, r in enumerate(cases):
            items = [x for x in result["rows"] if x["j"] == j]
            content.append(render(r, items, rows[j] if rows else None))
            if not rows:
                print(
                    r["index"],
                    r["seed"],
                    Counter((x["arm"], x["finish"], x["correct"]) for x in items),
                )
    page = (
        """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>逐题复核 · SphVMF Step 24</title>
<style>
*{box-sizing:border-box}body{background:#f2f5f6;color:#17324b;margin:30px auto;padding:0 18px;max-width:1080px;font:16px/1.65 system-ui,sans-serif}
h1{font-size:26px}h3{font-size:15px;margin-bottom:6px}header{font:bold 13px monospace;color:#007972;letter-spacing:2px}small{color:#46607b}
nav{display:flex;gap:8px;margin:22px 0;flex-wrap:wrap}
button{font:inherit;font-size:14px;background:white;border:1px solid #cddae3;padding:5px 11px;border-radius:6px;color:inherit;cursor:pointer}
button[aria-pressed=true]{background:#12364d;color:white}
details{background:white;margin:8px 0;border-radius:9px;border:1px solid #e0e7ed}
summary{padding:12px;cursor:pointer;display:grid;grid-template-columns:220px 1fr 100px;gap:8px;align-items:center}
summary:hover{background:#eaf2f3}summary b:before{content:"＋ ";color:#007972}details[open]>summary b:before{content:"− "}
strong{text-align:right}main{padding:0 20px 20px}pre{font:14px/1.6 monospace;white-space:pre-wrap;overflow-wrap:anywhere;margin:8px 0}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}.pair article{padding:0 14px 8px;border-radius:8px;background:#fcf3e9}.pair article+article{background:#e8f6f3}
.context summary{display:block;color:#006961}.context pre{padding:10px}.pos{color:#00756a}.neg{color:#ad4a19}
section{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:6px 12px;text-align:right;border-bottom:1px solid #dae3e8;white-space:nowrap}th:first-child{text-align:left}th{color:#46607b}
@media(max-width:720px){summary,.pair{grid-template-columns:1fr}strong{text-align:left}}
</style><header>STEER OPD　 /　 SPHVMF　 /　 STEP 24</header>
<h1>改动一步，最终答案会变吗？</h1>
<p>师生选择按首个不同 token 的相对分数判断。每行右侧为保留原片段与局部修正后，分别续写四次的答对数。点开查看题目、原文、打分和各次答案。<br>
<small>主样本为 28 道 DAPO 配对题。后续错误与主样本重复，AIME 为另选的失败案例。V 表示 vanilla 学生，S 表示 SphVMF 学生。分差为正表示偏好修正。显式选择使用 A/B 标签。所有续写均用 SphVMF Step 24，回答上限 8,192 token。</small></p>
<nav></nav><div id="results">"""
        + "".join(content)
        + """</div><script>
const items=[...document.querySelectorAll('#results>details')];
for(const tag of ['全部','主样本','教师选修正、学生选原文','低歧义','门控开启','后续错误','AIME','答对增加','答对减少']){
 const b=document.createElement('button'), matches=x=>tag==='全部'||x.dataset.filter.split(' ').includes(tag);
 b.textContent=tag+' '+items.filter(matches).length;b.setAttribute('aria-pressed',tag==='全部');
 b.onclick=()=>{for(const x of items)x.hidden=!matches(x);for(const el of document.querySelectorAll('button'))el.setAttribute('aria-pressed',el===b)};
 document.querySelector('nav').appendChild(b)
}</script></html>"""
    )
    (OUT / "review.html").write_text(page)


if __name__ == "__main__":
    main()
