#!/usr/bin/env python3
"""Bidirectional privacy translation & debugging CLI (private main repository only).

Subcommands:
  config-to-runner    Convert a main-repo OPD JSON config -> runner JSON config (+ launch cmd)
  config-from-runner  Convert a runner JSON config -> readable main-repo JSON config
  text-from-runner    Reverse-translate runner logs, tracebacks, events.jsonl, or JSON -> main names
  dir-from-runner     Mirror a pulled runner output directory into a readable main-repo view + summary MD
  lookup              Bidirectional search across all mapping tables
  gen-doc             Generate docs/runner_privacy_mapping.md directly from mapping.py
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_runner import SAFE_ATTR_FLAGS, translate_config_dict_to_runner  # noqa: E402
from mapping import (  # noqa: E402
    CAL_KEY_MAP,
    CLI_FLAG_MAP,
    ENV_VAR_MAP,
    EVENT_MAP,
    EXTRA_DIR_MAP,
    LOSS_MAP,
    METHOD_MAP,
    MINIMAL_FILE_MAP,
    MODULE_MAP,
    OPERATOR_MAP,
    OUTPUT_PATH_MAP,
    PLUGIN_MAP,
    SCHEDULE_MAP,
    SCHEMA_STRING_MAP,
    SYMBOL_MAP,
    TOP_CONFIG_KEY_MAP,
    VARIANT_MAP,
    validate_bijections,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = ROOT / ".runtime/privacy_job_registry.json"


def _invert(d: dict[str, str]) -> dict[str, str]:
    return {v: k for k, v in d.items()}


REV_FILE_MAP = _invert(MINIMAL_FILE_MAP)
REV_EXTRA_DIR_MAP = _invert(EXTRA_DIR_MAP)
REV_MODULE_MAP = _invert(MODULE_MAP)
REV_PLUGIN_MAP = _invert(PLUGIN_MAP)
REV_OPERATOR_MAP = _invert(OPERATOR_MAP)
REV_METHOD_MAP = _invert(METHOD_MAP)
REV_SCHEDULE_MAP = _invert(SCHEDULE_MAP)
REV_LOSS_MAP = _invert(LOSS_MAP)
REV_VARIANT_MAP = _invert(VARIANT_MAP)
REV_SYMBOL_MAP = _invert(SYMBOL_MAP)
REV_ATTR_MAP = _invert(SAFE_ATTR_FLAGS)
REV_TOP_CONFIG_KEY_MAP = _invert(TOP_CONFIG_KEY_MAP)
REV_CAL_KEY_MAP = _invert(CAL_KEY_MAP)
REV_CLI_FLAG_MAP = _invert(CLI_FLAG_MAP)
REV_ENV_VAR_MAP = _invert(ENV_VAR_MAP)
REV_OUTPUT_PATH_MAP = _invert(OUTPUT_PATH_MAP)
REV_SCHEMA_STRING_MAP = _invert(SCHEMA_STRING_MAP)
REV_EVENT_MAP = _invert(EVENT_MAP)


def load_registry(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_registry(path: Path, data: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def translate_config_dict_from_runner(cfg: dict, *, registry: dict[str, dict] | None = None) -> dict:
    """Reverse-translate a runner JSON config back into readable main-repo JSON."""
    reg = registry or {}
    out: dict = {}
    for k, v in cfg.items():
        mk = REV_TOP_CONFIG_KEY_MAP.get(k, k)
        if k == "method" and v in REV_METHOD_MAP:
            out[mk] = REV_METHOD_MAP[v]
        elif k == "schedule" and v in REV_SCHEDULE_MAP:
            out[mk] = REV_SCHEDULE_MAP[v]
        elif k == "run_name" and isinstance(v, str) and v in reg:
            out[mk] = reg[v].get("main_run_name", v)
        elif k == "training" and isinstance(v, dict):
            tr = dict(v)
            if tr.get("loss") in REV_LOSS_MAP:
                tr["loss"] = REV_LOSS_MAP[tr["loss"]]
            if "mask_tail_rep" in tr:
                tr["mask_repetitive_suffix"] = tr.pop("mask_tail_rep")
            if SYMBOL_MAP["v7_pool"] in tr:
                rule = tr.pop(SYMBOL_MAP["v7_pool"])
                tr["v7_pool"] = REV_SYMBOL_MAP.get(rule, rule)
            if SYMBOL_MAP["solution_manifest"] in tr:
                tr["solution_manifest"] = tr.pop(SYMBOL_MAP["solution_manifest"])
            out[mk] = tr
        elif k == "cal" and isinstance(v, dict):
            st: dict = {}
            for sk, sv in v.items():
                msk = REV_CAL_KEY_MAP.get(sk, sk)
                if msk in ("operator", "term_operator") and sv in REV_OPERATOR_MAP:
                    st[msk] = REV_OPERATOR_MAP[sv]
                elif msk == "contrastive_student_mode":
                    st[msk] = REV_SYMBOL_MAP.get(sv, sv)
                elif msk == "variant" and sv in REV_VARIANT_MAP:
                    st[msk] = REV_VARIANT_MAP[sv]
                else:
                    st[msk] = sv
            out[mk] = st
        elif k == "tokenizer_paths" and isinstance(v, dict):
            tp = dict(v)
            for tk, tv in list(tp.items()):
                if isinstance(tv, str):
                    for r_dir, m_dir in REV_EXTRA_DIR_MAP.items():
                        tv = tv.replace(r_dir, m_dir)
                    tp[tk] = tv
            out[mk] = tp
        else:
            out[mk] = v
    return out


def _build_reverse_text_rules(registry: dict[str, dict] | None = None) -> tuple[list[tuple[str, str]], list[tuple[re.Pattern[str], str]]]:
    """Return (literal_rules, word_boundary_rules) ordered longest-first for reverse text translation."""
    # Exact substring rules (paths, dotted modules, CLI flags, schemas, long unique tokens)
    literal: dict[str, str] = {}
    literal.update(REV_FILE_MAP)
    literal.update(REV_EXTRA_DIR_MAP)
    literal.update(REV_MODULE_MAP)
    literal.update(REV_OUTPUT_PATH_MAP)
    literal.update(REV_SCHEMA_STRING_MAP)
    literal.update(REV_ENV_VAR_MAP)
    literal.update({f"--{r}": f"--{m}" for r, m in REV_CLI_FLAG_MAP.items()})
    literal.update(REV_PLUGIN_MAP)
    # Also handle runner runtime build paths like .runtime/fast_rt/<hash>/src/rt_core/...
    literal["src/rt_core/engine/batch_cal.py"] = "runtime/training/dynamic_sv.py"
    literal["src/rt_core/engine/linear_bwd.py"] = "runtime/training/actor_linear_backward.py"
    literal["src/rt_core/engine/"] = "src/steer_opd/training/"
    literal["src/rt_core/"] = "src/steer_opd/"
    if registry:
        for job_id, info in registry.items():
            if isinstance(info, dict) and info.get("main_run_name"):
                literal[job_id] = f"{info['main_run_name']} ({job_id})"

    # Word-boundary identifier/code rules (symbols, events, operators, methods, losses, variants, cal attrs)
    wb_map: dict[str, str] = {}
    wb_map.update(REV_EVENT_MAP)
    wb_map.update(REV_SYMBOL_MAP)
    wb_map.update(REV_ATTR_MAP)
    wb_map.update(REV_LOSS_MAP)
    wb_map.update(REV_OPERATOR_MAP)
    wb_map.update(REV_METHOD_MAP)
    wb_map.update(REV_VARIANT_MAP)
    wb_map.update({r: m for r, m in REV_CAL_KEY_MAP.items() if r.startswith("p_")})
    wb_map.update({
        "cal_aux": "sv_probe",
        "cal_bank_meta": "sv_frozen_bank",
        "cal_anc_meta": "sv_style_anchor",
        "cal_ref_sampling": "sv_reference_sampling",
        "cal_ref_records": "sv_reference_rollouts",
        "cal_local": "sv_student",
        "cal_mode": "sv_mode",
        "cal_proto": "sv_protocol",
        "vec_file_sha256": "sv_bank_sha256",
        "seg_bank_sha256": "eqdepth_disc_sha256",
    })

    lit_sorted = sorted(literal.items(), key=lambda kv: (-len(kv[0]), kv[0]))
    wb_sorted = sorted(wb_map.items(), key=lambda kv: (-len(kv[0]), kv[0]))
    return lit_sorted, wb_sorted


def reverse_translate_text(text: str, *, registry: dict[str, dict] | None = None) -> str:
    """Reverse-translate runner logs, tracebacks, JSON, or events back to main-repo names."""
    lit_rules, wb_rules = _build_reverse_text_rules(registry)
    lit_map = dict(lit_rules)
    lit_pat = re.compile("|".join(re.escape(k) for k, _ in lit_rules))
    out = lit_pat.sub(lambda m: lit_map[m.group(0)], text)
    if wb_rules:
        wb_map = dict(wb_rules)
        wb_pat = re.compile(r"\b(?:" + "|".join(re.escape(k) for k, _ in wb_rules) + r")\b")
        out = wb_pat.sub(lambda m: wb_map[m.group(0)], out)
    return out


def reverse_translate_relpath(rel_posix: str) -> str:
    """Translate a runner output relative file path back to main-repo naming."""
    items = sorted(REV_OUTPUT_PATH_MAP.items(), key=lambda kv: (-len(kv[0]), kv[0]))
    pat = re.compile("|".join(re.escape(k) for k, _ in items))
    out = pat.sub(lambda m: REV_OUTPUT_PATH_MAP[m.group(0)], rel_posix)
    out = re.sub(r"(evaluation/responses/)s_(\d+)", r"\1step_\2", out)
    out = re.sub(r"(evaluation/metrics/)s_(\d+)", r"\1step_\2", out)
    out = re.sub(r"(metadata/aux_roll|metadata/probe_rollouts)/step_", r"metadata/probe_rollouts/step_", out)
    return out


def mirror_runner_dir(src_dir: Path, dst_dir: Path, *, registry: dict[str, dict] | None = None) -> Path:
    """Create a readable main-repo mirror of a pulled runner output directory + READABLE_SUMMARY.md."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Runner output directory not found: {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)

    text_suffixes = {".json", ".jsonl", ".log", ".txt", ".out", ".err", ".yaml", ".yml", ".csv", ".md"}
    eval_metrics: dict[str, dict] = {}
    event_counts: Counter[str] = Counter()
    translated_spec: dict | None = None
    file_links: list[tuple[str, str]] = []

    for path in sorted(src_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(src_dir).as_posix()
        new_rel = reverse_translate_relpath(rel)
        target = dst_dir / new_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        file_links.append((rel, new_rel))

        if path.suffix.lower() in text_suffixes:
            raw = path.read_text(errors="replace")
            converted = reverse_translate_text(raw, registry=registry)
            target.write_text(converted)

            if new_rel == "metadata/plan.json":
                try:
                    translated_spec = json.loads(converted)
                except json.JSONDecodeError:
                    pass
            elif new_rel.startswith("evaluation/metrics/") and new_rel.endswith(".json"):
                try:
                    eval_metrics[Path(new_rel).stem] = json.loads(converted)
                except json.JSONDecodeError:
                    pass
            elif new_rel.endswith("training_events.jsonl") or new_rel.endswith("events.jsonl"):
                for line in converted.splitlines():
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                        ev = rec.get("event") or rec.get("phase") or "unknown"
                        if rec.get("phase") and rec.get("event") == "phase_end":
                            ev = f"phase:{rec['phase']}"
                        event_counts[ev] += 1
                    except json.JSONDecodeError:
                        pass
        else:
            # Large/binary artifacts (checkpoints, tensors, parquet): symlink to avoid duplicating GBs
            if target.exists() or target.is_symlink():
                target.unlink()
            target.symlink_to(path.resolve())

    # Generate concise READABLE_SUMMARY.md
    lines = [
        f"# Readable Runner Output Summary (`{src_dir.name}`)",
        "",
        f"- Source (runner): `{src_dir}`",
        f"- Readable mirror: `{dst_dir}`",
    ]
    if registry and src_dir.name in registry:
        info = registry[src_dir.name]
        lines.append(f"- Original main `run_name`: `{info.get('main_run_name')}`")
        if info.get("main_config"):
            lines.append(f"- Original main config: `{info.get('main_config')}`")
    lines.append("")

    if translated_spec:
        settings = translated_spec.get("settings", {})
        lines.extend([
            "## Plan Overview",
            f"- `run_name`: `{settings.get('run_name')}`",
            f"- `loss`: `{translated_spec.get('training_loss', {}).get('loss_type')}`",
            f"- `operator`: `{settings.get('operator')}`, `alpha`: `{settings.get('alpha')}`, `teacher_layer`: `{settings.get('teacher_layer')}`",
            f"- `total_steps`: `{settings.get('total_steps')}`, `batch_size`: `{settings.get('train_batch_size')}`, `lr`: `{settings.get('learning_rate')}`",
            "",
        ])

    if eval_metrics:
        lines.extend(["## Evaluation Metrics", ""])
        for step_name in sorted(eval_metrics):
            m = eval_metrics[step_name]
            scalar_items = [f"`{k}`={v:.4f}" if isinstance(v, float) else f"`{k}`={v}" for k, v in sorted(m.items()) if isinstance(v, (int, float))]
            lines.append(f"- **{step_name}**: " + (", ".join(scalar_items[:12]) if scalar_items else "(no scalar metrics)"))
        lines.append("")

    if event_counts:
        lines.extend(["## Logged Events / Completed Phases", "", "| Event / Phase | Count |", "| --- | ---: |"])
        for ev, cnt in event_counts.most_common(30):
            lines.append(f"| `{ev}` | {cnt} |")
        lines.append("")

    lines.extend(["## Translated Files", "", "| Runner Path | Main-Readable Path |", "| --- | --- |"])
    for r_p, m_p in file_links[:200]:
        lines.append(f"| `{r_p}` | `{m_p}` |")
    if len(file_links) > 200:
        lines.append(f"| ... | ({len(file_links) - 200} more files) |")

    summary_path = dst_dir / "READABLE_SUMMARY.md"
    summary_path.write_text("\n".join(lines) + "\n")
    return summary_path


def lookup_term(query: str) -> list[tuple[str, str, str]]:
    """Search all mapping tables bidirectionally for exact or substring matches."""
    tables = [
        ("file", MINIMAL_FILE_MAP),
        ("extra_dir", EXTRA_DIR_MAP),
        ("module", MODULE_MAP),
        ("plugin", PLUGIN_MAP),
        ("operator", OPERATOR_MAP),
        ("method", METHOD_MAP),
        ("schedule", SCHEDULE_MAP),
        ("loss", LOSS_MAP),
        ("variant", VARIANT_MAP),
        ("symbol", SYMBOL_MAP),
        ("top_config_key", TOP_CONFIG_KEY_MAP),
        ("cal_key", CAL_KEY_MAP),
        ("cli_flag", CLI_FLAG_MAP),
        ("env_var", ENV_VAR_MAP),
        ("output_path", OUTPUT_PATH_MAP),
        ("schema", SCHEMA_STRING_MAP),
        ("event", EVENT_MAP),
    ]
    q = query.lower()
    exact: list[tuple[str, str, str]] = []
    partial: list[tuple[str, str, str]] = []
    for tname, tbl in tables:
        for k, v in tbl.items():
            if k.lower() == q or v.lower() == q:
                exact.append((tname, k, v))
            elif q in k.lower() or q in v.lower():
                partial.append((tname, k, v))
    return exact + partial


def render_mapping_markdown() -> str:
    """Generate docs/runner_privacy_mapping.md directly from mapping.py."""
    validate_bijections()

    def _table(title: str, mapping: dict[str, str], col1: str = "主仓库 (Main)", col2: str = "Runner 仓库 (Sanitized)") -> list[str]:
        rows = [f"### {title}", "", f"| {col1} | {col2} |", "| --- | --- |"]
        for k, v in mapping.items():
            rows.append(f"| `{k}` | `{v}` |")
        rows.append("")
        return rows

    lines = [
        "# Runner 仓库隐私保护与双向转化手册",
        "",
        "> 本文档由 [`scripts/privacy/translate_runner.py`](../scripts/privacy/translate_runner.py) 直接根据单一真源 [`scripts/privacy/mapping.py`](../scripts/privacy/mapping.py) 自动生成，确保与导出器 100% 同步。",
        "",
        "## 1. 双仓库架构与保护范围",
        "",
        "- **主仓库（`steer_opd`，可见性以 GitHub 实际设置为准）**：保留完整可读代码、文档、论文调研、实验分析脚本与原始配置，**不直接推到不受信任的远端服务器**。",
        "- **Runner 仓库（`steer-opd-runner`，最小脱敏运行包）**：仅包含远端 GPU 执行所需的最小代码闭包（训练、评测、教师生成、后端初始化与检查），不包含任何研究文档、历史实验配置、分析脚本或旧消融模块。",
        "- **保护维度**：",
        "  1. **最小文件集**：仅白名单内的必需脚本与模块（总计 " + str(len(MINIMAL_FILE_MAP)) + " 个核心文件 + tokenizer 元数据）。",
        "  2. **包名 / 目录 / 文件名 / 插件名**：`src/steer_opd/` → `src/rt_core/`，`training/` → `engine/`，插件 `steer-opd-easysteer-plugin` → `rt-core-plugin`，所有脚本、模块、patch 与模板 JSON 均改为中性名称。",
        "  3. **函数 / 算法 / 算子 / 配置键 / CLI 参数 / 环境变量 / 注释与 Docstring**：全部一一映射为无研究语义代号，并自动剥离注释、docstring 与 `argparse help` 说明（同时**保持 Python 文件逐行行号完全一致**，方便报错行号直接定位主仓源码）。",
        "  4. **输出保存目录、文件名与日志事件**：远端运行输出统一落盘到 `outputs/runs/<job_id>/`（不再出现 `step_4_train/ablation/T_Qwen.../OpenThoughts3...`），元数据/诊断/评测/日志事件均改为中性文件名与事件码。",
        "",
        "## 2. 常用工作流与转化命令",
        "",
        "### 2.1 主仓实验配置 → Runner 脱敏配置",
        "",
        "```bash",
        "# 将主仓某个实验 JSON 转为 runner 可直接运行的脱敏配置，并自动记录 job_id 映射",
        "python3 scripts/privacy/translate_runner.py config-to-runner \\",
        "    configs/opd/dapo_spherical_vmf_axis_step24_lr1e6_l35_a020_pref512_full_maskrep.json \\",
        "    -o .runtime/tmp/job_exp01.json --job-id job_exp01",
        "```",
        "",
        "将生成的 JSON 上传到远端 `baselines_v2/local/job_exp01.json` 后，在远端执行：",
        "",
        "```bash",
        "bash scripts/run_job.sh local/job_exp01.json --check",
        "bash scripts/run_job.sh local/job_exp01.json --run",
        "```",
        "",
        "### 2.2 双端校验与推送",
        "",
        "```bash",
        "# 仅预览脱敏导出、全量编译/patch/泄露扫描与 runner diff（不推送）",
        "bash push_both.sh --check",
        "",
        "# 推送主仓 main + 脱敏后的 runner main",
        "bash push_both.sh --push",
        "```",
        "",
        "### 2.3 远端日志 / 报错栈 / 输出目录 → 主仓可读视图",
        "",
        "```bash",
        "# 1) 一键还原 runner 日志、events.jsonl 或报错栈（支持文件或 stdin 管道）",
        "python3 scripts/privacy/translate_runner.py text-from-runner remote_run.log",
        "cat slurm.out | python3 scripts/privacy/translate_runner.py text-from-runner",
        "",
        "# 2) 一键还原从 188 拉回的整目录输出，并生成 READABLE_SUMMARY.md（大文件自动软链不复制）",
        "python3 scripts/privacy/translate_runner.py dir-from-runner \\",
        "    output_remote/runs/job_exp01 -o output_remote/readable/job_exp01",
        "",
        "# 3) 反向还原 runner 配置 JSON",
        "python3 scripts/privacy/translate_runner.py config-from-runner local_job.json",
        "",
        "# 4) 任意代号/文件名/函数/事件双向速查",
        "python3 scripts/privacy/translate_runner.py lookup rt_op_08",
        "python3 scripts/privacy/translate_runner.py lookup ev_cal_vec",
        "```",
        "",
        "### 2.4 远端 188 首次切换脱敏 Runner 注意事项",
        "",
        "1. 拉取新版 `steer-opd-runner` 到 `~/data/running/baselines_v2`。",
        "2. 刷新轻量插件入口元数据 `.runtime/rt-plugin/rt_core_plugin-0.1.dist-info/`（无需重装 `.venv-easysteer` 或 `.venv-opd` 内的任何大包）。",
        "3. `scripts/run_gen.slurm` 默认使用 `RT_GEN_PYTHON`（若未设置可指定为节点现有 `.venv-dapo-teacher/bin/python`）。",
        "",
        "## 3. 完整双向对照表",
        "",
    ]

    lines.extend(_table("3.1 方法、调度、Loss 与变体", {**METHOD_MAP, **SCHEDULE_MAP, **LOSS_MAP, **VARIANT_MAP}))
    lines.extend(_table("3.2 算子与插件算法 ID", {**OPERATOR_MAP, **PLUGIN_MAP}))
    lines.extend(_table("3.3 输出保存目录、文件名与 Schema", {**OUTPUT_PATH_MAP, **SCHEMA_STRING_MAP}))
    lines.extend(_table("3.4 日志事件与阶段名（`logs/events.jsonl`）", EVENT_MAP))
    lines.extend(_table("3.5 配置 JSON 键名（顶层与 `steering` → `cal`）", {**TOP_CONFIG_KEY_MAP, **CAL_KEY_MAP}))
    lines.extend(_table("3.6 CLI 参数（`--flag`）", {f"--{k}": f"--{v}" for k, v in CLI_FLAG_MAP.items()}))
    lines.extend(_table("3.7 环境变量", ENV_VAR_MAP))
    lines.extend(_table("3.8 核心 Python 函数 / 类 / 常量符号", SYMBOL_MAP))
    lines.extend(_table("3.9 额外目录映射", EXTRA_DIR_MAP))
    lines.extend(_table("3.10 最小化文件清单（主仓 → Runner）", MINIMAL_FILE_MAP))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_c2r = sub.add_parser("config-to-runner", help="Translate a main-repo JSON config to runner JSON")
    p_c2r.add_argument("input", type=Path)
    p_c2r.add_argument("-o", "--output", type=Path, default=None)
    p_c2r.add_argument("--job-id", default=None, help="Explicit neutral run_name for runner")
    p_c2r.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    p_c2r.add_argument("--no-register", action="store_true")

    p_r2c = sub.add_parser("config-from-runner", help="Translate a runner JSON config back to main-repo JSON")
    p_r2c.add_argument("input", type=Path)
    p_r2c.add_argument("-o", "--output", type=Path, default=None)
    p_r2c.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)

    p_t2m = sub.add_parser("text-from-runner", help="Reverse-translate runner logs/tracebacks/events/JSON")
    p_t2m.add_argument("input", type=Path, nargs="?", default=None, help="File path (omit to read stdin)")
    p_t2m.add_argument("-o", "--output", type=Path, default=None)
    p_t2m.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)

    p_d2m = sub.add_parser("dir-from-runner", help="Mirror a runner output directory into readable main-repo form")
    p_d2m.add_argument("input", type=Path)
    p_d2m.add_argument("-o", "--output", type=Path, required=True)
    p_d2m.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)

    p_lu = sub.add_parser("lookup", help="Bidirectional term lookup across all mapping tables")
    p_lu.add_argument("query")

    p_doc = sub.add_parser("gen-doc", help="Generate docs/runner_privacy_mapping.md from mapping.py")
    p_doc.add_argument("-o", "--output", type=Path, default=ROOT / "docs/runner_privacy_mapping.md")

    args = parser.parse_args()

    if args.cmd == "config-to-runner":
        main_cfg = json.loads(args.input.read_text())
        runner_cfg = translate_config_dict_to_runner(main_cfg, job_id=args.job_id)
        rendered = json.dumps(runner_cfg, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered)
        else:
            sys.stdout.write(rendered)
        if not args.no_register:
            reg = load_registry(args.registry)
            reg[runner_cfg["run_name"]] = {
                "main_run_name": main_cfg.get("run_name"),
                "main_config": str(args.input),
                "runner_config": str(args.output) if args.output else None,
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            save_registry(args.registry, reg)
        cfg_name = args.output.name if args.output else f"{runner_cfg['run_name']}.json"
        print(
            f"# Runner job_id: {runner_cfg['run_name']} (from {main_cfg.get('run_name')})\n"
            f"# Preview: bash scripts/run_job.sh local/{cfg_name} --check\n"
            f"# Launch:  bash scripts/run_job.sh local/{cfg_name} --run",
            file=sys.stderr,
        )

    elif args.cmd == "config-from-runner":
        reg = load_registry(args.registry)
        runner_cfg = json.loads(args.input.read_text())
        main_cfg = translate_config_dict_from_runner(runner_cfg, registry=reg)
        rendered = json.dumps(main_cfg, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered)
        else:
            sys.stdout.write(rendered)

    elif args.cmd == "text-from-runner":
        reg = load_registry(args.registry)
        raw = args.input.read_text(errors="replace") if args.input else sys.stdin.read()
        converted = reverse_translate_text(raw, registry=reg)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(converted)
        else:
            sys.stdout.write(converted)

    elif args.cmd == "dir-from-runner":
        reg = load_registry(args.registry)
        summary = mirror_runner_dir(args.input, args.output, registry=reg)
        print(f"Readable mirror created: {args.output}\nSummary: {summary}")

    elif args.cmd == "lookup":
        hits = lookup_term(args.query)
        if not hits:
            print(f"No matches for {args.query!r}")
            sys.exit(1)
        for tbl, k, v in hits:
            print(f"[{tbl}]  {k}  <-->  {v}")

    elif args.cmd == "gen-doc":
        md = render_mapping_markdown()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(md)
        print(f"Generated {args.output} ({len(md.splitlines())} lines)")


if __name__ == "__main__":
    main()
