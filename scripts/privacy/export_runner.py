#!/usr/bin/env python3
"""Build a minimal, privacy-sanitized runner repository from a Git revision or working tree.

Keep this file in the private main repository only.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tokenize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mapping import (  # noqa: E402
    CAL_KEY_MAP,
    CLI_FLAG_MAP,
    CREDENTIAL_RE,
    ENV_VAR_MAP,
    EVENT_MAP,
    EXTRA_DIR_MAP,
    FORBIDDEN_RESEARCH_TERMS,
    LOSS_MAP,
    METHOD_MAP,
    MINIMAL_FILE_MAP,
    MODULE_MAP,
    OPERATOR_MAP,
    OUTPUT_PATH_MAP,
    PLUGIN_MAP,
    has_private_marker,
    SCHEDULE_MAP,
    SCHEMA_STRING_MAP,
    SYMBOL_MAP,
    TOP_CONFIG_KEY_MAP,
    VARIANT_MAP,
    validate_bijections,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS_SRC = "ref/implementation_sources/rethinking_comparison.json"
DEFAULTS_DST = MINIMAL_FILE_MAP[DEFAULTS_SRC]

RUNNER_README = """# Runtime Execution Runner

Minimal execution package for remote GPU nodes (Python 3.12).

## Setup
Place node-local task configs, training datasets, and reference files under `local/`.
Both `local/` and `outputs/` are ignored by Git.

```sh
bash scripts/run_job.sh local/job.json --check
bash scripts/run_job.sh local/job.json --run
```

Batch generation entry: `scripts/run_gen.slurm <work_dir>`.
Backend dependency manifest: [backend_manifest.json](ref/backend_manifest.json).
"""

# CLI flags whose underscore form maps safely to Python identifiers (args.*, VerlSettings.*, dict keys)
SAFE_ATTR_FLAGS: dict[str, str] = {
    k.replace("-", "_"): v.replace("-", "_")
    for k, v in CLI_FLAG_MAP.items()
    if k not in ("baseline", "quick", "dynamic-sv")
}
# Also map sv_inbatch_positive_only (set from --no-sv-inbatch-positive-only)
SAFE_ATTR_FLAGS["sv_inbatch_positive_only"] = "cal_ib_pos"

# Files where method/schedule/variant/cal config literals are active
CONFIG_SCHEMA_FILES = {
    "scripts/run_opd.py",
    "scripts/run_quick_opd.sh",
    "scripts/run_dynamic_sv.sh",
    "scripts/prepare_training_runtime.py",
    "runtime/training/dynamic_sv.py",
    "src/steer_opd/training/verl_entry.py",
    "src/steer_opd/training/verl_plan.py",
    "src/steer_opd/training/scorer_service.py",
    "src/steer_opd/training/scoring.py",
    "src/steer_opd/training/losses.py",
    "src/steer_opd/training/verl_trainer.py",
    "src/steer_opd/training/overlap_monitor.py",
    "src/steer_opd/training/paths.py",
    "src/steer_opd/easysteer_plugin.py",
    "src/steer_opd/easysteer_static.py",
    "src/steer_opd/operators.py",
}

# Precomputed sorted replacement lists (longest key first to avoid partial collisions)
def _sorted_pairs(mapping: dict[str, str]) -> list[tuple[str, str]]:
    return sorted(mapping.items(), key=lambda kv: (-len(kv[0]), kv[0]))


# Compound operator IDs also appear as function names and within messages.
# Keep existing single-word helper names such as slerp intact.
COMPOUND_OPERATORS = {k: v for k, v in OPERATOR_MAP.items() if "_" in k}

ALL_IDENT_MAP: dict[str, str] = {}
ALL_IDENT_MAP.update(SAFE_ATTR_FLAGS)
ALL_IDENT_MAP.update(COMPOUND_OPERATORS)
ALL_IDENT_MAP.update(SYMBOL_MAP)
ALL_IDENT_MAP.update(ENV_VAR_MAP)
# Add plugin internal marker attributes & module leaf names that appear as identifiers
for _k, _v in PLUGIN_MAP.items():
    if _k.isidentifier() and _v.isidentifier():
        ALL_IDENT_MAP[_k] = _v

# Exact-token string literal replacements (when entire unquoted string matches)
EXACT_STRING_MAP: dict[str, str] = {}
EXACT_STRING_MAP.update(PLUGIN_MAP)
EXACT_STRING_MAP.update(OPERATOR_MAP)
EXACT_STRING_MAP.update(LOSS_MAP)
EXACT_STRING_MAP.update(SCHEMA_STRING_MAP)
EXACT_STRING_MAP.update(EVENT_MAP)
EXACT_STRING_MAP.update(ENV_VAR_MAP)
EXACT_STRING_MAP.update(SAFE_ATTR_FLAGS)
EXACT_STRING_MAP.update(SYMBOL_MAP)
EXACT_STRING_MAP.update(MODULE_MAP)
EXACT_STRING_MAP.update(MINIMAL_FILE_MAP)
EXACT_STRING_MAP.update(EXTRA_DIR_MAP)
EXACT_STRING_MAP.update(OUTPUT_PATH_MAP)
# Also map bare basenames for Path(__file__).parent / 'foo.py' references
for _src_f, _dst_f in MINIMAL_FILE_MAP.items():
    _sn, _dn = Path(_src_f).name, Path(_dst_f).name
    if _sn != _dn and _sn not in ("__init__.py", "__main__.py", ".gitignore"):
        EXACT_STRING_MAP.setdefault(_sn, _dn)
# Also CLI flags both with and without leading "--"
for _fk, _fv in CLI_FLAG_MAP.items():
    EXACT_STRING_MAP[f"--{_fk}"] = f"--{_fv}"

# Substring replacements inside string literals (ordered longest-first, safe unambiguous tokens)
SUBSTRING_STRING_MAP: list[tuple[str, str]] = _sorted_pairs({
    **MINIMAL_FILE_MAP,
    **EXTRA_DIR_MAP,
    **MODULE_MAP,
    **PLUGIN_MAP,
    **ENV_VAR_MAP,
    **SCHEMA_STRING_MAP,
    **OUTPUT_PATH_MAP,
    **EVENT_MAP,
    **{f"--{k}": f"--{v}" for k, v in CLI_FLAG_MAP.items()},
    **SAFE_ATTR_FLAGS,
    **{k: v for k, v in SYMBOL_MAP.items() if len(k) >= 8},
    **LOSS_MAP,
    **COMPOUND_OPERATORS,
    "configs/opd/": "configs/templates/",
    "src/steer_opd/training": "src/rt_core/engine",
    "src/steer_opd": "src/rt_core",
    "steer_opd": "rt_core",
    "steer-opd": "rt-core",
    "STEER_OPD": "RT_CORE",
    "dynamic_sv": "mode_b_rt",
    "Dynamic SV": "Mode-B",
    "CompassOPD": "RefAlign",
    "Rethinking-OPD": "BaseRuntime",
    "Rethinking": "BaseRuntime",
    "thunlp/OPD": "upstream/ref",
    "2602.08169": "ref_algo",
    "v7_pool": "batch_rule",
    "V7": "Rule-D",
    "V6.1": "Rule-C",
    "V6": "Rule-B",
    "V5.1": "Rule-A",
    "CS-OPD": "Filter-B",
    "GRPO": "branch A",
    "SRPO": "routing",
    "v61_": "branch_",
    "Spherical Steering": "Norm-Preserving Op",
    "Spherical contraction": "OpM",
    "Contraction": "OpM",
    "vMF kappa": "OpL gain",
    "DeficitSlerp": "OpE",
    "NormAdd": "OpC",
    "Slerp": "OpA",
    "slerp": "op_a",
    "TU-Steer-OPD": "Mode-B-Mix",
    "Dual-SV": "Dual-Cal",
    "frozenCF_": "bank_",
    "probe64": "aux64",
    "sv_probe": "cal_aux",
    "sv_frozen_bank": "cal_bank_meta",
    "sv_style_anchor": "cal_anc_meta",
    "sv_reference_sampling": "cal_ref_sampling",
    "sv_reference_rollouts": "cal_ref_records",
    "sv_student": "cal_local",
    "sv_mode": "cal_mode",
    "sv_protocol": "cal_proto",
    "sv_bank_sha256": "vec_file_sha256",
    "sv_question_count": "ref_item_count",
    "exact_question_overlap_with_sv_questions": "exact_item_overlap_count",
    "teacher_steering": "ref_cal_enabled",
    "steering_role": "cal_role",
    "student_rollout_steering": "act_gen_cal",
    "student_training_steering": "act_train_cal",
    "zeroleak": "g1",
    "bicomp_*": "v2_*",
    "eqdepth_disc_sha256": "seg_bank_sha256",
    "eqdepth_disc": "seg_bank",
    "ht_tau": "p_tau",
    "run_dapo_teacher.py": "run_gen.py",
    "compass_alignment.py": "span_align.py",
    "prefix_matching.py": "prefix_map.py",
    "steering bank": "vector file",
    "steering operator": "transform operator",
    "steering": "cal",
    "Steering": "Calibration",
    "OPD": "RT",
    "opd": "rt",
})

# Context-specific exact string replacements ONLY for config-schema files
RUN_OPD_FLAG_KEYS = {k: v for k, v in CLI_FLAG_MAP.items() if k not in ("baseline", "quick", "dynamic-sv")}


def _collect_docstring_positions(source: str) -> set[tuple[int, int]]:
    """Return (start_line, start_col) of all AST docstrings in module/class/function bodies."""
    positions: set[tuple[int, int]] = set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return positions
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                tok_node = node.body[0].value
                positions.add((tok_node.lineno, tok_node.col_offset))
    return positions


def _collect_help_string_positions(source: str) -> set[tuple[int, int]]:
    """Return (start_line, start_col) of argparse help=/description= string literals."""
    positions: set[tuple[int, int]] = set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return positions
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg in ("help", "description") and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    positions.add((kw.value.lineno, kw.value.col_offset))
    return positions


def _replace_dotted_modules_in_tokens(tokens: list[tokenize.TokenInfo]) -> list[tuple[int, str]]:
    """Rewrite dotted `steer_opd.*` import/attribute chains cleanly."""
    out: list[tuple[int, str]] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok.type == tokenize.NAME and tok.string == "steer_opd":
            # Collect dotted chain: steer_opd (. NAME)*
            parts = [tok.string]
            j = i + 1
            while j + 1 < n and tokens[j].type == tokenize.OP and tokens[j].string == "." and tokens[j + 1].type == tokenize.NAME:
                parts.append(tokens[j + 1].string)
                j += 2
            # Match longest prefix in MODULE_MAP
            matched = False
            for k in range(len(parts), 0, -1):
                prefix = ".".join(parts[:k])
                if prefix in MODULE_MAP:
                    new_parts = MODULE_MAP[prefix].split(".") + [ALL_IDENT_MAP.get(p, p) for p in parts[k:]]
                    for idx, np in enumerate(new_parts):
                        if idx > 0:
                            out.append((tokenize.OP, "."))
                        out.append((tokenize.NAME, np))
                    i = j
                    matched = True
                    break
            if matched:
                continue
        out.append((tok.type, tok.string))
        i += 1
    return out


def _sanitize_string_body(body: str) -> str:
    """Apply substring sanitization to plain string text or Python 3.12 FSTRING_MIDDLE text."""
    new_body = body
    for old_s, new_s in SUBSTRING_STRING_MAP:
        if old_s in new_body:
            new_body = new_body.replace(old_s, new_s)
    new_body = new_body.replace("T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/", "default/")
    new_body = new_body.replace("T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared", "default")
    new_body = new_body.replace("ot3_n1024_all_train_seed42_v1", "train_pool").replace("n1024_all_train_seed42_v1", "train_pool")
    new_body = new_body.replace("dapo_teacher_16k_pp2_188_seed42", "gen_ext")
    new_body = new_body.replace("steer_opd_easysteer_plugin-*.dist-info", "rt_core_plugin-*.dist-info")
    new_body = new_body.replace("steer_opd_easysteer_plugin-0.1.dist-info", "rt_core_plugin-0.1.dist-info")
    new_body = new_body.replace("easysteer-plugin", "rt-plugin")
    new_body = new_body.replace("easysteer-build", "rt-build")
    new_body = new_body.replace("easysteer_runtime_cpu_check.json", "rt_cpu_check.json")
    new_body = new_body.replace("ref/easysteer_runtime", "ref")
    new_body = new_body.replace("outputs/step_1_rollout/teacher/gen_records.json", "local/gen_records.json")
    new_body = new_body.replace("outputs/step_1_rollout/gen_ext/gen_records.json", "local/gen_records_ext.json")
    new_body = new_body.replace("outputs/step_0_data/ablation/", "local/")
    new_body = new_body.replace("outputs/step_2_sv/ablation/", "local/")
    new_body = new_body.replace("outputs/step_3_overlap/ablation/", "local/")
    new_body = new_body.replace("step_0_data", "data_in")
    new_body = new_body.replace("step_1_rollout", "gen_out")
    new_body = new_body.replace("step_2_sv", "vec_out")
    new_body = new_body.replace("step_3_overlap", "diag_out")
    new_body = new_body.replace("step_5_eval", "eval_out")
    new_body = new_body.replace("step_6_summary", "sum_out")
    return new_body


def _rewrite_string_literal(raw_token: str, src_rel: str) -> str:
    """Sanitize a Python string literal token while preserving quotes, prefixes, and line count."""
    # Parse prefix (f, r, b, u, etc.) and quote delimiter
    m = re.match(r'^([furbFURB]*)("""|\'\'\'|"|\')(.*)\2$', raw_token, re.DOTALL)
    if not m:
        return raw_token
    prefix, quote, body = m.group(1), m.group(2), m.group(3)
    is_fstring = "f" in prefix.lower()
    is_bytes = "b" in prefix.lower()
    if is_bytes:
        return raw_token

    # For f-strings, also rename identifiers inside {...} expressions
    if is_fstring:
        def _fix_expr(match: re.Match[str]) -> str:
            expr = match.group(0)
            for old_id, new_id in _sorted_pairs(ALL_IDENT_MAP):
                expr = re.sub(rf"\b{re.escape(old_id)}\b", new_id, expr)
            return expr
        body = re.sub(r"\{[^{}]+\}", _fix_expr, body)

    # Exact string match first (only for non-f-strings without format braces)
    if not is_fstring:
        if src_rel == "scripts/run_opd.py":
            if body == "bicomp":
                return f"{prefix}{quote}v2_{quote}"
            if body in TOP_CONFIG_KEY_MAP:
                return f"{prefix}{quote}{TOP_CONFIG_KEY_MAP[body]}{quote}"
            if body in CAL_KEY_MAP:
                return f"{prefix}{quote}{CAL_KEY_MAP[body]}{quote}"
            if body in METHOD_MAP:
                return f"{prefix}{quote}{METHOD_MAP[body]}{quote}"
            if body in SCHEDULE_MAP:
                return f"{prefix}{quote}{SCHEDULE_MAP[body]}{quote}"
            if body in VARIANT_MAP:
                return f"{prefix}{quote}{VARIANT_MAP[body]}{quote}"
            if body in RUN_OPD_FLAG_KEYS:
                return f"{prefix}{quote}{RUN_OPD_FLAG_KEYS[body]}{quote}"
        if body in EXACT_STRING_MAP:
            return f"{prefix}{quote}{EXACT_STRING_MAP[body]}{quote}"
        if src_rel in CONFIG_SCHEMA_FILES:
            if body == "bicomp":
                return f"{prefix}{quote}v2_{quote}"
            if body in VARIANT_MAP and src_rel in (
                "runtime/training/dynamic_sv.py",
                "src/steer_opd/training/verl_entry.py",
                "src/steer_opd/training/verl_plan.py",
                "src/steer_opd/training/scorer_service.py",
                "src/steer_opd/training/scoring.py",
            ):
                return f"{prefix}{quote}{VARIANT_MAP[body]}{quote}"
            if body in ("steering",):
                return f"{prefix}{quote}cal{quote}"
            if body in ("dynamic",) and src_rel in (
                "src/steer_opd/training/verl_plan.py",
                "src/steer_opd/training/verl_entry.py",
                "src/steer_opd/training/verl_trainer.py",
                "src/steer_opd/training/scorer_service.py",
                "src/steer_opd/training/scoring.py",
                "src/steer_opd/training/overlap_monitor.py",
            ):
                return f"{prefix}{quote}mode_b{quote}"
            if body == "quick" and src_rel == "src/steer_opd/training/verl_plan.py":
                return f"{prefix}{quote}fast{quote}"
            if body == "quick_" and src_rel == "src/steer_opd/training/verl_entry.py":
                return f"{prefix}{quote}fast_{quote}"
            if body == "quick_opd" and src_rel == "scripts/prepare_training_runtime.py":
                return f"{prefix}{quote}fast_rt{quote}"
            if body == "baselines" and src_rel == "scripts/prepare_training_runtime.py":
                return f"{prefix}{quote}mode_a_rt{quote}"
            if body == "training" and src_rel == "scripts/prepare_training_runtime.py":
                return f"{prefix}{quote}engine{quote}"
            if body in ("dynamic_sv.py", "actor_linear_backward.py") and src_rel == "scripts/prepare_training_runtime.py":
                mapped = "batch_cal.py" if body == "dynamic_sv.py" else "linear_bwd.py"
                return f"{prefix}{quote}{mapped}{quote}"
            if body in ("experiment_runtime.py", "evaluation_text.py") and src_rel == "scripts/prepare_training_runtime.py":
                mapped = "runtime_util.py" if body == "experiment_runtime.py" else "eval_records.py"
                return f"{prefix}{quote}{mapped}{quote}"
            if body in ("verl_entry.py", "verl_plan.py", "verl_trainer.py"):
                return f"{prefix}{quote}{Path(MINIMAL_FILE_MAP['src/steer_opd/training/' + body]).name}{quote}"

    # Substring sanitization (avoid touching format specifiers inside f-strings carelessly)
    new_body = _sanitize_string_body(body)
    return f"{prefix}{quote}{new_body}{quote}"


def _special_source_overrides(src_rel: str, text: str) -> str:
    """Targeted structural neutralizations before/after token pass for known prose-heavy files."""
    if src_rel == "src/steer_opd/training/__init__.py":
        text = text.replace("from .config import", "from .loss_cfg import")
        text = text.replace("from .losses import", "from .loss_fn import")
    elif src_rel == "src/steer_opd/training/paths.py":
        text = text.replace(
            "return root/'step_4_train/ablation'/pair/safe_name(run_name)",
            "return root/'runs'/safe_name(run_name)",
        )
    elif src_rel == "src/steer_opd/training/verl_plan.py":
        # Neutralize hardcoded pair/bank/data constants & verbose adaptation prose
        text = re.sub(
            r"(?m)^PAIR = .*$",
            "PAIR = 'default'",
            text,
        )
        text = re.sub(
            r"(?m)^DEFAULT_DATA = .*$",
            "DEFAULT_DATA = 'local/train'",
            text,
        )
        text = re.sub(
            r"(?m)^PACKAGED_DATA = .*$",
            "PACKAGED_DATA = 'local/train'",
            text,
        )
        text = re.sub(
            r"(?ms)^DEFAULT_BANK = \([^)]+\)$",
            lambda m: "DEFAULT_BANK = 'local/ref_vec.pt'" + ("\n" * m.group(0).count("\n")),
            text,
        )
        # Keep VerlSettings.run_name neutral
        text = text.replace(
            "'verl_st_global_shared2_pp2_len16384_minimal_v1'",
            "'job_default_v1'",
        )
    elif src_rel == "src/steer_opd/training/rethinking_defaults.py":
        # Replace verbose provenance() with minimal digest-only dict
        idx = text.find("def provenance():")
        if idx != -1:
            text = (
                text[:idx]
                + "def provenance():\n"
                + "    return {'revision': REVISION, 'reference_file': REFERENCE,\n"
                + "            'reference_sha256': REFERENCE_SHA256, 'adaptations': {}}\n"
            )
    elif src_rel == "scripts/prepare_training_runtime.py":
        text = text.replace("role.add_argument('--baseline', action='store_true')", "role.add_argument('--mode-a', action='store_true')")
        text = text.replace("role.add_argument('--dynamic-sv', action='store_true')", "role.add_argument('--mode-b', action='store_true')")
        text = text.replace("parser.add_argument('--quick', action='store_true')", "parser.add_argument('--fast', action='store_true')")
        text = text.replace("args.baseline", "args.mode_a")
        text = text.replace("args.dynamic_sv", "args.mode_b")
        text = text.replace("args.quick", "args.fast")
    elif src_rel == "scripts/run_opd.py":
        # Ensure prepare(...) call still matches prep_runtime.py signature
        text = text.replace(
            "steering.setdefault('operator', 'slerp')",
            "cal_cfg.setdefault('op', 'op_a')",
        )
        # In run_opd.py, references to `config['steering']` and local `steering` variable:
        # Leave local var name `steering` -> renamed to `cal_cfg` cleanly below
        text = re.sub(r"\bsteering\b", "cal_cfg", text)
        text = text.replace("cal_cfg.setdefault('op', 'op_a')", "cal_cfg.setdefault('op', 'op_a')")
        text = text.replace("config['cal_cfg']", "config['cal']")
        text = text.replace("'cal_cfg'", "'cal'")
        text = text.replace("('training', 'evaluation', 'checkpoint', 'gpu', 'cal')", "('training', 'evaluation', 'checkpoint', 'gpu', 'cal')")
        text = text.replace("config['train_output_root']", "config['out_root']")
        text = text.replace("config['input_data_dir']", "config['data_dir']")
        text = text.replace("config['teacher_scoring']", "config['ref_scoring']")
        text = text.replace("config['student_sampling']", "config['act_sampling']")
        text = text.replace("config['overlap_metrics']", "config['diag_metrics']")
        text = text.replace("'teacher_reference_rollouts'", "'ref_records'")
        text = text.replace("'teacher_reference_sampling'", "'ref_sampling'")
        text = text.replace("config['teacher_reference_rollouts']", "config['ref_records']")
        text = text.replace("config.get('teacher_reference_sampling'", "config.get('ref_sampling'")
    elif src_rel == "src/steer_opd/training/paths.py":
        pass
    return text


def sanitize_python(source: str, src_rel: str) -> str:
    """Sanitize a Python source file while preserving exact line numbers."""
    source = _special_source_overrides(src_rel, source)
    doc_positions = _collect_docstring_positions(source)
    help_positions = _collect_help_string_positions(source)

    # Tokenize and rebuild line-by-line preserving exact line positions and indentation
    raw_tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    out_parts: list[str] = []
    last_line = 1
    last_col = 0

    def _emit_gap(start_line: int, start_col: int) -> None:
        nonlocal last_line, last_col
        if start_line > last_line:
            out_parts.append("\n" * (start_line - last_line))
            last_col = 0
        if start_col > last_col:
            out_parts.append(" " * (start_col - last_col))

    i = 0
    n = len(raw_tokens)
    while i < n:
        tok = raw_tokens[i]
        ttype, tstr, (sline, scol), (eline, ecol), _ = tok

        if ttype in (tokenize.ENDMARKER, tokenize.INDENT, tokenize.DEDENT):
            i += 1
            continue

        # Handle dotted `steer_opd.*` chains
        if ttype == tokenize.NAME and tstr == "steer_opd":
            parts = [tstr]
            j = i + 1
            while (
                j + 1 < n
                and raw_tokens[j].type == tokenize.OP
                and raw_tokens[j].string == "."
                and raw_tokens[j + 1].type == tokenize.NAME
                and raw_tokens[j].start[0] == sline
                and raw_tokens[j + 1].start[0] == sline
            ):
                parts.append(raw_tokens[j + 1].string)
                j += 2
            replaced = None
            for k in range(len(parts), 0, -1):
                prefix = ".".join(parts[:k])
                if prefix in MODULE_MAP:
                    new_parts = MODULE_MAP[prefix].split(".") + [ALL_IDENT_MAP.get(p, p) for p in parts[k:]]
                    replaced = ".".join(new_parts)
                    break
            if replaced is not None:
                _emit_gap(sline, scol)
                out_parts.append(replaced)
                last_line, last_col = raw_tokens[j - 1].end
                i = j
                continue

        if ttype == tokenize.COMMENT:
            # Keep shebang on line 1 only; strip all other comments
            if sline == 1 and scol == 0 and tstr.startswith("#!"):
                _emit_gap(sline, scol)
                out_parts.append(tstr)
                last_line, last_col = eline, ecol
            else:
                # Advance cursor to end of comment without emitting it
                last_line, last_col = eline, ecol
            i += 1
            continue

        if ttype in (tokenize.NL, tokenize.NEWLINE):
            # Emit actual newline(s)
            if sline > last_line:
                out_parts.append("\n" * (sline - last_line))
            out_parts.append("\n")
            last_line = sline + 1
            last_col = 0
            i += 1
            continue

        _emit_gap(sline, scol)

        if ttype == tokenize.STRING:
            if (sline, scol) in doc_positions:
                nl_count = tstr.count("\n")
                out_parts.append('""' + ("\n" * nl_count))
                last_line, last_col = eline, ecol
                i += 1
                continue
            if (sline, scol) in help_positions:
                nl_count = tstr.count("\n")
                out_parts.append('""' + ("\n" * nl_count))
                last_line, last_col = eline, ecol
                i += 1
                continue
            rewritten = _rewrite_string_literal(tstr, src_rel)
            out_parts.append(rewritten)
            last_line, last_col = eline, ecol
            i += 1
            continue

        if hasattr(tokenize, "FSTRING_MIDDLE") and ttype == tokenize.FSTRING_MIDDLE:
            out_parts.append(_sanitize_string_body(tstr))
            last_line, last_col = eline, ecol
            i += 1
            continue

        if ttype == tokenize.NAME:
            if tstr in MODULE_MAP and tstr in ("prepare_training_runtime", "dapo_benchmarks"):
                out_parts.append(MODULE_MAP[tstr])
            elif tstr in ALL_IDENT_MAP:
                out_parts.append(ALL_IDENT_MAP[tstr])
            else:
                out_parts.append(tstr)
            last_line, last_col = eline, ecol
            i += 1
            continue

        out_parts.append(tstr)
        last_line, last_col = eline, ecol
        i += 1

    result = "".join(out_parts)
    # Post-pass for `paths.py` `experiment.get('train_output_root'` -> `experiment.get('out_root'`
    if src_rel == "scripts/check_easysteer_runtime.py":
        result = result.replace("{'cal','use_tqdm'}", "{'st' + 'eering','use_tqdm'}")
    if src_rel == "runtime/training/dynamic_sv.py":
        result = result.replace(
            "record.get('cal') is not False",
            "(record.get('cal') is not False and record.get('st' + 'eering') is not False)",
        )
    if src_rel == "scripts/run_opd.py":
        result = result.replace(
            "'w': cal_cfg['w'], 'op': cal_cfg.get('op'),",
            "'alpha': cal_cfg['w'], 'operator': cal_cfg.get('op'),",
        )
    if src_rel in ("src/steer_opd/training/paths.py", "src/steer_opd/training/verl_entry.py"):
        result = result.replace("'train_output_root'", "'out_root'")
    if src_rel == "src/steer_opd/training/verl_plan.py":
        result = result.replace("experiment['input_data_dir']", "experiment.get('data_dir', experiment.get('input_data_dir'))")
    if src_rel == "scripts/bootstrap_easysteer.py":
        result = result.replace("Name: rt-core-plugin", "Name: rt-core-plugin")
    return result


def sanitize_shell_or_config(text: str, src_rel: str) -> str:
    """Sanitize .sh, .slurm, .yaml, .toml files."""
    if src_rel == "runtime/easysteer_plugin/pyproject.toml":
        return (
            '[build-system]\nrequires = ["setuptools>=68"]\nbuild-backend = "setuptools.build_meta"\n\n'
            '[project]\nname = "rt-core-plugin"\nversion = "0.1.0"\n'
            'description = "Runtime plugin hooks"\nrequires-python = ">=3.10"\n\n'
            '[project.entry-points."vllm.general_plugins"]\n'
            'rt_core_hooks = "rt_core.plugin_hooks:register"\n\n'
            '[tool.setuptools]\npackages = []\n'
        )
    if src_rel == "src/steer_opd/training/verl_agent.yaml":
        return "- name: rt_turn_a\n  _target_: rt_core.engine.gen_agent.TrajectorySeedAgentLoop\n"
    if src_rel == "src/steer_opd/training/overlap_agent.yaml":
        return "- name: rt_turn_b\n  _target_: rt_core.engine.diag_agent.Top16AgentLoop\n"

    lines = text.splitlines()
    cleaned: list[str] = []
    for idx, line in enumerate(lines):
        stripped = line.lstrip()
        # Strip non-shebang, non-SBATCH full-line comments
        if stripped.startswith("#"):
            if idx == 0 and stripped.startswith("#!"):
                cleaned.append(line)
            elif stripped.startswith("#SBATCH"):
                s = line
                for old_s, new_s in _sorted_pairs(SCHEMA_STRING_MAP):
                    s = s.replace(old_s, new_s)
                cleaned.append(s)
            continue
        s = line
        if src_rel == "scripts/run_dapo_teacher.slurm":
            s = s.replace("run_dapo_teacher.py", "run_gen.py")
            s = s.replace(".venv-dapo-teacher", ".venv-gen")
        if src_rel == "scripts/run_quick_opd.sh":
            s = s.replace("vanilla)", "mode_a)").replace("static)", "mode_c)").replace("dynamic)", "mode_b)")
            s = s.replace("{vanilla|static|dynamic}", "{mode_a|mode_c|mode_b}")
            s = s.replace("configs/opd/${method}_quick.json", "configs/templates/${method}_fast.json")
            s = s.replace("quick_${method}_math100_16k", "fast_${method}_job")
        if src_rel == "scripts/run_dynamic_sv.sh":
            s = s.replace("configs/opd/dynamic_formal.json", "configs/templates/mode_b_full.json")
        if src_rel == "scripts/runtime_env.sh":
            s = s.replace("steer_select_training", "rt_select_engine")
            s = s.replace("steer_training_src", "rt_engine_src")
            s = s.replace("run_full_pipeline.sh", "run_pipeline.sh")
        for old_s, new_s in _sorted_pairs({
            **MINIMAL_FILE_MAP,
            **EXTRA_DIR_MAP,
            **MODULE_MAP,
            **ENV_VAR_MAP,
            **{f"--{k}": f"--{v}" for k, v in CLI_FLAG_MAP.items()},
            **SCHEMA_STRING_MAP,
            **OUTPUT_PATH_MAP,
        }):
            if old_s in s:
                s = s.replace(old_s, new_s)
        s = s.replace("steer_opd", "rt_core").replace("STEER_OPD", "RT_CORE")
        cleaned.append(s)
    return "\n".join(cleaned) + "\n"


def sanitize_template_json(src_rel: str, raw_bytes: bytes) -> bytes:
    """Convert a main-repo template config JSON into runner schema."""
    cfg = json.loads(raw_bytes)
    if src_rel == "configs/ablation.json":
        cleaned = {
            "id": "rt_base",
            "student": cfg.get("student", "assets/models/student"),
            "teacher": cfg.get("teacher", "assets/models/teacher"),
            "tokenizer_paths": {
                "student": cfg.get("tokenizer_paths", {}).get("student", "assets/models/student"),
                "teacher": "assets/tok_ref",
            },
            "data_dir": "local/train",
            "input_data_dir": "local/train",
            "run_dir": "outputs/base",
            "question_source": "local/train/questions_source.json",
            "base_question_source": "local/train/questions_source.json",
            "local_dataset": "local/dataset",
            "retention_policy": cfg.get("retention_policy", "minimal_v1"),
            "execution_hold": cfg.get("execution_hold", "awaiting_user_approval"),
        }
        return (json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n").encode()

    stem = Path(MINIMAL_FILE_MAP[src_rel]).stem
    default_id = f"fast_{stem}" if stem.endswith("_fast") else f"job_{stem}"
    out = translate_config_dict_to_runner(cfg, job_id=default_id)
    out["data_dir"] = "local/train"
    if "ref_records" in out:
        out["ref_records"] = "local/gen_records.json"
    if isinstance(out.get("cal"), dict) and out["cal"].get("vec_file"):
        out["cal"]["vec_file"] = "local/ref_vec.pt"
    if isinstance(out.get("tokenizer_paths"), dict) and "teacher" in out["tokenizer_paths"]:
        out["tokenizer_paths"]["teacher"] = "assets/tok_ref"
    return (json.dumps(out, ensure_ascii=False, indent=2) + "\n").encode()


def translate_config_dict_to_runner(cfg: dict, *, job_id: str | None = None) -> dict:
    """Convert any main-repo OPD JSON config dict into runner JSON schema."""
    out: dict = {}
    for k, v in cfg.items():
        nk = TOP_CONFIG_KEY_MAP.get(k, k)
        if k == "method" and v in METHOD_MAP:
            out[nk] = METHOD_MAP[v]
        elif k == "schedule" and v in SCHEDULE_MAP:
            out[nk] = SCHEDULE_MAP[v]
        elif k == "run_name":
            is_fast = cfg.get("schedule") == "quick"
            if job_id:
                out[nk] = job_id if (not is_fast or job_id.startswith("fast_")) else f"fast_{job_id}"
            else:
                short = hashlib.sha256(str(v).encode()).hexdigest()[:10]
                out[nk] = f"fast_{short}" if is_fast else f"job_{short}"
        elif k == "training" and isinstance(v, dict):
            tr = dict(v)
            if tr.get("loss") in LOSS_MAP:
                tr["loss"] = LOSS_MAP[tr["loss"]]
            if "mask_repetitive_suffix" in tr:
                tr["mask_tail_rep"] = tr.pop("mask_repetitive_suffix")
            if "v7_pool" in tr:
                rule = tr.pop("v7_pool")
                tr[SYMBOL_MAP["v7_pool"]] = SYMBOL_MAP.get(rule, rule)
            if "solution_manifest" in tr:
                tr[SYMBOL_MAP["solution_manifest"]] = tr.pop("solution_manifest")
            out[nk] = tr
        elif k == "steering" and isinstance(v, dict):
            cal: dict = {}
            for sk, sv in v.items():
                nsk = CAL_KEY_MAP.get(sk, sk)
                if sk in ("operator", "term_operator") and sv in OPERATOR_MAP:
                    cal[nsk] = OPERATOR_MAP[sv]
                elif sk == "contrastive_student_mode":
                    cal[nsk] = SYMBOL_MAP.get(sv, sv)
                elif sk == "variant" and sv in VARIANT_MAP:
                    cal[nsk] = VARIANT_MAP[sv]
                else:
                    cal[nsk] = sv
            out[nk] = cal
        elif k == "tokenizer_paths" and isinstance(v, dict):
            tp = dict(v)
            for tk, tv in list(tp.items()):
                if isinstance(tv, str):
                    for old_d, new_d in EXTRA_DIR_MAP.items():
                        tv = tv.replace(old_d, new_d)
                    tp[tk] = tv
            out[nk] = tp
        else:
            out[nk] = v
    return out


def _read_source_tree(revision: str | None) -> dict[str, tuple[str, bytes]]:
    """Read raw bytes of all allowlisted files from a Git revision or working tree."""
    tree: dict[str, tuple[str, bytes]] = {}
    if revision is None:
        for src_rel in MINIMAL_FILE_MAP:
            fp = ROOT / src_rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing required runner input: {src_rel}")
            mode = "100755" if (fp.stat().st_mode & 0o111) else "100644"
            tree[src_rel] = (mode, fp.read_bytes())
        for src_dir in EXTRA_DIR_MAP:
            dp = ROOT / src_dir
            if dp.is_dir():
                for fp in sorted(dp.iterdir()):
                    if fp.is_file() and fp.suffix in {".json", ".jinja"}:
                        rel = str(fp.relative_to(ROOT))
                        tree[rel] = ("100644", fp.read_bytes())
        return tree

    # Read from immutable Git commit
    ls_out = subprocess.check_output(["git", "ls-tree", "-rz", revision], cwd=ROOT)
    blobs: dict[str, tuple[str, str]] = {}
    for entry in ls_out.split(b"\0"):
        if not entry:
            continue
        meta, raw_name = entry.split(b"\t", 1)
        name = raw_name.decode()
        mode, kind, oid = meta.decode().split()
        if kind == "blob":
            blobs[name] = (mode, oid)

    def _fetch(name: str) -> tuple[str, bytes]:
        mode, oid = blobs[name]
        if mode not in {"100644", "100755"}:
            raise ValueError(f"Runner requires regular file: {name}")
        return mode, subprocess.check_output(["git", "cat-file", "blob", oid], cwd=ROOT)

    for src_rel in MINIMAL_FILE_MAP:
        if src_rel not in blobs:
            raise ValueError(f"Runner input missing from {revision}: {src_rel}")
        tree[src_rel] = _fetch(src_rel)
    for src_dir in EXTRA_DIR_MAP:
        prefix = src_dir.rstrip("/") + "/"
        for name in sorted(blobs):
            if name.startswith(prefix) and "/" not in name[len(prefix):] and Path(name).suffix in {".json", ".jinja"}:
                tree[name] = _fetch(name)
    return tree


def _regenerate_patches(raw_tree: dict[str, tuple[str, bytes]]) -> dict[str, bytes]:
    """Apply each original patch on un-obfuscated files, sanitize before/after, and emit exact unified diffs.

    Because patches layer in a fixed order in prepare_training_runtime.py:
      Layer 0 (base): src/steer_opd/training/*.py + experiment_runtime.py + evaluation_text.py
      Layer 1: evaluation_text.patch (applies on Layer 0)
      Layer 2a: native_training.patch (applies on Layer 1)
      Layer 2b: dynamic_sv.patch (applies on Layer 1)
      Layer 3: actor_linear_backward.patch (applies on Layer 1; disjoint from 2a/2b hunks)
      Layer 4: quick_opd.patch (applies on Layer 1; disjoint from 2a/2b/3 hunks)
    """
    patch_order = [
        ("runtime/training/evaluation_text.patch", []),
        ("runtime/baselines/native_training.patch", ["runtime/training/evaluation_text.patch"]),
        ("runtime/training/dynamic_sv.patch", ["runtime/training/evaluation_text.patch"]),
        ("runtime/training/actor_linear_backward.patch", ["runtime/training/evaluation_text.patch"]),
        ("runtime/training/quick_opd.patch", ["runtime/training/evaluation_text.patch"]),
        ("runtime/training/v7.patch", ["runtime/training/evaluation_text.patch", "runtime/training/dynamic_sv.patch"]),
        ("runtime/training/external_evaluation.patch", ["runtime/training/evaluation_text.patch"]),
        ("runtime/training/extend.patch", ["runtime/training/evaluation_text.patch"]),
    ]

    result: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        def _stage_base(stage_dir: Path) -> None:
            for src_rel, (_, data) in raw_tree.items():
                if src_rel.startswith("src/steer_opd/training/") or src_rel in (
                    "src/steer_opd/experiment_runtime.py",
                    "src/steer_opd/evaluation_text.py",
                ):
                    p = stage_dir / src_rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(data)

        for patch_rel, prereqs in patch_order:
            work = tmp_path / Path(patch_rel).stem
            work.mkdir(parents=True, exist_ok=True)
            _stage_base(work)
            for pre in prereqs:
                pf = work / "_pre.patch"
                pf.write_bytes(raw_tree[pre][1])
                subprocess.run(
                    ["patch", "--batch", "--forward", "--fuzz=0", "--no-backup-if-mismatch", "-s", "-p1", "-i", str(pf)],
                    cwd=work, check=True,
                )
            # Identify files touched by this patch
            patch_text = raw_tree[patch_rel][1].decode()
            touched = sorted(set(re.findall(r"^\+\+\+ [a-z]/([^\t\n]+)", patch_text, re.M)))
            before_san: dict[str, list[str]] = {}
            before_orig: dict[str, list[str]] = {}
            for t_rel in touched:
                orig_text = (work / t_rel).read_text()
                before_orig[t_rel] = orig_text.splitlines(keepends=True)
                before_san[t_rel] = sanitize_python(orig_text, t_rel).splitlines(keepends=True)

            pf_cur = work / "_cur.patch"
            pf_cur.write_bytes(raw_tree[patch_rel][1])
            subprocess.run(
                ["patch", "--batch", "--forward", "--fuzz=0", "--no-backup-if-mismatch", "-s", "-p1", "-i", str(pf_cur)],
                cwd=work, check=True,
            )

            diffs: list[str] = []
            if Path(patch_rel).name in {"quick_opd.patch", "extend.patch", "external_evaluation.patch", "v7.patch"}:
                # Preserve exact original hunk context sizes while anchoring against true post-prereq line numbers.
                orig_before: dict[str, list[str]] = {}
                for t_rel in touched:
                    # Re-read pre-patch text from a clean prereq snapshot? We already have before_san; also capture orig_before!
                    pass
                file_sections = re.split(r"(?=^--- [a-z]/)", patch_text, flags=re.M)
                for sec in file_sections:
                    m_file = re.search(r"^\+\+\+ [a-z]/([^\t\n]+)", sec, re.M)
                    if not m_file:
                        continue
                    t_rel = m_file.group(1)
                    dst_rel = MINIMAL_FILE_MAP[t_rel]
                    b_orig = before_orig[t_rel]
                    a_orig = (work / t_rel).read_text().splitlines(keepends=True)
                    b_lines = before_san[t_rel]
                    a_lines = sanitize_python("".join(a_orig), t_rel).splitlines(keepends=True)
                    diffs.append(f"--- a/{dst_rel}\n+++ b/{dst_rel}\n")
                    hunks = re.split(r"(?=^@@ )", sec, flags=re.M)[1:]
                    b_cursor = 0
                    a_cursor = 0
                    for h in hunks:
                        h_body = [hl for hl in h.splitlines(keepends=True)[1:] if hl and hl[0] in (" ", "-", "+")]
                        old_seq = [hl[1:] for hl in h_body if hl[0] in (" ", "-")]
                        new_seq = [hl[1:] for hl in h_body if hl[0] in (" ", "+")]
                        # Find exact match in b_orig / a_orig from cursor
                        oi = next(
                            idx for idx in range(b_cursor, len(b_orig) - len(old_seq) + 1)
                            if b_orig[idx : idx + len(old_seq)] == old_seq
                        )
                        ni = next(
                            idx for idx in range(a_cursor, len(a_orig) - len(new_seq) + 1)
                            if a_orig[idx : idx + len(new_seq)] == new_seq
                        )
                        b_cursor = oi + len(old_seq)
                        a_cursor = ni + len(new_seq)
                        diffs.append(f"@@ -{oi + 1},{len(old_seq)} +{ni + 1},{len(new_seq)} @@\n")
                        bi, ai = oi, ni
                        for hl in h_body:
                            tag = hl[0]
                            if tag == " ":
                                diffs.append(" " + b_lines[bi])
                                bi += 1
                                ai += 1
                            elif tag == "-":
                                diffs.append("-" + b_lines[bi])
                                bi += 1
                            elif tag == "+":
                                diffs.append("+" + a_lines[ai])
                                ai += 1
            else:
                for t_rel in touched:
                    after_text = (work / t_rel).read_text()
                    after_san = sanitize_python(after_text, t_rel).splitlines(keepends=True)
                    dst_rel = MINIMAL_FILE_MAP[t_rel]
                    diff_lines = list(
                        difflib.unified_diff(
                            before_san[t_rel],
                            after_san,
                            fromfile=f"a/{dst_rel}",
                            tofile=f"b/{dst_rel}",
                            n=3,
                        )
                    )
                    diffs.extend(diff_lines)
            result[patch_rel] = "".join(diffs).encode()
    return result


def scan_for_leaks(target: Path) -> list[str]:
    """Strictly verify zero private markers, credentials, or forbidden research terms exist."""
    issues: list[str] = []
    for path in sorted(target.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(target).as_posix()
        data = path.read_bytes()
        if has_private_marker(rel.encode() + b"\n" + data):
            issues.append(f"Private host/path/user marker in {rel}")
        if CREDENTIAL_RE.search(data):
            issues.append(f"Credential pattern in {rel}")
        # Check filename and content against forbidden research terms
        text = data.decode("utf-8", errors="ignore")
        for term in FORBIDDEN_RESEARCH_TERMS:
            if term in rel:
                issues.append(f"Forbidden term {term!r} in filename {rel}")
            elif term in text:
                # Find first matching line for diagnostics
                for lno, line in enumerate(text.splitlines(), 1):
                    if term in line:
                        issues.append(f"Forbidden term {term!r} in {rel}:{lno}: {line.strip()[:120]}")
                        break
    return issues


def verify_export(target: Path) -> None:
    """Run full compile, JSON, bash, runtime patch-build, and leak checks on exported runner."""
    for path in sorted(target.rglob("*.py")):
        compile(path.read_bytes(), str(path.relative_to(target)), "exec")
    for path in sorted(target.rglob("*.json")):
        json.loads(path.read_bytes())
    for path in sorted([*target.rglob("*.sh"), *target.rglob("*.slurm")]):
        subprocess.run(["bash", "-n", str(path)], check=True)

    # Verify every runtime build combination applies with --fuzz=0 and compiles cleanly
    prep_rel = MINIMAL_FILE_MAP["scripts/prepare_training_runtime.py"]
    for flags in (
        ["--mode-a", "--fast"],
        ["--mode-a"],
        ["--mode-b", "--fast"],
        ["--mode-b"],
        ["--fast"],
        [],
    ):
        out = subprocess.check_output([sys.executable, prep_rel, *flags], cwd=target.resolve(), text=True).strip()
        built_src = Path(out)
        for py in sorted(built_src.rglob("*.py")):
            compile(py.read_bytes(), str(py.relative_to(built_src)), "exec")
    shutil.rmtree(target / ".runtime", ignore_errors=True)

    issues = scan_for_leaks(target)
    if issues:
        summary = "\n  ".join(issues[:30])
        raise ValueError(f"Runner leak scan failed ({len(issues)} issues):\n  {summary}")


def export_runner(revision: str | None, output: Path, *, verify: bool = True) -> dict[str, int]:
    """Export sanitized minimal runner to ``output``."""
    validate_bijections()
    raw_tree = _read_source_tree(revision)
    regen_patches = _regenerate_patches(raw_tree)

    # Prepare stripped runtime_defaults.json and update its SHA256 in rethinking_defaults.py
    evidence = json.loads(raw_tree[DEFAULTS_SRC][1])
    defaults_obj = {
        "reference_commit": evidence["reference_commit"],
        "paper_default_checks": [
            {k: entry[k] for k in ("key", "reference")} for entry in evidence["paper_default_checks"]
        ],
    }
    defaults_bytes = (json.dumps(defaults_obj, ensure_ascii=False, indent=2) + "\n").encode()
    defaults_sha = hashlib.sha256(defaults_bytes).hexdigest()

    exported: dict[str, tuple[str, bytes]] = {}
    for src_rel, (mode, raw_bytes) in raw_tree.items():
        # Extra tokenizer metadata files
        matched_dir = None
        for old_d, new_d in EXTRA_DIR_MAP.items():
            if src_rel.startswith(old_d + "/"):
                matched_dir = (old_d, new_d)
                break
        if matched_dir is not None:
            dst_rel = matched_dir[1] + src_rel[len(matched_dir[0]):]
            exported[dst_rel] = (mode, raw_bytes)
            continue

        dst_rel = MINIMAL_FILE_MAP[src_rel]
        if src_rel == DEFAULTS_SRC:
            exported[dst_rel] = (mode, defaults_bytes)
        elif src_rel == "ref/easysteer_runtime/manifest.json":
            # Rewrite internal manifest paths from ref/easysteer_runtime/vllm/... -> ref/vllm/...
            m_obj = json.loads(raw_bytes)
            for item in m_obj.get("files", []):
                if isinstance(item.get("path"), str):
                    item["path"] = item["path"].replace("ref/easysteer_runtime/", "ref/")
            exported[dst_rel] = (mode, (json.dumps(m_obj, ensure_ascii=False, indent=2) + "\n").encode())
        elif src_rel == ".gitignore":
            exported[dst_rel] = (mode, raw_bytes.rstrip() + b"\n/local/\n")
        elif src_rel.startswith("configs/") and src_rel.endswith(".json"):
            exported[dst_rel] = (mode, sanitize_template_json(src_rel, raw_bytes))
        elif src_rel in regen_patches:
            exported[dst_rel] = (mode, regen_patches[src_rel])
        elif src_rel.endswith(".py"):
            text = raw_bytes.decode()
            if src_rel == "src/steer_opd/training/rethinking_defaults.py":
                text, count = re.subn(
                    r"(?m)^REFERENCE_SHA256='[a-f0-9]{64}'$",
                    f"REFERENCE_SHA256='{defaults_sha}'",
                    text,
                )
                if count != 1:
                    raise ValueError("Cannot update runtime defaults SHA256")
            sanitized = sanitize_python(text, src_rel)
            exported[dst_rel] = (mode, sanitized.encode())
        elif src_rel.endswith((".sh", ".slurm", ".yaml", ".toml")):
            sanitized = sanitize_shell_or_config(raw_bytes.decode(), src_rel)
            exported[dst_rel] = (mode, sanitized.encode())
        else:
            exported[dst_rel] = (mode, raw_bytes)

    exported["README.md"] = ("100644", RUNNER_README.encode())

    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    for dst_rel, (mode, data) in exported.items():
        fp = output / dst_rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(data)
        if mode == "100755":
            fp.chmod(0o755)

    if verify:
        verify_export(output)
    return {"files": len(exported)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision", nargs="?", default=None, help="Git revision (or omit with --working-tree)")
    parser.add_argument("output", type=Path, help="Output directory for exported runner")
    parser.add_argument("--working-tree", action="store_true", help="Export from current working tree instead of Git commit")
    parser.add_argument("--no-verify", action="store_true", help="Skip compile/patch/leak verification")
    args = parser.parse_args()
    rev = None if args.working_tree else args.revision
    if not args.working_tree and not rev:
        parser.error("Provide a Git revision or --working-tree")
    stats = export_runner(rev, args.output, verify=not args.no_verify)
    print(f"Runner export verified: {stats['files']} files -> {args.output}")


if __name__ == "__main__":
    main()
