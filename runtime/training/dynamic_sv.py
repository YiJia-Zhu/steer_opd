"""Recompute a global teacher-space S-T direction from each training batch."""
from collections import defaultdict
import hashlib
import json
import math

import numpy as np
import torch

from steer_opd.easysteer_extraction import capture_budgets
from steer_opd.extraction import encode_answer
from steer_opd.generation_policy import REPETITION_DETECTION, presence_penalty, vllm_repetition_detection
from steer_opd.math_data import prompt_text
from steer_opd.resumable_core import ROOT


PROTOCOL = 'teacher_space_student_minus_teacher_reference_per_step_v1'
PROBE_PROTOCOL = 'teacher_space_clean_probe64_fused_ema_v3'
DEFAULT_REFERENCE_ROLLOUTS = 'outputs/step_1_rollout/teacher/teacher_rollouts.json'
DEFAULT_DAPO_REFERENCE_ROLLOUTS = 'outputs/step_1_rollout/dapo_teacher_16k_pp2_188_seed42/teacher_rollouts.json'


def reference_rollout_path(experiment, max_tokens):
    path = experiment.get('teacher_reference_rollouts')
    online = 'teacher_reference_sampling' in experiment or max_tokens is not None
    if 'teacher_reference_rollouts' in experiment:
        if not isinstance(path, str) or not path.strip():
            raise ValueError('teacher_reference_rollouts must be a nonempty path')
        if online:
            raise ValueError('Choose teacher_reference_rollouts or online reference sampling, not both')
    if online:
        return None
    if path:
        return path
    data_dir = str(experiment.get('input_data_dir') or experiment.get('training_input_data_dir') or '')
    if 'dapo' in data_dir.lower() and (ROOT / DEFAULT_DAPO_REFERENCE_ROLLOUTS).is_file():
        return DEFAULT_DAPO_REFERENCE_ROLLOUTS
    return DEFAULT_REFERENCE_ROLLOUTS


def _parse_reference_records(payload, path):
    text = payload.decode('utf-8').strip()
    if not text:
        raise ValueError(f'Expected a nonempty teacher rollout list: {path}')
    if text[0] == '[':
        records = json.loads(text)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(records, list) or not records:
        raise ValueError(f'Expected a nonempty teacher rollout list: {path}')
    return records


def load_reference_rollouts(path, *, expected_sha256=None, return_health=False):
    payload = (ROOT / path).read_bytes()
    sha256 = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f'Frozen teacher reference rollouts changed: {path}')
    records = _parse_reference_records(payload, path)

    rows = {}
    health = {}
    model_ids = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f'Invalid teacher rollout record: {path}')
        qid, question, answer, model_id = (record.get(key) for key in ('id', 'question', 'text', 'model_content_id'))
        if (not all(isinstance(value, str) for value in (qid, question, answer, model_id))
                or not qid or not question or not model_id or record.get('steering') is not False):
            raise ValueError(f'Invalid unsteered teacher rollout identity: {qid}')
        if qid in rows:
            raise ValueError(f'Duplicate teacher rollout question ID: {qid}')
        rows[qid] = (question, answer)
        fin = record.get('finish_reason')
        sr = record.get('stop_reason')
        health[qid] = (fin in (None, 'stop')) and (sr != 'repetition_detected')
        model_ids.add(model_id)
    if len(model_ids) != 1:
        raise ValueError(f'Teacher rollouts must come from a single checkpoint: {path}')
    model_id = model_ids.pop()
    if return_health:
        return rows, sha256, model_id, health
    return rows, sha256, model_id


def filter_passing_teacher_references(rollouts, questions, *, reference_health=None):
    """Identify training question IDs whose saved teacher rollout is normal-stop and correct (T+)."""
    from steer_opd.training.p0_protocol import graded_correct

    passing = []
    graded_any = False
    for row in questions:
        qid = row['id']
        if reference_health is not None and not reference_health.get(qid, True):
            continue
        gold = str(row.get('answer', row.get('gold', '')) or '').strip()
        if not gold or qid not in rollouts:
            continue
        graded_any = True
        _, answer_text = rollouts[qid]
        if graded_correct(answer_text, gold):
            passing.append(qid)
    if not graded_any or not passing:
        return None
    return sorted(passing)


def _verify_parse_and_grade_subprocess(ground_truth_boxed: str, model_output: str) -> str:
    """Subprocess math_verify parser + grader distinguishing 'correct', 'wrong', and 'invalid'."""
    from math_verify.grader import verify
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse

    gold_targets = (LatexExtractionConfig(),)
    pred_targets = (ExprExtractionConfig(), LatexExtractionConfig())
    extracted_gold = parse(ground_truth_boxed, gold_targets)
    extracted_pred = parse(model_output, pred_targets)
    if not extracted_gold or not extracted_pred:
        return 'invalid'
    for p in extracted_pred:
        if any(verify(g, p) for g in extracted_gold):
            return 'correct'
    return 'wrong'


def grade_answer_status(text, gold, *, timeout=10.0):
    """Classify a normally-terminated answer into 'correct', 'wrong', or 'invalid' (missing box / unparseable / error)."""
    from concurrent.futures import TimeoutError as FuturesTimeoutError
    from steer_opd.sft_baseline import final_boxed_answer
    from verl.utils.reward_score.math_verify import _get_pool

    answer = final_boxed_answer(text)
    if answer is None or not gold or not str(gold).strip():
        return 'invalid'
    ground_truth_boxed = '\\boxed{' + str(gold).strip() + '}'
    try:
        future = _get_pool().submit(_verify_parse_and_grade_subprocess, ground_truth_boxed, answer)
        return str(future.result(timeout=timeout))
    except (FuturesTimeoutError, Exception):
        return 'invalid'


def grade_inbatch_student_rollouts(rows, student_tokenizer, student_eos_ids, gold_by_qid, *,
                                   teacher_passing_qids=None, classify_wrong=False,
                                   rep_max_pattern_size=None):
    """Grade current training batch student rollouts on CPU to tag clean positive S+ (and optional S-) trajectories."""
    from steer_opd.training.p0_protocol import graded_correct, rollout_health

    t_pass = set(teacher_passing_qids) if teacher_passing_qids is not None else None
    n_eos = n_correct = n_pos = n_neg = n_invalid = n_rep = 0
    pos_qids = set()
    neg_qids = set()
    paired_pos_qids = set()
    all_qids = set()
    eos_set = set(student_eos_ids)
    for row in rows:
        qid = row['question_id']
        all_qids.add(qid)
        tokens = list(row['token_ids'])
        health = rollout_health(tokens, student_eos_ids, sampled_stop_id=row.get('sampled_stop_id'))
        is_eos = bool(health['normal_eos'])
        is_rep = bool(health['repeated_without_eos'])
        if not is_rep and rep_max_pattern_size is not None and int(rep_max_pattern_size) > int(REPETITION_DETECTION['max_pattern_size']):
            if repetitive_suffix_keep_length(
                tokens, eos_set, sampled_stop_id=row.get('sampled_stop_id'),
                max_pattern_size=int(rep_max_pattern_size),
            ) < len(tokens):
                is_rep = True
        n_eos += int(is_eos)
        n_rep += int(is_rep)
        gold = gold_by_qid.get(qid, '')
        is_neg = False
        if classify_wrong:
            if is_eos and not is_rep and gold and tokens:
                text = student_tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                status = grade_answer_status(text, gold)
                is_correct = status == 'correct'
                is_neg = status == 'wrong'
                if status == 'invalid':
                    n_invalid += 1
            else:
                is_correct = False
                n_invalid += 1
            is_pos = bool(is_eos and not is_rep and is_correct)
        else:
            if gold and tokens:
                text = student_tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                is_correct = bool(graded_correct(text, gold))
            else:
                is_correct = False
            is_pos = bool(is_eos and is_correct)
        n_correct += int(is_correct)
        t_ok = True if t_pass is None else (qid in t_pass)
        n_pos += int(is_pos)
        n_neg += int(is_neg)
        if is_pos:
            pos_qids.add(qid)
            if t_ok:
                paired_pos_qids.add(qid)
        if is_neg:
            neg_qids.add(qid)
        row['sv_student_positive'] = is_pos
        row['sv_student_negative'] = is_neg
        row['sv_student_normal_eos'] = is_eos
        row['sv_teacher_positive'] = t_ok
    stats = {
        'total': len(rows),
        'normal_eos': n_eos,
        'correct': n_correct,
        'positive': n_pos,
        'positive_questions': len(pos_qids),
        'paired_positive_questions': len(paired_pos_qids),
        'total_questions': len(all_qids),
        'repeated_without_eos': n_rep,
    }
    if classify_wrong:
        stats.update(
            negative=n_neg,
            invalid=n_invalid,
            negative_questions=len(neg_qids),
            mixed_questions=len(pos_qids & neg_qids),
        )
    return stats


def reference_text(rollouts, qid, question):
    try:
        cached_question, answer = rollouts[qid]
    except KeyError as exc:
        raise ValueError(f'Missing teacher rollout for question {qid}') from exc
    if cached_question != question:
        raise ValueError(f'Teacher rollout question text differs for {qid}')
    return answer


def reference_sampling(experiment, max_tokens):
    config = experiment.get('teacher_reference_sampling')
    if config is None:
        config = {'temperature': 1., 'top_p': 1., 'top_k': -1,
                  'presence_penalty': presence_penalty(experiment)}
    temperature, top_p, top_k = (config[key] for key in ('temperature', 'top_p', 'top_k'))
    if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
        raise ValueError('Teacher reference temperature must be in [0, 2]')
    if type(top_p) not in (int, float) or not 0 < top_p <= 1:
        raise ValueError('Teacher reference top_p must be in (0, 1]')
    if type(top_k) is not int or top_k < -1:
        raise ValueError('Teacher reference top_k must be -1, 0, or a positive integer')
    return {
        'n': 1, 'temperature': float(temperature), 'top_p': float(top_p), 'top_k': top_k,
        'presence_penalty': presence_penalty(config, require_explicit=True),
        'seed': 42, 'max_tokens': max_tokens, 'repetition_detection': dict(REPETITION_DETECTION),
    }


def group_rollouts(rows, *, batch_size, rollout_n):
    groups = defaultdict(list)
    for row in rows:
        groups[row['question_id']].append(row)
    if len(groups) != batch_size or any(len(group) != rollout_n for group in groups.values()):
        raise ValueError('Dynamic SV requires the expected number of rollouts for every current question')
    for group in groups.values():
        first = group[0]
        if any((r['question'], r['prompt_token_ids']) != (first['question'], first['prompt_token_ids'])
               for r in group):
            raise ValueError('Dynamic SV rollouts for one question have different prompts')
    return list(groups.values())


def generate_references(engine, codec, groups, sampling, *, max_model_len):
    """Generate exactly one unsteered teacher answer per distinct question."""
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    prompts = [group[0]['prompt_token_ids'] for group in groups]
    if any(not ids or len(ids) + sampling['max_tokens'] > max_model_len for ids in prompts):
        raise ValueError('Dynamic SV teacher reference exceeds the teacher context')
    allowed = codec.valid_ids if codec.valid_ids != list(range(codec.support_size)) else None
    params = SamplingParams(**{**sampling, 'repetition_detection': vllm_repetition_detection()},
                            stop_token_ids=sorted(codec.eos),
                            output_kind=RequestOutputKind.FINAL_ONLY, allowed_token_ids=allowed)
    outputs = engine.generate([{'prompt_token_ids': ids} for ids in prompts], params,
                              steering=False, use_tqdm=True)
    references = []
    for ids, output in zip(prompts, outputs, strict=True):
        if list(output.prompt_token_ids) != ids or len(output.outputs) != 1:
            raise ValueError('Dynamic SV reference generation changed the prompt or sample count')
        references.append(output.outputs[0].text)
    return references


def capture_answer_means(engine, tokenizer, student_tokenizer, groups, references, *,
                         layer, hidden_size, max_context_len, prefix_tokens=None,
                         positive_only=False, teacher_passing_qids=None,
                         teacher_mean_cache=None, strict_positive=False,
                         return_token_units=False, teacher_unit_cache=None):
    """Read student & saved teacher answers with answer-body (or prefix-capped) pooling.

    When `positive_only=True` and rows carry `sv_student_positive`, selects only clean positive
    student rollouts (`S+`) paired with passing saved teacher rollouts (`T+`), falling back to
    `sv_student_normal_eos` if the entire batch has zero positive rollouts. When
    `teacher_mean_cache` is provided, reuses previously captured teacher reference vectors.
    When `return_token_units=True`, also returns per-token unit vectors `[T_pos, H]` (bf16 CPU)
    in a parallel `paired_units` list for two-sided 1D-LDA kappa estimation.
    """
    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    has_pos_tags = positive_only and any(
        'sv_student_positive' in row for group in groups for row in group
    )
    if strict_positive and (not has_pos_tags or any(
            "sv_student_positive" not in row for group in groups for row in group)):
        raise ValueError("Contraction needs verified student outcomes")
    t_pass_set = set(teacher_passing_qids) if teacher_passing_qids is not None else None
    prefix_key = int(prefix_tokens) if prefix_tokens else None

    def _select_groups(flag_key):
        selected = []
        for group, reference in zip(groups, references, strict=True):
            qid = group[0].get('question_id')
            if has_pos_tags:
                if t_pass_set is not None and qid not in t_pass_set:
                    selected.append(None)
                    continue
                if not group[0].get('sv_teacher_positive', True):
                    selected.append(None)
                    continue
                chosen = [row for row in group if row.get(flag_key)]
                selected.append(chosen if chosen else None)
            else:
                selected.append(list(group))
        return selected

    selected_groups = _select_groups('sv_student_positive')
    if has_pos_tags and not strict_positive and not any(g is not None for g in selected_groups):
        if any('sv_student_normal_eos' in row for group in groups for row in group):
            selected_groups = _select_groups('sv_student_normal_eos')

    work = []
    paired_means = []
    paired_units = [] if return_token_units else None
    cached_teacher_for_group = {}
    cached_teacher_units_for_group = {}
    for group_index, (chosen, reference) in enumerate(zip(selected_groups, references, strict=True)):
        if not chosen:
            paired_means.append(None)
            if return_token_units:
                paired_units.append(None)
            continue
        qid = chosen[0].get('question_id')
        prompt = prompt_text(tokenizer, chosen[0]['question'], enable_thinking=False)
        student_texts = student_tokenizer.batch_decode(
            [row['source_token_ids'] for row in chosen],
            skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )
        cache_key = (qid, int(layer), prefix_key) if (teacher_mean_cache is not None and qid is not None) else None
        cached_t = teacher_mean_cache.get(cache_key) if cache_key is not None else None
        cached_tu = (teacher_unit_cache.get(cache_key)
                     if (return_token_units and teacher_unit_cache is not None and cache_key is not None)
                     else None)
        use_cached_t = cached_t is not None and (not return_token_units or cached_tu is not None)
        if use_cached_t:
            encodings = [encode_answer(tokenizer, prompt, answer, max_context_len) for answer in student_texts]
            usable = all(item['response_ids'] for item in encodings)
            paired_means.append([] if usable else None)
            if return_token_units:
                paired_units.append([] if usable else None)
            if usable:
                cached_teacher_for_group[group_index] = cached_t
                if return_token_units:
                    cached_teacher_units_for_group[group_index] = cached_tu
                for item in encodings:
                    resp_start = len(item['prompt_ids'])
                    resp_end = (min(len(item['input_ids']), resp_start + prefix_key)
                                if prefix_key else len(item['input_ids']))
                    tokens = item['input_ids'][:resp_end]
                    positions = list(range(resp_start, resp_end))
                    work.append((group_index, tokens, positions, None))
        else:
            encodings = [encode_answer(tokenizer, prompt, answer, max_context_len)
                         for answer in [*student_texts, reference]]
            usable = all(item['response_ids'] for item in encodings)
            paired_means.append([] if usable else None)
            if return_token_units:
                paired_units.append([] if usable else None)
            if usable:
                for idx_e, item in enumerate(encodings):
                    resp_start = len(item['prompt_ids'])
                    resp_end = (min(len(item['input_ids']), resp_start + prefix_key)
                                if prefix_key else len(item['input_ids']))
                    tokens = item['input_ids'][:resp_end]
                    positions = list(range(resp_start, resp_end))
                    store_key = cache_key if idx_e == len(encodings) - 1 else None
                    work.append((group_index, tokens, positions, store_key))
    if not work:
        return (paired_means, paired_units) if return_token_units else paired_means

    scheduler = engine.llm_engine.vllm_config.scheduler_config
    budgets = capture_budgets(sum(len(positions) for _, _, positions, _ in work),
                              hidden_size, 1, scheduler.max_num_batched_tokens)
    result = capture(engine, [{'prompt_token_ids': tokens} for _, tokens, _, _ in work],
                     max_tokens=1, layers=[layer], dtype='bfloat16', steering=False, seed=42,
                     repetition_detection=vllm_repetition_detection(),
                     per_prompt_selects=[SelectSpec(prompt_positions=positions) for _, _, positions, _ in work],
                     **budgets)
    if list(result.layer_ids) != [layer] or len(result.outputs) != len(work):
        raise ValueError('Dynamic SV capture returned the wrong layer or request count')
    for i, (group_index, tokens, positions, store_key) in enumerate(work):
        if (list(result.outputs[i].prompt_token_ids) != tokens or result.sample_positions(i) != positions
                or result.sample_token_ids(i) != [tokens[p] for p in positions]):
            raise ValueError('Dynamic SV capture returned a different prefix or token position')
        states = result.sample(i)[layer]
        if states.shape != (len(positions), hidden_size) or not torch.isfinite(states).all():
            raise ValueError('Dynamic SV capture returned invalid teacher activations')
        states_f = states.detach().cpu().float()
        mean_vec = states_f.mean(0)
        paired_means[group_index].append(mean_vec)
        if store_key is not None and teacher_mean_cache is not None:
            teacher_mean_cache[store_key] = mean_vec
        if return_token_units:
            norms = states_f.norm(dim=-1, keepdim=True)
            unit_vecs = (states_f / norms.clamp_min(1e-8)).to(torch.bfloat16)
            paired_units[group_index].append(unit_vecs)
            if store_key is not None and teacher_unit_cache is not None:
                teacher_unit_cache[store_key] = unit_vecs
    for group_index, cached_t in cached_teacher_for_group.items():
        paired_means[group_index].append(cached_t)
    if return_token_units:
        for group_index, cached_tu in cached_teacher_units_for_group.items():
            paired_units[group_index].append(cached_tu)
        return paired_means, paired_units
    return paired_means


def contraction_scale(plan, step, vectors, summary):
    """Bind D0 to the first pre-update batch; keep it across scorer restarts."""
    from steer_opd.resumable_core import atomic_json, read_json

    settings = plan['settings']
    gap = 0.0
    if vectors:
        t, s = vectors[settings['teacher_layer']]
        if min(t.norm().item(), s.norm().item()) > 1e-8:
            gap = (s / s.norm() - t / t.norm()).norm().item()
    path = ROOT / plan['output'] / 'metadata' / 'contraction_initial.json'
    if not path.exists():
        if step != 1:
            raise ValueError('Missing initial contraction calibration')
        atomic_json(path, dict(binding=plan['binding'], step=step, gap=gap))
    initial = read_json(path)
    d0 = initial['gap']
    if (initial['binding'] != plan['binding'] or initial['step'] != 1 or
            not 0 <= d0 <= 2.000001 or not 0 <= gap <= 2.000001):
        raise ValueError('Invalid contraction calibration')
    beta = gap ** 2 / (gap ** 2 + d0 ** 2) if min(gap, d0) > 1e-7 else 0.0
    summary.update(initial_gap=d0, current_gap=gap, contraction_beta=beta, injected=beta > 0)
    return beta


def lda_kappa_from_units(mu_t, mu_s, paired_units):
    """Estimate 1D two-sided pooled-variance LDA kappa on margin m = u_h . (u_t - u_s).

    Each usable question contributes equal weight to both the student and teacher mixture
    moments so questions with more passing rollouts do not dominate the variance estimate.
    """
    t = mu_t.detach().cpu().to(torch.float64)
    s = mu_s.detach().cpu().to(torch.float64)
    tn, sn = float(t.norm().item()), float(s.norm().item())
    stats = {'lda_kappa': 0.0, 'lda_delta_m': 0.0, 'lda_std_m_student': 0.0, 'lda_std_m_teacher': 0.0, 'lda_d_prime': 0.0}
    if not (math.isfinite(tn) and math.isfinite(sn)) or tn <= 1e-8 or sn <= 1e-8:
        return 0.0, stats
    chord = t / tn - s / sn  # u_t - u_s; positive m means closer to teacher prototype
    if float(chord.norm().item()) < 1e-8:
        return 0.0, stats
    valid = [u for u in paired_units if u is not None and len(u) >= 2]
    if not valid:
        return 0.0, stats

    t_m1, t_m2 = [], []
    s_m1, s_m2 = [], []
    for group_units in valid:
        tu = group_units[-1].detach().cpu().to(torch.float64)
        if tu.ndim != 2 or tu.shape[0] == 0:
            continue
        tm = tu @ chord
        s_roll_m1, s_roll_m2 = [], []
        for su in group_units[:-1]:
            su_d = su.detach().cpu().to(torch.float64)
            if su_d.ndim != 2 or su_d.shape[0] == 0:
                continue
            sm = su_d @ chord
            s_roll_m1.append(float(sm.mean().item()))
            s_roll_m2.append(float((sm * sm).mean().item()))
        if not s_roll_m1:
            continue
        t_m1.append(float(tm.mean().item()))
        t_m2.append(float((tm * tm).mean().item()))
        s_m1.append(sum(s_roll_m1) / len(s_roll_m1))
        s_m2.append(sum(s_roll_m2) / len(s_roll_m2))

    if not t_m1:
        return 0.0, stats
    mean_t = sum(t_m1) / len(t_m1)
    mean_s = sum(s_m1) / len(s_m1)
    var_t = max(0.0, sum(t_m2) / len(t_m2) - mean_t * mean_t)
    var_s = max(0.0, sum(s_m2) / len(s_m2) - mean_s * mean_s)
    var_pool = 0.5 * (var_t + var_s)
    delta_m = mean_t - mean_s
    stats.update(
        lda_delta_m=round(delta_m, 6),
        lda_std_m_student=round(math.sqrt(var_s), 6),
        lda_std_m_teacher=round(math.sqrt(var_t), 6),
    )
    if not (math.isfinite(delta_m) and math.isfinite(var_pool)) or delta_m <= 1e-8 or var_pool <= 1e-12:
        return 0.0, stats
    kappa = delta_m / var_pool
    if not math.isfinite(kappa) or kappa <= 0.0:
        return 0.0, stats
    stats['lda_kappa'] = round(kappa, 4)
    stats['lda_d_prime'] = round(delta_m / math.sqrt(var_pool), 4)
    return float(kappa), stats


_PAIR_OPERATORS = (
    'spherical_contraction',
    'deficit_slerp',
    'spherical_vmf_proto',
    'spherical_vmf_axis',
    'spherical_vmf_soft_axis',
    'spherical_vmf_lda_axis',
    'spherical_vmf_lda_proj_axis',
)


def history_displacement_from_means(s0_means, sk_means):
    """Compute V5.1 student historical displacement p_k = bar_s_k - bar_s_0 on common passing probe questions."""
    common = sorted(s0_means.keys() & sk_means.keys())
    if not common:
        return None, {'history_common_q': 0, 'history_p_norm': 0.0}
    m0 = torch.stack([s0_means[q].detach().cpu().float() for q in common]).mean(0)
    mk = torch.stack([sk_means[q].detach().cpu().float() for q in common]).mean(0)
    n0, nk = float(m0.norm().item()), float(mk.norm().item())
    if not (math.isfinite(n0) and math.isfinite(nk)) or n0 <= 1e-8 or nk <= 1e-8:
        return None, {'history_common_q': len(common), 'history_p_norm': 0.0}
    p_k = mk / nk - m0 / n0
    p_norm = float(p_k.norm().item())
    if not math.isfinite(p_norm) or p_norm <= 1e-8:
        return None, {'history_common_q': len(common), 'history_p_norm': 0.0}
    return p_k, {'history_common_q': len(common), 'history_p_norm': round(p_norm, 6)}


def direction_from_batch(paired_means, *, layer, operator, alpha, prev_direction=None, paired_units=None,
                         history_displacement=None):
    valid = [means for means in paired_means if means is not None]
    differences = [torch.stack(means[:-1]).mean(0) - means[-1] for means in valid]
    summary = {'usable_questions': len(differences), 'raw_direction_norm': 0., 'injected': False}
    is_pair_op = operator in _PAIR_OPERATORS
    if not differences:
        if prev_direction is not None and operator != "spherical_contraction":
            if is_pair_op and isinstance(prev_direction, tuple) and len(prev_direction) == 2:
                mu_t, mu_s = prev_direction[0].float(), prev_direction[1].float()
                if operator == 'spherical_vmf_lda_axis':
                    tn, sn = mu_t.norm().item(), mu_s.norm().item()
                    if math.isfinite(tn) and math.isfinite(sn) and tn > 1e-8 and sn > 1e-8 and alpha:
                        ut, us = mu_t / tn, mu_s / sn
                        chord_n = (us - ut).norm().item()
                        if math.isfinite(chord_n) and chord_n >= 1e-8:
                            cos_ts = max(-1.0, min(1.0, float(torch.dot(ut, us).item())))
                            summary.update(
                                raw_direction_norm=chord_n,
                                prototype_angle_deg=round(math.degrees(math.acos(cos_ts)), 3),
                                lda_kappa=round(tn, 4),
                                injected=True,
                                fallback_prev_direction=True,
                            )
                            return {layer: (mu_t, mu_s)}, summary
                    return {}, summary
                if operator == 'spherical_vmf_lda_proj_axis':
                    gn, tn = mu_t.norm().item(), mu_s.norm().item()
                    if math.isfinite(gn) and math.isfinite(tn) and gn > 1e-8 and tn > 1e-8 and alpha:
                        summary.update(
                            raw_direction_norm=gn,
                            prototype_angle_deg=round(math.degrees(tn), 3),
                            injected=True,
                            fallback_prev_direction=True,
                        )
                        return {layer: (mu_t, mu_s)}, summary
                    return {}, summary
                direction = mu_s - mu_t
                norm = direction.norm().item()
                if math.isfinite(norm) and norm >= 1e-8 and alpha:
                    summary.update(raw_direction_norm=norm, injected=True, fallback_prev_direction=True)
                    return {layer: (mu_t, mu_s)}, summary
            elif not is_pair_op and isinstance(prev_direction, torch.Tensor):
                direction = prev_direction.float()
                norm = direction.norm().item()
                if math.isfinite(norm) and norm >= 1e-8 and alpha:
                    summary.update(raw_direction_norm=norm, injected=True, fallback_prev_direction=True)
                    return {layer: direction / norm if operator == 'slerp' else direction * alpha}, summary
        return {}, summary
    direction = torch.stack(differences).mean(0)
    norm = direction.norm().item()
    if not math.isfinite(norm):
        raise ValueError('Nonfinite dynamic SV direction')
    summary.update(raw_direction_norm=norm, injected=bool(norm >= 1e-8 and alpha))
    if not summary['injected']:
        return {}, summary
    if is_pair_op:
        mu_t = torch.stack([means[-1] for means in valid]).mean(0)
        mu_s = mu_t + direction
        ut = mu_t / mu_t.norm().clamp_min(1e-8)
        us = mu_s / mu_s.norm().clamp_min(1e-8)
        cos_ts = max(-1.0, min(1.0, float(torch.dot(ut, us).item())))
        summary['prototype_angle_deg'] = round(math.degrees(math.acos(cos_ts)), 3)
        if operator in ('spherical_vmf_lda_axis', 'spherical_vmf_lda_proj_axis'):
            if paired_units is None:
                raise ValueError(f'{operator} requires paired_units from capture_answer_means(..., return_token_units=True)')
            kappa, lda_stats = lda_kappa_from_units(mu_t, mu_s, paired_units)
            summary.update(lda_stats)
            if kappa <= 0.0:
                summary['injected'] = False
                return {}, summary
            if operator == 'spherical_vmf_lda_axis':
                return {layer: (ut * kappa, us)}, summary
            # V5.1: keep V5 gate (g_k = u_t - u_s, kappa_LDA, theta) and orthogonalize rotation axis against p_k.
            g_k = ut - us
            g_norm = float(g_k.norm().item())
            theta = float(2.0 * math.atan2(float((us - ut).norm().item()), float((us + ut).norm().item())))
            if not math.isfinite(g_norm) or g_norm < 1e-8 or not math.isfinite(theta) or theta <= 1e-8:
                summary['injected'] = False
                return {}, summary
            if history_displacement is not None:
                p_k = history_displacement.detach().cpu().float()
                p_norm = float(p_k.norm().item())
            else:
                p_k = None
                p_norm = 0.0
            if p_k is None or not math.isfinite(p_norm) or p_norm <= 1e-8:
                r_k = g_k
                r_norm = g_norm
                summary.update(
                    history_mode='no_history_fallback_v5',
                    history_cos_pg=None,
                    history_r_over_g=1.0,
                    history_axis_angle_deg=0.0,
                )
            else:
                e_k = p_k / p_norm
                cos_pg = float(torch.dot(g_k / g_norm, e_k).item())
                r_k = g_k - float(torch.dot(g_k, e_k).item()) * e_k
                r_norm = float(r_k.norm().item())
                if not math.isfinite(r_norm) or r_norm <= 1e-8:
                    summary.update(
                        injected=False,
                        history_mode='zero_residual_skip',
                        history_cos_pg=round(cos_pg, 6),
                        history_r_over_g=0.0,
                        history_axis_angle_deg=90.0,
                    )
                    return {}, summary
                cos_gr = max(-1.0, min(1.0, float(torch.dot(g_k / g_norm, r_k / r_norm).item())))
                summary.update(
                    history_mode='projected',
                    history_cos_pg=round(cos_pg, 6),
                    history_r_over_g=round(r_norm / g_norm, 6),
                    history_axis_angle_deg=round(math.degrees(math.acos(cos_gr)), 3),
                )
            v_perp = -(r_k / r_norm)
            return {layer: (g_k * kappa, v_perp * theta)}, summary
        return {layer: (mu_t, mu_s)}, summary
    return {layer: direction / norm if operator == 'slerp' else direction * alpha}, summary


def per_question_directions_from_batch(groups, paired_means, *, layer, operator, alpha, shrinkage=0.5):
    """Compute per-question shrinkage-stabilized (S_q - T_q) SV directions (arXiv:2610.40998 Per-Sample Slerp)."""
    global_vecs, summary = direction_from_batch(paired_means, layer=layer, operator=operator, alpha=alpha)
    summary['per_question'] = True
    summary['shrinkage'] = float(shrinkage)
    if not summary['injected']:
        return {}, {}, summary
    valid_pairs = [(group[0]['question_id'], torch.stack(means[:-1]).mean(0) - means[-1])
                   for group, means in zip(groups, paired_means, strict=True) if means is not None]
    global_dir = torch.stack([d for _, d in valid_pairs]).mean(0)
    g_norm = float(global_dir.norm().item())
    g_unit = global_dir / g_norm
    vectors_by_qid = {}
    cos_list = []
    w = float(shrinkage)
    for qid, dq in valid_pairs:
        dq_norm = float(dq.norm().item())
        if not math.isfinite(dq_norm) or dq_norm < 1e-8:
            vectors_by_qid[qid] = global_vecs
            continue
        dq_unit = dq / dq_norm
        cos_list.append(float(torch.dot(dq_unit, g_unit).item()))
        if operator == 'slerp':
            blended = (1.0 - w) * dq_unit + w * g_unit
            b_norm = float(blended.norm().item())
            vectors_by_qid[qid] = {layer: blended / b_norm if b_norm >= 1e-8 else g_unit}
        else:
            blended = (1.0 - w) * dq + w * global_dir
            vectors_by_qid[qid] = {layer: blended * alpha}
    summary['mean_cos_question_vs_global'] = float(sum(cos_list) / len(cos_list)) if cos_list else None
    return vectors_by_qid, global_vecs, summary


def load_probe_set(path, *, expected_sha256=None):
    payload = (ROOT / path).read_bytes()
    sha256 = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f'Frozen SV probe set changed: {path}')
    data = json.loads(payload)
    items = data['items'] if isinstance(data, dict) and 'items' in data else data
    if not isinstance(items, list) or not items:
        raise ValueError(f'Expected a nonempty SV probe item list: {path}')
    seen = set()
    cleaned = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f'Invalid SV probe record: {path}')
        qid, question, gold = (item.get(k) for k in ('id', 'question', 'gold'))
        if not all(isinstance(v, str) and v.strip() for v in (qid, question, gold)):
            raise ValueError(f'SV probe record missing id, question, or gold: {qid}')
        if qid in seen:
            raise ValueError(f'Duplicate SV probe question ID: {qid}')
        seen.add(qid)
        cleaned.append({'id': qid, 'question': question, 'gold': gold})
    return cleaned, sha256


def load_probe_teacher_pools(path, *, layer, expected_sha256=None):
    raw_path = ROOT / path
    sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f'Frozen SV probe teacher pools changed: {path}')
    obj = torch.load(raw_path, map_location='cpu', weights_only=True)
    if isinstance(obj, dict) and 'teacher' in obj and isinstance(obj['teacher'], dict):
        obj = obj['teacher']
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f'Expected a nonempty probe teacher pool dict: {path}')
    pools = {}
    expected_ndim = None
    for qid, entry in obj.items():
        if entry is None:
            continue
        if isinstance(entry, torch.Tensor):
            vec = entry
        elif isinstance(entry, dict):
            key = layer if layer in entry else str(layer)
            if key not in entry:
                raise ValueError(f'Probe teacher pools missing layer {layer} for {qid}')
            vec = entry[key]
        else:
            raise ValueError(f'Unsupported probe teacher pool entry for {qid}')
        vec = vec.detach().cpu()
        if vec.ndim == 1:
            vec = vec.float()
            if vec.shape[0] < 1 or not torch.isfinite(vec).all():
                raise ValueError(f'Invalid 1D probe teacher vector for {qid}')
        elif vec.ndim == 2:
            if vec.dtype != torch.bfloat16:
                vec = vec.float()
            if vec.shape[0] < 1 or vec.shape[1] < 1 or not torch.isfinite(vec.float()).all():
                raise ValueError(f'Invalid 2D per-token probe teacher sequence for {qid}')
        else:
            raise ValueError(f'Invalid probe teacher tensor rank {vec.ndim} for {qid}')
        if expected_ndim is None:
            expected_ndim = vec.ndim
        elif vec.ndim != expected_ndim:
            raise ValueError(f'Mixed 1D and 2D probe teacher pool entries in {path}')
        pools[str(qid)] = vec
    if not pools:
        raise ValueError(f'No usable teacher pools found at layer {layer}: {path}')
    return pools, sha256


def build_probe_batch(train_batch, probe_items, *, step, base_seed, presence_penalty_val,
                      max_new_tokens=None, split_group=False):
    """Build a DataProto for the 64 clean probe questions matching train_batch's exact schema."""
    import numpy as np
    from steer_opd.generation_policy import PRESENCE_FIELD
    from steer_opd.training.rollout_seeds import MAX_NEW_TOKENS_FIELD, ROLLOUT_GROUP_FIELD, SEED_FIELD

    n = len(probe_items)
    non_tensors = {}
    template_keys = list(train_batch.non_tensor_batch.keys())
    for key in template_keys:
        sample = train_batch.non_tensor_batch[key]
        if key == 'raw_prompt':
            if sample.ndim == 2 and sample.shape[1] == 1:
                arr = np.empty((n, 1), dtype=object)
                for i, item in enumerate(probe_items):
                    arr[i, 0] = {'role': 'user', 'content': item['question']}
            else:
                arr = np.empty(n, dtype=object)
                for i, item in enumerate(probe_items):
                    arr[i] = [{'role': 'user', 'content': item['question']}]
            non_tensors[key] = arr
        elif key == 'data_source':
            non_tensors[key] = np.array(['steer_opd'] * n, dtype=object)
        elif key == 'ability':
            non_tensors[key] = np.array(['math'] * n, dtype=object)
        elif key == 'reward_model':
            arr = np.empty(n, dtype=object)
            for i in range(n):
                arr[i] = {'style': 'rule', 'ground_truth': ''}
            non_tensors[key] = arr
        elif key == 'extra_info':
            arr = np.empty(n, dtype=object)
            for i, item in enumerate(probe_items):
                arr[i] = {'question_id': item['id'], 'question': item['question'], 'split': 'sv_probe'}
            non_tensors[key] = arr
        elif key == 'uid':
            non_tensors[key] = np.array([f'sv_probe_s{step}_{i:03d}' for i in range(n)], dtype=object)
        elif key == SEED_FIELD:
            non_tensors[key] = np.full(n, int(base_seed), dtype=np.int64)
        elif key == PRESENCE_FIELD:
            non_tensors[key] = np.full(n, float(presence_penalty_val), dtype=np.float64)
        elif key == MAX_NEW_TOKENS_FIELD:
            non_tensors[key] = np.full(n, int(max_new_tokens), dtype=np.int64)
        elif key == ROLLOUT_GROUP_FIELD:
            non_tensors[key] = np.zeros(n, dtype=np.int64) if split_group else np.zeros(n, dtype=sample.dtype)
        else:
            if sample.dtype == object:
                arr = np.empty(n, dtype=object)
                for i in range(n):
                    arr[i] = sample[0]
                non_tensors[key] = arr
            else:
                non_tensors[key] = np.repeat(sample[:1], n, axis=0)
    probe_batch = type(train_batch).from_dict(non_tensors=non_tensors, meta_info=dict(train_batch.meta_info))
    return probe_batch


def grade_probe_rollouts(probe_items, probe_result, student_tokenizer, student_eos_ids):
    """Filter the 64 fused student probe rollouts on CPU to keep only clean normal_eos & correct answers."""
    from steer_opd.training.p0_protocol import graded_correct, rollout_health
    from steer_opd.training.rollout_logprobs import STOPPED_LENGTH_FIELD

    response = probe_result.batch['responses']
    width = response.shape[1]
    attention = probe_result.batch['attention_mask']
    generated = probe_result.batch['response_mask']
    stopped_lengths = probe_result.non_tensor_batch.get(STOPPED_LENGTH_FIELD)
    if len(response) != len(probe_items):
        raise ValueError(f'Probe rollout count {len(response)} != expected {len(probe_items)}')

    passing, fallback_eos = [], []
    n_eos = n_correct = n_rep = 0
    all_lens = []
    for i, item in enumerate(probe_items):
        length = int(attention[i, -width:].sum())
        tokens = response[i, :length].tolist()
        all_lens.append(length)
        stop_id = (tokens[-1] if (length and stopped_lengths is not None
                                  and stopped_lengths[i] == length and generated[i, length - 1])
                   else None)
        health = rollout_health(tokens, student_eos_ids, sampled_stop_id=stop_id)
        text = student_tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        correct = graded_correct(text, item['gold'])
        n_eos += int(health['normal_eos'])
        n_correct += int(correct)
        n_rep += int(health['repeated_without_eos'])
        rec = {'question_id': item['id'], 'question': item['question'], 'text': text, 'token_count': length}
        if health['normal_eos'] and correct:
            passing.append(rec)
        elif health['normal_eos']:
            fallback_eos.append(rec)

    stats = {
        'total': len(probe_items),
        'normal_eos': n_eos,
        'correct': n_correct,
        'passing': len(passing),
        'repeated_without_eos': n_rep,
        'mean_tokens_all': float(sum(all_lens) / len(all_lens)) if all_lens else 0.0,
        'mean_tokens_passing': float(sum(r['token_count'] for r in passing) / len(passing)) if passing else 0.0,
    }
    return {'passing': passing, 'fallback_eos': fallback_eos, 'stats': stats}


def capture_probe_student_means(engine, teacher_tokenizer, records, *, layer, hidden_size, max_context_len,
                                prefix_tokens=None):
    """Capture teacher-space answer-body (or length-matched prefix) means for clean passing student probes."""
    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    work = []
    for rec in records:
        prompt = prompt_text(teacher_tokenizer, rec['question'], enable_thinking=False)
        item = encode_answer(teacher_tokenizer, prompt, rec['text'], max_context_len)
        if item['response_ids']:
            resp_start = len(item['prompt_ids'])
            resp_end = min(len(item['input_ids']), resp_start + int(prefix_tokens)) if prefix_tokens else len(item['input_ids'])
            tokens = item['input_ids'][:resp_end]
            positions = list(range(resp_start, resp_end))
            work.append((rec['question_id'], tokens, positions))
    if not work:
        return {}

    scheduler = engine.llm_engine.vllm_config.scheduler_config
    budgets = capture_budgets(sum(len(positions) for _, _, positions in work),
                              hidden_size, 1, scheduler.max_num_batched_tokens)
    result = capture(engine, [{'prompt_token_ids': tokens} for _, tokens, _ in work],
                     max_tokens=1, layers=[layer], dtype='bfloat16', steering=False, seed=42,
                     repetition_detection=vllm_repetition_detection(),
                     per_prompt_selects=[SelectSpec(prompt_positions=positions) for _, _, positions in work],
                     **budgets)
    if list(result.layer_ids) != [layer] or len(result.outputs) != len(work):
        raise ValueError('Dynamic SV probe capture returned the wrong layer or request count')
    means = {}
    for i, (qid, tokens, positions) in enumerate(work):
        if (list(result.outputs[i].prompt_token_ids) != tokens or result.sample_positions(i) != positions
                or result.sample_token_ids(i) != [tokens[p] for p in positions]):
            raise ValueError('Dynamic SV probe capture returned a different prefix or token position')
        states = result.sample(i)[layer]
        if states.shape != (len(positions), hidden_size) or not torch.isfinite(states).all():
            raise ValueError('Dynamic SV probe capture returned invalid teacher activations')
        means[qid] = states.detach().cpu().float().mean(0)
    return means


def direction_from_probe(student_means, teacher_pools, *, layer, operator, alpha,
                         prev_direction=None, ema_beta=0.85, orth_axis=None):
    """Compute paired (S+ - T+) direction from clean probe rollouts with optional scale-axis projection and EMA."""
    paired_qids = [qid for qid in student_means if qid in teacher_pools]
    summary = {
        'usable_questions': len(paired_qids),
        'raw_direction_norm': 0.0,
        'pre_orth_direction_norm': 0.0,
        'cos_raw_vs_orth_axis': None,
        'ema_direction_norm': 0.0,
        'cos_raw_vs_prev': None,
        'ema_beta': float(ema_beta),
        'injected': False,
    }
    if paired_qids:
        diffs = [student_means[qid].float() - teacher_pools[qid].float() for qid in paired_qids]
        raw_dir = torch.stack(diffs).mean(0)
        pre_norm = float(raw_dir.norm().item())
        if not math.isfinite(pre_norm):
            raise ValueError('Nonfinite probe dynamic SV direction')
        summary['pre_orth_direction_norm'] = pre_norm
        if orth_axis is not None:
            u = orth_axis.detach().cpu().float()
            u_norm = float(u.norm().item())
            if not math.isfinite(u_norm) or u_norm < 1e-8 or u.shape != raw_dir.shape:
                raise ValueError('Invalid orthogonalization axis for dynamic SV')
            u = u / u_norm
            if pre_norm >= 1e-8:
                summary['cos_raw_vs_orth_axis'] = float(
                    torch.nn.functional.cosine_similarity(raw_dir.unsqueeze(0), u.unsqueeze(0)).item()
                )
            raw_dir = raw_dir - torch.dot(raw_dir, u) * u
        raw_norm = float(raw_dir.norm().item())
        if not math.isfinite(raw_norm):
            raise ValueError('Nonfinite orthogonalized probe dynamic SV direction')
        summary['raw_direction_norm'] = raw_norm
        if prev_direction is not None and ema_beta > 0.0:
            prev_f = prev_direction.float()
            prev_norm = float(prev_f.norm().item())
            if raw_norm >= 1e-8 and prev_norm >= 1e-8:
                summary['cos_raw_vs_prev'] = float(
                    torch.nn.functional.cosine_similarity(raw_dir.unsqueeze(0), prev_f.unsqueeze(0)).item()
                )
            direction = float(ema_beta) * prev_f + (1.0 - float(ema_beta)) * raw_dir
        else:
            direction = raw_dir
    elif prev_direction is not None:
        direction = prev_direction.float()
    else:
        return {}, None, summary

    norm = float(direction.norm().item())
    if not math.isfinite(norm):
        raise ValueError('Nonfinite EMA dynamic SV direction')
    summary['ema_direction_norm'] = norm
    summary['injected'] = bool(norm >= 1e-8 and alpha)
    if not summary['injected']:
        return {}, direction, summary
    if operator == 'deficit_slerp':
        src_keys = paired_qids or list(teacher_pools.keys())
        t_vecs = [(teacher_pools[qid].float().mean(0) if teacher_pools[qid].ndim == 2 else teacher_pools[qid].float())
                  for qid in src_keys]
        mu_t = torch.stack(t_vecs).mean(0)
        return {layer: (mu_t, mu_t + direction)}, direction, summary
    vec = direction / norm if operator == 'slerp' else direction * alpha
    return {layer: vec}, direction, summary


def load_probe_teacher_pools_multi(path, *, layers, expected_sha256=None):
    """Load pre-cached frozen teacher probe pools for one or more layers."""
    layers = [int(l) for l in layers]
    if not layers or len(set(layers)) != len(layers):
        raise ValueError(f'Expected unique nonempty probe layers, got {layers}')
    pools_by_layer = {}
    sha256 = None
    for layer in layers:
        pools_by_layer[layer], sha256 = load_probe_teacher_pools(
            path, layer=layer, expected_sha256=expected_sha256,
        )
    return pools_by_layer, sha256


def is_sequence_probe_pools(teacher_pools_by_layer):
    """Return True when probe teacher pools store 2D [L_T, H] per-token activations."""
    if not teacher_pools_by_layer:
        return False
    for layer_pools in teacher_pools_by_layer.values():
        for vec in layer_pools.values():
            return int(vec.ndim) == 2
    return False


def capture_probe_student_means_multi(engine, teacher_tokenizer, records, *, layers, hidden_size,
                                      max_context_len, prefix_tokens=None,
                                      teacher_pools_by_layer=None, close_tokens=256,
                                      return_teacher_means=False):
    """Capture teacher-space means for all target layers in ONE single forward pass.

    When `teacher_pools_by_layer` holds 2D `[L_T, H]` per-token teacher states, every passing
    online student rollout `q` is strictly length-matched to `k_eq = min(L_S, L_T)`:
      - If `prefix_tokens` is set (e.g. 512): computes Equal-Depth Open+Close50
        `0.5 * mean(0..min(prefix_tokens, k_eq)) + 0.5 * mean(k_eq - min(close_tokens, k_eq)..k_eq)`
        at identical positional slices on BOTH student and teacher.
      - If `prefix_tokens` is None: computes Equal-Depth Full-S+ `mean(0..k_eq)` on both.
    """
    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    layers = [int(l) for l in layers]
    seq_mode = is_sequence_probe_pools(teacher_pools_by_layer)
    matched_teacher = ({layer: {} for layer in layers}
                       if seq_mode else teacher_pools_by_layer)
    work = []
    for rec in records:
        qid = str(rec['question_id'])
        if seq_mode and any(qid not in teacher_pools_by_layer[l] for l in layers):
            continue
        prompt = prompt_text(teacher_tokenizer, rec['question'], enable_thinking=False)
        item = encode_answer(teacher_tokenizer, prompt, rec['text'], max_context_len)
        if not item['response_ids']:
            continue
        resp_start = len(item['prompt_ids'])
        if seq_mode:
            t_lens = {int(teacher_pools_by_layer[l][qid].shape[0]) for l in layers}
            t_dims = {int(teacher_pools_by_layer[l][qid].shape[1]) for l in layers}
            if len(t_lens) != 1 or t_dims != {int(hidden_size)}:
                raise ValueError(f'Inconsistent 2D probe teacher pool shape for {qid}')
            t_len = t_lens.pop()
            k_eq = min(len(item['response_ids']), t_len)
            if k_eq < 1:
                continue
            tokens = item['input_ids'][: resp_start + k_eq]
            if prefix_tokens:
                open_len = min(int(prefix_tokens), k_eq)
                c_len = min(int(close_tokens), k_eq) if (close_tokens and int(close_tokens) > 0) else 0
            else:
                open_len = k_eq
                c_len = 0
            if c_len > 0:
                selected_offsets = sorted(set(range(open_len)) | set(range(k_eq - c_len, k_eq)))
                positions = [resp_start + off for off in selected_offsets]
                for layer in layers:
                    t_seq = teacher_pools_by_layer[layer][qid]
                    matched_teacher[layer][qid] = (
                        0.5 * t_seq[:open_len].float().mean(0)
                        + 0.5 * t_seq[k_eq - c_len : k_eq].float().mean(0)
                    )
            else:
                positions = list(range(resp_start, resp_start + open_len))
                for layer in layers:
                    t_seq = teacher_pools_by_layer[layer][qid]
                    matched_teacher[layer][qid] = t_seq[:open_len].float().mean(0)
            work.append((qid, tokens, positions, open_len, c_len))
        else:
            resp_end = min(len(item['input_ids']), resp_start + int(prefix_tokens)) if prefix_tokens else len(item['input_ids'])
            tokens = item['input_ids'][:resp_end]
            positions = list(range(resp_start, resp_end))
            work.append((qid, tokens, positions, len(positions), 0))
    if not work:
        empty_means = {layer: {} for layer in layers}
        return (empty_means, matched_teacher) if return_teacher_means else empty_means

    scheduler = engine.llm_engine.vllm_config.scheduler_config
    budgets = capture_budgets(sum(len(positions) for _, _, positions, _, _ in work),
                              hidden_size, len(layers), scheduler.max_num_batched_tokens)
    result = capture(engine, [{'prompt_token_ids': tokens} for _, tokens, _, _, _ in work],
                     max_tokens=1, layers=layers, dtype='bfloat16', steering=False, seed=42,
                     repetition_detection=vllm_repetition_detection(),
                     per_prompt_selects=[SelectSpec(prompt_positions=positions) for _, _, positions, _, _ in work],
                     **budgets)
    if list(result.layer_ids) != layers or len(result.outputs) != len(work):
        raise ValueError('Dynamic SV multi-layer probe capture returned wrong layers or request count')
    means = {layer: {} for layer in layers}
    for i, (qid, tokens, positions, open_len, c_len) in enumerate(work):
        if (list(result.outputs[i].prompt_token_ids) != tokens or result.sample_positions(i) != positions
                or result.sample_token_ids(i) != [tokens[p] for p in positions]):
            raise ValueError('Dynamic SV multi-layer probe capture returned a different prefix or token position')
        sample = result.sample(i)
        for layer in layers:
            states = sample[layer]
            if states.shape != (len(positions), hidden_size) or not torch.isfinite(states).all():
                raise ValueError(f'Dynamic SV probe capture returned invalid activations at layer {layer}')
            s_f = states.detach().cpu().float()
            if c_len > 0:
                means[layer][qid] = 0.5 * s_f[:open_len].mean(0) + 0.5 * s_f[-c_len:].mean(0)
            else:
                means[layer][qid] = s_f.mean(0)
    return (means, matched_teacher) if return_teacher_means else means


def capture_probe_student_means_open_term(engine, teacher_tokenizer, records, *, layers, hidden_size,
                                          max_context_len, prefix_tokens=512, closing_tokens=48,
                                          eos_ids=()):
    """Capture BOTH Prefix-K opening means and Closing-M termination means in ONE teacher forward pass."""
    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    layers = [int(l) for l in layers]
    eos_set = set(eos_ids)
    work = []
    for rec in records:
        qid = str(rec['question_id'])
        prompt = prompt_text(teacher_tokenizer, rec['question'], enable_thinking=False)
        item = encode_answer(teacher_tokenizer, prompt, rec['text'], max_context_len)
        resp_clean = [tid for tid in item['response_ids'] if tid not in eos_set]
        rlen = len(resp_clean)
        if rlen < 1:
            continue
        resp_start = len(item['prompt_ids'])
        tokens = item['input_ids'][: resp_start + rlen]
        open_k = min(rlen, int(prefix_tokens)) if prefix_tokens else rlen
        term_k = min(rlen, int(closing_tokens)) if closing_tokens else rlen
        open_pos = list(range(resp_start, resp_start + open_k))
        term_pos = list(range(resp_start + rlen - term_k, resp_start + rlen))
        positions = sorted(set(open_pos) | set(term_pos))
        pos_to_idx = {p: idx for idx, p in enumerate(positions)}
        open_idx = [pos_to_idx[p] for p in open_pos]
        term_idx = [pos_to_idx[p] for p in term_pos]
        work.append((qid, tokens, positions, open_idx, term_idx))
    open_means = {layer: {} for layer in layers}
    term_means = {layer: {} for layer in layers}
    if not work:
        return open_means, term_means

    scheduler = engine.llm_engine.vllm_config.scheduler_config
    budgets = capture_budgets(sum(len(positions) for _, _, positions, _, _ in work),
                              hidden_size, len(layers), scheduler.max_num_batched_tokens)
    result = capture(engine, [{'prompt_token_ids': tokens} for _, tokens, _, _, _ in work],
                     max_tokens=1, layers=layers, dtype='bfloat16', steering=False, seed=42,
                     repetition_detection=vllm_repetition_detection(),
                     per_prompt_selects=[SelectSpec(prompt_positions=positions) for _, _, positions, _, _ in work],
                     **budgets)
    if list(result.layer_ids) != layers or len(result.outputs) != len(work):
        raise ValueError('Dynamic SV open+term probe capture returned wrong layers or request count')
    for i, (qid, tokens, positions, open_idx, term_idx) in enumerate(work):
        if (list(result.outputs[i].prompt_token_ids) != tokens or result.sample_positions(i) != positions
                or result.sample_token_ids(i) != [tokens[p] for p in positions]):
            raise ValueError('Dynamic SV open+term probe capture returned a different prefix or token position')
        sample = result.sample(i)
        for layer in layers:
            states = sample[layer]
            if states.shape != (len(positions), hidden_size) or not torch.isfinite(states).all():
                raise ValueError(f'Dynamic SV open+term probe capture returned invalid activations at layer {layer}')
            s_f = states.detach().cpu().float()
            open_means[layer][qid] = s_f[open_idx].mean(0)
            term_means[layer][qid] = s_f[term_idx].mean(0)
    return open_means, term_means


def build_tail_eos_gates(token_ids, eos_ids, *, tail_tokens=64):
    """Return (is_normal_eos, tail_gates) activating v_term on the last `tail_tokens` (INCLUDING EOS)
    strictly on trajectories that terminated normally with EOS. Truncated/looping rollouts stay False."""
    n = len(token_ids)
    if type(tail_tokens) is not int or tail_tokens < 1:
        raise ValueError('tail_tokens must be a positive integer')
    eos_set = set(eos_ids)
    is_normal_eos = bool(n > 0 and token_ids[-1] in eos_set)
    if not is_normal_eos:
        return False, [False] * n
    t_start = max(0, n - tail_tokens)
    return True, [pos >= t_start for pos in range(n)]


def load_orth_axes_multi(path, *, layers, key='all', expected_sha256=None):
    """Load pre-cached unit scale/nuisance axes per layer for orthogonal SV projection."""
    layers = [int(l) for l in layers]
    if not layers or len(set(layers)) != len(layers):
        raise ValueError(f'Expected unique nonempty layers for orth_axes, got {layers}')
    raw_path = ROOT / path
    sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f'Frozen SV orthogonalization axes changed: {path}')
    obj = torch.load(raw_path, map_location='cpu', weights_only=True)
    if isinstance(obj, dict) and key in obj and isinstance(obj[key], dict):
        obj = obj[key]
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f'Expected a nonempty orth_axes dict: {path}')
    axes = {}
    for layer in layers:
        k = layer if layer in obj else str(layer)
        if k not in obj or not isinstance(obj[k], torch.Tensor):
            raise ValueError(f'Orthogonalization axes missing tensor at layer {layer}: {path}')
        vec = obj[k].detach().cpu().float()
        norm = float(vec.norm().item())
        if vec.ndim != 1 or not torch.isfinite(vec).all() or norm < 1e-8:
            raise ValueError(f'Invalid orthogonalization axis at layer {layer}: {path}')
        axes[layer] = vec / norm
    return axes, sha256


def load_eqdepth_disc_directions(path, *, layers, expected_sha256=None):
    """Load strictly equal-depth (0..min(L_S, L_T)) cross-family discourse-boundary unit vectors per layer."""
    layers = [int(l) for l in layers]
    if not layers or len(set(layers)) != len(layers):
        raise ValueError(f'Expected unique nonempty layers for eqdepth_disc_bank, got {layers}')
    raw_path = ROOT / path
    sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f'Equal-depth discourse SV bank changed: {path}')
    obj = torch.load(raw_path, map_location='cpu', weights_only=True)
    if isinstance(obj, dict) and 'layers' in obj and isinstance(obj['layers'], dict):
        obj = obj['layers']
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f'Expected nonempty eqdepth_disc_bank dict: {path}')
    out = {}
    for layer in layers:
        k = layer if layer in obj else str(layer)
        if k not in obj or not isinstance(obj[k], dict) or 'v_disc_eq' not in obj[k]:
            raise ValueError(f'Equal-depth discourse SV bank missing v_disc_eq at layer {layer}: {path}')
        vec = obj[k]['v_disc_eq'].detach().cpu().float()
        norm = float(vec.norm().item())
        if vec.ndim != 1 or not torch.isfinite(vec).all() or norm < 1e-8:
            raise ValueError(f'Invalid v_disc_eq tensor at layer {layer}: {path}')
        out[layer] = vec / norm
    return out, sha256


def orthogonalize_disc_directions(disc_by_layer, open_vecs_by_layer):
    """Gram-Schmidt project equal-depth v_disc_eq orthogonal to the current step's online v_open per layer."""
    out = {}
    for layer, v_disc in disc_by_layer.items():
        if layer not in open_vecs_by_layer:
            out[layer] = v_disc
            continue
        v_open = open_vecs_by_layer[layer].detach().cpu().float()
        o_norm = float(v_open.norm().item())
        if o_norm < 1e-8:
            out[layer] = v_disc
            continue
        u_open = v_open / o_norm
        u_orth = v_disc - float(torch.dot(v_disc, u_open).item()) * u_open
        u_norm = float(u_orth.norm().item())
        if not math.isfinite(u_norm) or u_norm < 1e-8:
            raise ValueError(f'Degenerate orthogonalized v_disc_eq against online v_open at layer {layer}')
        out[layer] = u_orth / u_norm
    return out


def load_student_sv_direction(path, *, layer, operator, alpha, expected_sha256=None):
    """Load pre-cached student-space (T+ - S+) steering direction at target student layer."""
    raw_path = ROOT / path
    sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f'Frozen student SV bank changed: {path}')
    obj = torch.load(raw_path, map_location='cpu', weights_only=True)
    if isinstance(obj, dict) and 'directions' in obj and isinstance(obj['directions'], dict):
        obj = obj['directions']
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f'Expected nonempty student SV directions dict: {path}')
    key = int(layer) if int(layer) in obj else str(int(layer))
    if key not in obj or not isinstance(obj[key], torch.Tensor):
        raise ValueError(f'Student SV missing tensor at layer {layer}: {path}')
    vec = obj[key].detach().cpu().float()
    norm = float(vec.norm().item())
    if vec.ndim != 1 or not torch.isfinite(vec).all() or norm < 1e-8:
        raise ValueError(f'Invalid student SV tensor at layer {layer}: {path}')
    if not alpha:
        return {}, sha256
    out_vec = vec / norm if operator == 'slerp' else vec * float(alpha)
    return {int(layer): out_vec}, sha256


def direction_from_probe_multi(student_means_by_layer, teacher_pools_by_layer, *, layers, operator, alpha,
                               prev_directions=None, ema_beta=0.85, orth_axes_by_layer=None):
    """Compute paired (S+ - T+) EMA directions independently for each layer in layers."""
    layers = [int(l) for l in layers]
    prev_directions = prev_directions or {}
    orth_axes_by_layer = orth_axes_by_layer or {}
    vectors = {}
    new_ema = {}
    per_layer = {}
    for layer in layers:
        vecs_l, ema_l, sum_l = direction_from_probe(
            student_means_by_layer.get(layer, {}), teacher_pools_by_layer[layer],
            layer=layer, operator=operator, alpha=alpha,
            prev_direction=prev_directions.get(layer), ema_beta=ema_beta,
            orth_axis=orth_axes_by_layer.get(layer),
        )
        vectors.update(vecs_l)
        if ema_l is not None:
            new_ema[layer] = ema_l
        per_layer[str(layer)] = sum_l
    first = per_layer[str(layers[0])]
    summary = {
        'layers': layers,
        'usable_questions': first['usable_questions'],
        'ema_beta': float(ema_beta),
        'injected': bool(vectors),
        'per_layer': per_layer,
    }
    return vectors, new_ema, summary


def pack_bool_gates(gates):
    """Compact bit-packed hex string for a 1D boolean gate sequence."""
    arr = np.asarray(gates, dtype=np.uint8)
    if arr.ndim != 1 or ((arr != 0) & (arr != 1)).any():
        raise ValueError('pack_bool_gates expects a 1D boolean sequence')
    return np.packbits(arr).tobytes().hex()


def unpack_bool_gates(hex_str, length):
    """Unpack bit-packed hex string back to exact-length list[bool]."""
    if not isinstance(hex_str, str) or type(length) is not int or length < 0:
        raise ValueError('Invalid packed boolean gate arguments')
    expected_bytes = (length + 7) // 8
    raw = bytes.fromhex(hex_str)
    if len(raw) != expected_bytes:
        raise ValueError(f'Packed gate byte length mismatch: {len(raw)} vs {expected_bytes}')
    if length == 0:
        return []
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[:length]
    return [bool(x) for x in bits.tolist()]


def student_h16_from_top_logprobs(top_logps):
    """Conditional Top-16 entropy (nats) per student token from raw Top-16 logprobs [N, 16]."""
    lp = torch.as_tensor(top_logps, dtype=torch.float32)
    if lp.ndim != 2 or lp.shape[1] != 16:
        raise ValueError(f'Expected [N, 16] student Top-16 logprobs, got {tuple(lp.shape)}')
    if lp.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)
    probs = torch.softmax(lp, dim=-1)
    h16 = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
    return h16.detach().cpu().numpy().astype(np.float64)


MATH_CONTENT_BYTES = frozenset(b'0123456789=+-/^\\')


def is_math_content_bytes(raw_bytes):
    """Return True if raw UTF-8 token bytes contain ASCII digits, arithmetic signs/operators, or LaTeX backslash."""
    return any(b in MATH_CONTENT_BYTES for b in raw_bytes)


def build_low_entropy_teacher_gates(alignment, student_h16, teacher_eos_ids, *, quantile,
                                    teacher_raw_bytes=None, protect_math_tokens=False,
                                    max_student_pos=None):
    """Build per-teacher-token boolean gates that steer ONLY low-entropy routine/style spans
    (student H16 <= per-trajectory quantile) and leave top-(1-q) high-entropy reasoning forks,
    optional math/digit/LaTeX spans, unaligned spans, optional periodic loop suffixes
    (s_lo >= max_student_pos), and any EOS tokens unsteered (gate=False).
    """
    if type(quantile) not in (int, float) or not 0.0 < float(quantile) < 1.0:
        raise ValueError('low_entropy_quantile must lie strictly in (0, 1)')
    if protect_math_tokens and teacher_raw_bytes is None:
        raise ValueError('protect_math_tokens=True requires teacher_raw_bytes lookup table')
    teacher_ids = alignment['native_response_ids']['teacher']
    n_teacher = len(teacher_ids)
    h_arr = np.asarray(student_h16, dtype=np.float64)
    if h_arr.shape != (len(alignment['source_token_ids']),):
        raise ValueError('student_h16 length does not match source_token_ids')
    if n_teacher == 0:
        return []

    max_s = None if max_student_pos is None else int(max_student_pos)
    eos_set = set(teacher_eos_ids)
    valid_units = []
    for u in alignment['units']:
        if not u.get('valid'):
            continue
        s_lo, s_hi = u['ranges']['student']
        t_lo, t_hi = u['ranges']['teacher']
        if s_hi <= s_lo or t_hi <= t_lo:
            continue
        if max_s is not None and s_lo >= max_s:
            continue
        if any(teacher_ids[t] in eos_set for t in range(t_lo, t_hi)):
            continue
        h_span = float(h_arr[s_lo:s_hi].max())
        if not math.isfinite(h_span):
            continue
        is_math = False
        if protect_math_tokens:
            span_bytes = b''.join(teacher_raw_bytes[int(teacher_ids[t])] for t in range(t_lo, t_hi))
            is_math = is_math_content_bytes(span_bytes)
        valid_units.append((t_lo, t_hi, h_span, is_math))

    gates = [False] * n_teacher
    if len(valid_units) < 2:
        return gates

    span_entropies = np.array([h for _, _, h, _ in valid_units], dtype=np.float64)
    threshold = float(np.quantile(span_entropies, float(quantile)))
    for t_lo, t_hi, h_span, is_math in valid_units:
        if h_span <= threshold and not is_math:
            for t in range(t_lo, t_hi):
                gates[t] = True

    for idx, tid in enumerate(teacher_ids):
        if tid in eos_set:
            gates[idx] = False
    return gates


def build_low_entropy_student_gates(student_token_ids, student_h16, student_eos_ids, *, quantile,
                                    student_raw_bytes=None, protect_math_tokens=False,
                                    max_student_pos=None):
    """Build per-student-token boolean gates that steer ONLY low-entropy routine/style tokens
    and leave top-(1-q) high-entropy reasoning forks, optional math tokens, optional periodic loop
    suffixes (idx >= max_student_pos), and EOS unsteered.
    """
    if type(quantile) not in (int, float) or not 0.0 < float(quantile) < 1.0:
        raise ValueError('low_entropy_quantile must lie strictly in (0, 1)')
    if protect_math_tokens and student_raw_bytes is None:
        raise ValueError('protect_math_tokens=True requires student_raw_bytes lookup table')
    n = len(student_token_ids)
    h_arr = np.asarray(student_h16, dtype=np.float64)
    if h_arr.shape != (n,):
        raise ValueError('student_h16 length does not match student_token_ids')
    if n == 0:
        return []
    max_s = None if max_student_pos is None else int(max_student_pos)
    eos_set = set(student_eos_ids)
    valid = []
    for idx, tid in enumerate(student_token_ids):
        if max_s is not None and idx >= max_s:
            continue
        if tid in eos_set:
            continue
        hv = float(h_arr[idx])
        if not math.isfinite(hv):
            continue
        is_math = is_math_content_bytes(student_raw_bytes[int(tid)]) if protect_math_tokens else False
        valid.append((idx, hv, is_math))
    gates = [False] * n
    if len(valid) < 2:
        return gates
    threshold = float(np.quantile(np.array([hv for _, hv, _ in valid], dtype=np.float64), float(quantile)))
    for idx, hv, is_math in valid:
        if hv <= threshold and not is_math:
            gates[idx] = True
    return gates


def build_apply_gates(token_ids, eos_ids, *, apply_prefix_tokens=None, precomputed_gates=None):
    """Build per-prediction boolean steering gates for teacher scoring.

    When both apply_prefix_tokens and precomputed_gates are None, returns [True] * len(token_ids)
    (legacy full-sequence). When precomputed_gates (e.g. Low-H_S Gate) or apply_prefix_tokens = K
    is provided, restricts steering accordingly and strictly forces gate=False on any EOS token.
    """
    n = len(token_ids)
    if precomputed_gates is not None:
        if len(precomputed_gates) != n or any(type(x) is not bool for x in precomputed_gates):
            raise ValueError('precomputed_gates must be a list[bool] matching len(token_ids)')
        gates = list(precomputed_gates)
    else:
        gates = [True] * n
    if apply_prefix_tokens is not None:
        if type(apply_prefix_tokens) is not int or apply_prefix_tokens < 1:
            raise ValueError('apply_prefix_tokens must be a positive integer or None')
        for i in range(min(apply_prefix_tokens, n), n):
            gates[i] = False
    if precomputed_gates is not None or apply_prefix_tokens is not None:
        eos_set = set(eos_ids)
        for i, tid in enumerate(token_ids):
            if tid in eos_set:
                gates[i] = False
    return gates


def build_student_style_mask(alignment, teacher_style_gates):
    """Project per-teacher-token boolean style gates onto aligned native student token positions."""
    n_student = len(alignment['source_token_ids'])
    n_teacher = len(alignment['native_response_ids']['teacher'])
    if len(teacher_style_gates) != n_teacher:
        raise ValueError('teacher_style_gates length does not match native teacher response length')
    mask = [False] * n_student
    for u in alignment['units']:
        if not u.get('valid'):
            continue
        s_lo, s_hi = u['ranges']['student']
        t_lo, t_hi = u['ranges']['teacher']
        if s_hi <= s_lo or t_hi <= t_lo:
            continue
        if all(teacher_style_gates[t] for t in range(t_lo, t_hi)):
            for s_idx in range(s_lo, s_hi):
                mask[s_idx] = True
    return mask


def apply_zeroleak_sv_offload(teacher_signal, steered_mean, teacher_mean, valid_mask, style_mask, *, gamma):
    """Zero-KV-leakage sign-preserving SV style offloading on style-gated spans only.

    Spans outside style_mask (all high-entropy reasoning forks, protected math tokens, and EOS)
    retain 100% exact unsteered teacher_signal with zero KV/GDN state leakage. On style_mask spans,
    when smooth full-sequence SV steering shifts teacher logprob toward closing the gap A0
    (i.e. A0 * dSV < 0), |A0| is shrunk toward 0 by gamma * |dSV| without ever crossing zero.
    """
    if gamma is None or float(gamma) <= 0.0:
        return teacher_signal
    smask = valid_mask.bool() & torch.as_tensor(style_mask, dtype=torch.bool, device=teacher_signal.device)
    if not smask.any():
        return teacher_signal
    out = teacher_signal.clone()
    dsv = (steered_mean - teacher_mean)[smask]
    a0 = out[smask]
    sgn = torch.sign(a0)
    relief = torch.clamp(-sgn * dsv, min=0.0)
    out[smask] = sgn * torch.clamp(a0.abs() - float(gamma) * relief, min=0.0)
    return out


def apply_kv_steered_sv_tangent_calibration(
    steered_signal, raw_teacher_mean, student_mean, valid_mask, style_mask, *, gamma, err_floor=2.0
):
    """KV-steered cross-family SV-tangent advantage calibration (arXiv:2610.40998 unified with V4-1b).

    Primary pass `steered_signal` = mean_span(log pi_T^steer) - mean_span(log pi_S) already aligns the
    teacher KV cache on Low-H_S tokens, so all High-H_S mathematical reasoning forks and EOS (outside
    style_mask) receive 100% KV-aligned 35B teacher supervision.

    Inside style_mask (Low-H_S non-EOS tokens), using dSV = mean_span(log pi_T^steer - log pi_T^raw):
      1. Severe math-error protection: if A_steer < -err_floor (confident student arithmetic mistake),
         preserve A_steer 100%.
      2. One-sided alignment guard: if -sign(A_raw) * dSV <= 0 (opening SV accidentally widened the
         discrepancy, e.g. pushing late concluding tokens further negative), revert local target to A_raw.
      3. Sign-preserving SV-tangent offloading: otherwise extrapolate the cross-family SV relief by
         (1 + gamma) * (-sign(A_raw) * dSV) without ever crossing zero.
    """
    if gamma is None or float(gamma) <= 0.0:
        return steered_signal
    smask = valid_mask.bool() & torch.as_tensor(style_mask, dtype=torch.bool, device=steered_signal.device)
    if not smask.any():
        return steered_signal
    out = steered_signal.clone()
    a_steered = out[smask]
    a_raw = (raw_teacher_mean - student_mean)[smask]
    dsv = a_steered - a_raw
    sgn_raw = torch.sign(a_raw)
    relief = -sgn_raw * dsv
    severe_err = a_steered < -float(err_floor)
    aligned_relief = relief > 0.0
    extrapolated = sgn_raw * torch.clamp(
        a_raw.abs() - (1.0 + float(gamma)) * torch.clamp(relief, min=0.0), min=0.0
    )
    out[smask] = torch.where(severe_err, a_steered, torch.where(aligned_relief, extrapolated, a_raw))
    return out


FROZEN_CF_PROTOCOL = 'teacher_space_frozen_clean64_crossfamily_v5'
VALID_SV_VARIANTS = ('open', 'close', 'spta', 'disc', 'bicomp_bnd', 'bicomp_all', 'bicomp_def', 'bicomp_spta_late')
LATE_DISC_MIN_POSITION = 2560


def load_frozen_crossfamily_bank(path, *, layers, expected_sha256=None):
    """Load pre-verified 64/64 clean paired (S0+ - T0+) cross-family bank (open, close, spta, disc)."""
    layers = [int(l) for l in layers]
    if not layers or len(set(layers)) != len(layers):
        raise ValueError(f'Expected unique nonempty layers for frozen crossfamily bank, got {layers}')
    raw_path = ROOT / path
    sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f'Frozen cross-family SV bank changed: {path}')
    obj = torch.load(raw_path, map_location='cpu', weights_only=True)
    if isinstance(obj, dict) and 'layers' in obj and isinstance(obj['layers'], dict):
        obj = obj['layers']
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f'Expected nonempty frozen cross-family bank dict: {path}')
    req_keys = ('v_open', 'mu_t_open', 'mu_s_open', 'v_close', 'v_close_orth', 'mu_t_close', 'mu_s_close',
                'v_spta', 'mu_t_spta', 'mu_s_spta', 'v_disc', 'v_disc_orth', 'mu_t_disc', 'mu_s_disc')
    out = {}
    for layer in layers:
        k = layer if layer in obj else str(layer)
        if k not in obj or not isinstance(obj[k], dict):
            raise ValueError(f'Frozen cross-family bank missing layer {layer}: {path}')
        entry = obj[k]
        layer_dict = {}
        for rk in req_keys:
            if rk not in entry or not isinstance(entry[rk], torch.Tensor):
                raise ValueError(f'Frozen cross-family bank missing {rk} at layer {layer}: {path}')
            vec = entry[rk].detach().cpu().float()
            if vec.ndim != 1 or not torch.isfinite(vec).all() or float(vec.norm().item()) < 1e-8:
                raise ValueError(f'Invalid tensor {rk} at layer {layer}: {path}')
            layer_dict[rk] = vec / float(vec.norm().item()) if rk.startswith('v_') else vec
        out[layer] = layer_dict
    return out, sha256


def build_discourse_boundary_teacher_gates(teacher_token_ids, teacher_eos_ids, teacher_raw_bytes, *,
                                           min_position=0, newline_only=False):
    """Build structural discourse-boundary boolean gates (excluding EOS).

    When newline_only=True and min_position > 0 (e.g. bicomp_spta_late), activates strictly on the first
    token immediately after a newline once sequence depth reaches min_position (long-context KV drift regime),
    protecting early productive self-verification and decimal numbers.
    """
    n = len(teacher_token_ids)
    if n == 0:
        return []
    eos_set = set(teacher_eos_ids)
    gates = [False] * n
    start_idx = max(0, int(min_position))
    for idx in range(start_idx, n):
        tid = int(teacher_token_ids[idx])
        if tid in eos_set:
            continue
        prev1 = teacher_raw_bytes[int(teacher_token_ids[idx - 1])] if idx > 0 else b'\n'
        if newline_only:
            if b'\n' in prev1:
                gates[idx] = True
        else:
            prev2 = teacher_raw_bytes[int(teacher_token_ids[idx - 2])] if idx > 1 else b''
            if b'\n' in prev1 or b'.' in prev1 or b'\n' in prev2:
                gates[idx] = True
    return gates


def apply_style_anchor_regularization(teacher_signal, student_tok_logps, anchor_tok_logps, valid_mask, style_mask, *, coef):
    """Apply cross-family SV-gate-restricted student initialization anchor:
    A_t <- A_t - coef * m_cf(t) * (log pi_theta(y_t) - log pi_S0(y_t)).
    Pure mathematical reasoning forks outside style_mask receive zero anchor penalty.
    """
    if coef is None or float(coef) <= 0.0:
        return teacher_signal
    smask = valid_mask.bool() & torch.as_tensor(style_mask, dtype=torch.bool, device=teacher_signal.device)
    if not smask.any():
        return teacher_signal
    out = teacher_signal.clone()
    drift = student_tok_logps.detach().to(out.dtype)[smask] - anchor_tok_logps.detach().to(out.dtype)[smask]
    out[smask] = out[smask] - float(coef) * drift
    return out


def frozen_crossfamily_vectors(bank_by_layer, *, variant, operator, alpha, disc_alpha=None):
    """Materialize single-component or bi-component steering vectors from a loaded frozen clean-64 bank."""
    if variant not in VALID_SV_VARIANTS:
        raise ValueError(f'Unknown frozen cross-family SV variant: {variant}')
    layers = sorted(int(l) for l in bank_by_layer)
    if not alpha:
        return {}, None, {'protocol': FROZEN_CF_PROTOCOL, 'variant': variant, 'layers': layers, 'injected': False}

    def _single_component(tag, op, strength):
        v_key = f'v_{tag}'
        mt_key = 'mu_t_disc' if tag == 'disc_orth' else f'mu_t_{tag}'
        ms_key = 'mu_s_disc' if tag == 'disc_orth' else f'mu_s_{tag}'
        out = {}
        for layer in layers:
            d = bank_by_layer[layer]
            if op == 'deficit_slerp':
                raw_diff = d[ms_key] - d[mt_key]
                if tag == 'disc_orth':
                    proj_len = float(torch.dot(raw_diff, d['v_disc_orth']).item())
                    raw_diff = max(proj_len, 1e-6) * d['v_disc_orth']
                out[layer] = (d[mt_key], d[mt_key] + raw_diff)
            elif op == 'slerp':
                out[layer] = d[v_key]
            else:
                raw_diff = d[ms_key] - d[mt_key]
                if tag == 'disc_orth':
                    proj_len = float(torch.dot(raw_diff, d['v_disc_orth']).item())
                    raw_diff = max(proj_len, 1e-6) * d['v_disc_orth']
                out[layer] = raw_diff * float(strength)
        return out

    if not variant.startswith('bicomp'):
        vecs = _single_component(variant, operator, alpha)
        return vecs, None, {
            'protocol': FROZEN_CF_PROTOCOL, 'variant': variant, 'layers': layers,
            'operator': operator, 'alpha': float(alpha), 'injected': bool(vecs),
        }

    if disc_alpha is None or not float(disc_alpha) > 0.0:
        raise ValueError('Bi-component frozen cross-family SV requires positive disc_alpha')
    eff_op = 'deficit_slerp' if variant == 'bicomp_def' else operator
    if variant == 'bicomp_spta_late':
        comp1_vecs = _single_component('spta', eff_op, alpha)
        comp2_vecs = {}
        for layer in layers:
            d = bank_by_layer[layer]
            v_base = d['v_spta']
            u_orth = d['v_disc'] - float(torch.dot(d['v_disc'], v_base).item()) * v_base
            u_norm = float(u_orth.norm().item())
            if not math.isfinite(u_norm) or u_norm < 1e-8:
                raise ValueError(f'Degenerate orthogonalized v_disc against v_spta at layer {layer}')
            v_orth = u_orth / u_norm
            if eff_op == 'slerp':
                comp2_vecs[layer] = v_orth
            else:
                raw_diff = d['mu_s_disc'] - d['mu_t_disc']
                proj_len = max(float(torch.dot(raw_diff, v_orth).item()), 1e-6)
                comp2_vecs[layer] = (proj_len * v_orth) * float(disc_alpha)
    else:
        comp1_vecs = _single_component('open', eff_op, alpha)
        comp2_vecs = _single_component('disc_orth', eff_op, disc_alpha)
    second = (eff_op, comp2_vecs, eff_op, float(disc_alpha))
    return comp1_vecs, second, {
        'protocol': FROZEN_CF_PROTOCOL, 'variant': variant, 'layers': layers,
        'operator': eff_op, 'alpha': float(alpha), 'disc_alpha': float(disc_alpha),
        'injected': bool(comp1_vecs and comp2_vecs),
    }


def repetitive_suffix_keep_length(tokens, eos_ids, *, sampled_stop_id=None, max_pattern_size=None):
    """If a non-EOS rollout ends in a detected repetitive n-gram suffix (matching REPETITION_DETECTION),
    return the clean prefix length before the periodic suffix begins; otherwise return len(tokens).
    """
    n = len(tokens)
    if n == 0:
        return 0
    if sampled_stop_id is not None and sampled_stop_id == tokens[-1] and sampled_stop_id in eos_ids:
        return n
    repeats = REPETITION_DETECTION['min_count']
    min_w = REPETITION_DETECTION['min_pattern_size']
    cap_w = int(max_pattern_size) if max_pattern_size is not None else int(REPETITION_DETECTION['max_pattern_size'])
    max_w = min(cap_w, n // repeats)
    matched_w = None
    for width in range(min_w, max_w + 1):
        if tokens[-width * repeats:] == tokens[-width:] * repeats:
            matched_w = width
            break
    if matched_w is None:
        return n
    start = n - matched_w * repeats
    while start > 0 and tokens[start - 1] == tokens[start - 1 + matched_w]:
        start -= 1
    return start


def build_repetitive_suffix_masks(response_mask_tensor, rows, student_eos_ids, *, max_pattern_size=None):
    """Build boolean training_masks zeroing out only trailing repetitive loop suffixes on non-EOS rollouts."""
    masks = torch.ones_like(response_mask_tensor, dtype=torch.bool)
    eos_set = set(student_eos_ids)
    masked_trajs = 0
    fully_masked_trajs = 0
    total_toks = 0
    masked_toks = 0
    for i, row in enumerate(rows):
        tokens = row['token_ids']
        n = len(tokens)
        total_toks += n
        keep = repetitive_suffix_keep_length(
            tokens, eos_set, sampled_stop_id=row.get('sampled_stop_id'),
            max_pattern_size=max_pattern_size,
        )
        if keep < n:
            masks[i, keep:n] = False
            masked_trajs += 1
            if keep == 0:
                fully_masked_trajs += 1
            masked_toks += (n - keep)
    stats = {
        'trajectories': len(rows),
        'masked_trajectories': masked_trajs,
        'fully_masked_trajectories': fully_masked_trajs,
        'total_tokens': total_toks,
        'masked_tokens': masked_toks,
        'masked_token_fraction': round(masked_toks / total_toks, 6) if total_toks else 0.0,
    }
    return masks, stats


def build_wrong_only_masks(base_masks, rows):
    """Restrict student updates strictly to clean gradeable wrong trajectories (S-, sv_student_negative=True)."""
    masks = base_masks.clone().bool()
    wrong_trajs = 0
    for i, row in enumerate(rows):
        if row.get('sv_student_negative', False):
            wrong_trajs += 1
        else:
            masks[i].fill_(False)
    stats = {
        'trajectories': len(rows),
        'wrong_only_trajectories': wrong_trajs,
        'kept_mask_positions': int(masks.sum().item()),
    }
    return masks, stats


def capture_student_contrastive_means(engine, teacher_tokenizer, student_tokenizer, groups, *,
                                      layer, hidden_size, max_context_len, prefix_tokens=None):
    """Capture unsteered teacher L35 response-body means for S+ and S- rollouts on mixed questions M_k."""
    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    prefix_key = int(prefix_tokens) if prefix_tokens else None
    work = []
    for group in groups:
        pos_rows = [r for r in group if r.get('sv_student_positive')]
        neg_rows = [r for r in group if r.get('sv_student_negative')]
        if not pos_rows or not neg_rows:
            continue
        qid = group[0]['question_id']
        prompt = prompt_text(teacher_tokenizer, group[0]['question'], enable_thinking=False)
        for label, subset in (('pos', pos_rows), ('neg', neg_rows)):
            texts = student_tokenizer.batch_decode(
                [r['source_token_ids'] for r in subset],
                skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )
            for answer in texts:
                item = encode_answer(teacher_tokenizer, prompt, answer, max_context_len)
                if not item['response_ids']:
                    continue
                resp_start = len(item['prompt_ids'])
                resp_end = (min(len(item['input_ids']), resp_start + prefix_key)
                            if prefix_key else len(item['input_ids']))
                tokens = item['input_ids'][:resp_end]
                positions = list(range(resp_start, resp_end))
                work.append((qid, label, tokens, positions))
    if not work:
        return {}, {}, 0.0

    scheduler = engine.llm_engine.vllm_config.scheduler_config
    pos_by_q = defaultdict(list)
    neg_by_q = defaultdict(list)
    norm_sum = 0.0
    norm_count = 0
    for start in range(0, len(work), 16):
        chunk = work[start : start + 16]
        budgets = capture_budgets(
            sum(len(pos) for _, _, _, pos in chunk), hidden_size, 1, scheduler.max_num_batched_tokens,
        )
        result = capture(
            engine,
            [{'prompt_token_ids': tok} for _, _, tok, _ in chunk],
            max_tokens=1, layers=[layer], dtype='bfloat16', steering=False, seed=42,
            repetition_detection=vllm_repetition_detection(),
            per_prompt_selects=[SelectSpec(prompt_positions=pos) for _, _, _, pos in chunk],
            **budgets,
        )
        for i, (qid, label, tokens, positions) in enumerate(chunk):
            states = result.sample(i)[layer].detach().cpu().float()
            if states.shape != (len(positions), hidden_size) or not torch.isfinite(states).all():
                raise ValueError('Student contrastive capture returned invalid activations')
            norm_sum += float(states.norm(dim=-1).sum().item())
            norm_count += int(states.shape[0])
            mean_vec = states.mean(0)
            if label == 'pos':
                pos_by_q[qid].append(mean_vec)
            else:
                neg_by_q[qid].append(mean_vec)
    mean_h_norm = norm_sum / norm_count if norm_count else 0.0
    return dict(pos_by_q), dict(neg_by_q), float(mean_h_norm)


def contrastive_wrong_right_direction(pos_by_q, neg_by_q, mean_h_norm, *, layer, mode, alpha):
    """V6 Section 6: compute raw equal-question-weight mean difference r_k = mean_q(u_{S-,T}(q) - u_{S+,T}(q)).

    Modes:
      - 'measure_only'      : return {} (no steering), logging r_norm, mean_h_norm, recommended_alpha_5pct.
      - 'wrong_minus_right' : Group C, h' = h + alpha * r_k.
      - 'right_minus_wrong' : Group D, h' = h - alpha * r_k.
    """
    if mode not in ('measure_only', 'wrong_minus_right', 'right_minus_wrong'):
        raise ValueError(f'Unknown contrastive_student_mode: {mode}')
    mixed = sorted(pos_by_q.keys() & neg_by_q.keys())
    summary = {
        'contrastive_student_mode': mode,
        'mixed_questions': len(mixed),
        'r_norm': 0.0,
        'mean_h_norm': round(float(mean_h_norm), 4),
        'rel_perturb': 0.0,
        'recommended_alpha_5pct': None,
        'injected': False,
    }
    if not mixed:
        return {}, summary
    diffs = []
    for q in mixed:
        u_pos = torch.stack(pos_by_q[q]).mean(0).float()
        u_neg = torch.stack(neg_by_q[q]).mean(0).float()
        diffs.append(u_neg - u_pos)
    r_k = torch.stack(diffs).mean(0)
    r_norm = float(r_k.norm().item())
    if not math.isfinite(r_norm):
        raise ValueError('Nonfinite student contrastive r_k direction')
    summary['r_norm'] = round(r_norm, 6)
    if mean_h_norm > 1e-8 and r_norm > 1e-8:
        summary['rel_perturb'] = round(float(alpha) * r_norm / float(mean_h_norm), 6)
        summary['recommended_alpha_5pct'] = round(0.05 * float(mean_h_norm) / r_norm, 6)
    if mode == 'measure_only' or r_norm < 1e-8 or not float(alpha):
        return {}, summary
    sign = 1.0 if mode == 'wrong_minus_right' else -1.0
    summary['injected'] = True
    return {layer: (sign * float(alpha)) * r_k}, summary


def compute_cs_opd_loo_directions(pos_by_q, neg_by_q, all_qids):
    """V6 Section 3.1: compute per-question leave-one-question-out unit success directions v_{k,-q}.

    d_j = N(u_{S+,T}(j)) - N(u_{S-,T}(j)) for j in M_k;
    v_{k,-q} = N(sum_{j in M_k \\ {q}} d_j) for every question q in all_qids.
    """
    mixed = sorted(pos_by_q.keys() & neg_by_q.keys())
    d_by_q = {}
    for q in mixed:
        mp = torch.stack(pos_by_q[q]).mean(0).float()
        mn = torch.stack(neg_by_q[q]).mean(0).float()
        np_, nn_ = float(mp.norm().item()), float(mn.norm().item())
        if math.isfinite(np_) and math.isfinite(nn_) and np_ > 1e-8 and nn_ > 1e-8:
            d_by_q[q] = (mp / np_) - (mn / nn_)
    usable_mixed = sorted(d_by_q.keys())
    if not usable_mixed:
        return {q: None for q in all_qids}, {
            'mixed_questions': 0, 'fallback_questions': len(all_qids), 'total_d_norm': 0.0,
        }
    total_d = torch.stack([d_by_q[q] for q in usable_mixed]).sum(0)
    v_by_q = {}
    fallbacks = 0
    for q in all_qids:
        rem = (total_d - d_by_q[q]) if q in d_by_q else total_d
        rn = float(rem.norm().item())
        if math.isfinite(rn) and rn >= 1e-8:
            v_by_q[q] = rem / rn
        else:
            v_by_q[q] = None
            fallbacks += 1
    summary = {
        'mixed_questions': len(usable_mixed),
        'fallback_questions': fallbacks,
        'total_questions': len(all_qids),
        'total_d_norm': round(float(total_d.norm().item()), 6),
    }
    return v_by_q, summary


def capture_cs_opd_loo_projections(engine, rows, eos_ids, *, layer, hidden_size, chunk_size=16):
    """V6 Section 3.1-3.2: capture full-text L35 states on unsteered teacher and return per-row LOO projections.

    Returns (projections, summary) where projections[i] is a 1D float32 tensor of length len(rows[i]['token_ids'])
    carrying s_j = N(h_j) . v_{k,-q} (or empty tensor when question q falls back to unmasked OPD).
    """
    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    eos_set = set(eos_ids)
    active_indices = [i for i, r in enumerate(rows) if r['token_ids']]
    scheduler = engine.llm_engine.vllm_config.scheduler_config

    unit_states = [None] * len(rows)
    pos_by_q = defaultdict(list)
    neg_by_q = defaultdict(list)

    for start in range(0, len(active_indices), chunk_size):
        chunk_idx = active_indices[start : start + chunk_size]
        cap_inputs = []
        cap_selects = []
        tok_count = 0
        for idx in chunk_idx:
            r = rows[idx]
            p_len = len(r['prompt_token_ids'])
            r_len = len(r['token_ids'])
            cap_inputs.append({'prompt_token_ids': r['prompt_token_ids'] + r['token_ids']})
            cap_selects.append(SelectSpec(prompt_positions=list(range(p_len, p_len + r_len))))
            tok_count += r_len
        budgets = capture_budgets(tok_count, hidden_size, 1, scheduler.max_num_batched_tokens)
        result = capture(
            engine, cap_inputs, max_tokens=1, layers=[layer], dtype='bfloat16',
            steering=False, seed=42, repetition_detection=vllm_repetition_detection(),
            per_prompt_selects=cap_selects, **budgets,
        )
        for j, idx in enumerate(chunk_idx):
            r = rows[idx]
            h = result.sample(j)[layer].detach().cpu().float()
            if h.shape != (len(r['token_ids']), hidden_size) or not torch.isfinite(h).all():
                raise ValueError('CS-OPD L35 capture returned invalid teacher activations')
            # Response body mean (excluding terminal EOS token if appended) for S+/S- prototypes
            body_end = len(r['token_ids'])
            while body_end > 0 and r['token_ids'][body_end - 1] in eos_set:
                body_end -= 1
            if body_end > 0:
                if r.get('sv_student_positive'):
                    pos_by_q[r['question_id']].append(h[:body_end].mean(0))
                elif r.get('sv_student_negative'):
                    neg_by_q[r['question_id']].append(h[:body_end].mean(0))
            u_h = (h / h.norm(dim=-1, keepdim=True).clamp_min(1e-8)).to(torch.bfloat16)
            unit_states[idx] = u_h

    all_qids = sorted({r['question_id'] for r in rows})
    v_by_q, summary = compute_cs_opd_loo_directions(pos_by_q, neg_by_q, all_qids)
    projections = []
    for idx, r in enumerate(rows):
        u_h = unit_states[idx]
        v_q = v_by_q.get(r['question_id'])
        if u_h is None or v_q is None:
            projections.append(torch.empty(0, dtype=torch.float32))
        else:
            projections.append((u_h.float() @ v_q).float())
            unit_states[idx] = None  # free bf16 buffer promptly
    return projections, summary


def capture_student_contrastive_units(engine, teacher_tokenizer, student_tokenizer, groups, *,
                                      layer, hidden_size, max_context_len, prefix_tokens=None):
    """V6.1: capture unsteered teacher L35 response-body means and per-token unit states for mixed questions M_k."""
    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    prefix_key = int(prefix_tokens) if prefix_tokens else None
    work = []
    for group in groups:
        pos_rows = [r for r in group if r.get('sv_student_positive')]
        neg_rows = [r for r in group if r.get('sv_student_negative')]
        if not pos_rows or not neg_rows:
            continue
        qid = group[0]['question_id']
        prompt = prompt_text(teacher_tokenizer, group[0]['question'], enable_thinking=False)
        for label, subset in (('pos', pos_rows), ('neg', neg_rows)):
            texts = student_tokenizer.batch_decode(
                [r['source_token_ids'] for r in subset],
                skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )
            for answer in texts:
                item = encode_answer(teacher_tokenizer, prompt, answer, max_context_len)
                if not item['response_ids']:
                    continue
                resp_start = len(item['prompt_ids'])
                resp_end = (min(len(item['input_ids']), resp_start + prefix_key)
                            if prefix_key else len(item['input_ids']))
                tokens = item['input_ids'][:resp_end]
                positions = list(range(resp_start, resp_end))
                work.append((qid, label, tokens, positions))
    if not work:
        return {}, {}, {}, {}, 0.0

    scheduler = engine.llm_engine.vllm_config.scheduler_config
    pos_means = defaultdict(list)
    neg_means = defaultdict(list)
    pos_units = defaultdict(list)
    neg_units = defaultdict(list)
    norm_sum = 0.0
    norm_count = 0
    for start in range(0, len(work), 16):
        chunk = work[start : start + 16]
        budgets = capture_budgets(
            sum(len(pos) for _, _, _, pos in chunk), hidden_size, 1, scheduler.max_num_batched_tokens,
        )
        result = capture(
            engine,
            [{'prompt_token_ids': tok} for _, _, tok, _ in chunk],
            max_tokens=1, layers=[layer], dtype='bfloat16', steering=False, seed=42,
            repetition_detection=vllm_repetition_detection(),
            per_prompt_selects=[SelectSpec(prompt_positions=pos) for _, _, _, pos in chunk],
            **budgets,
        )
        for i, (qid, label, tokens, positions) in enumerate(chunk):
            states = result.sample(i)[layer].detach().cpu().float()
            if states.shape != (len(positions), hidden_size) or not torch.isfinite(states).all():
                raise ValueError('V6.1 student contrastive capture returned invalid activations')
            norms = states.norm(dim=-1, keepdim=True)
            norm_sum += float(norms.sum().item())
            norm_count += int(states.shape[0])
            mean_vec = states.mean(0)
            unit_toks = (states / norms.clamp_min(1e-8)).to(torch.bfloat16)
            if label == 'pos':
                pos_means[qid].append(mean_vec)
                pos_units[qid].append(unit_toks)
            else:
                neg_means[qid].append(mean_vec)
                neg_units[qid].append(unit_toks)
    mean_h_norm = norm_sum / norm_count if norm_count else 0.0
    return dict(pos_means), dict(neg_means), dict(pos_units), dict(neg_units), float(mean_h_norm)


class SlidingContrastiveQueue:
    """V6.1 FIFO ring buffer of paired same-question (S+, S-) prototypes and per-token unit states."""

    def __init__(self, *, max_questions=32, min_questions=4, m0=8.0, stale_gamma=0.85, max_stale=8):
        self.max_questions = int(max_questions)
        self.min_questions = int(min_questions)
        self.m0 = float(m0)
        self.stale_gamma = float(stale_gamma)
        self.max_stale = int(max_stale)
        self.entries = []  # FIFO list of (qid, u_pos_q, u_neg_q, pos_units_q, neg_units_q)
        self.stale_steps = 0

    def update_and_compute(self, pos_means, neg_means, pos_units, neg_units, *, layer, alpha):
        """Push current batch mixed questions into FIFO buffer and compute (vectors, effective_alpha, summary)."""
        mixed_now = sorted(pos_means.keys() & neg_means.keys() & pos_units.keys() & neg_units.keys())
        added = 0
        for q in mixed_now:
            mp = torch.stack(pos_means[q]).mean(0).float()
            mn = torch.stack(neg_means[q]).mean(0).float()
            np_, nn_ = float(mp.norm().item()), float(mn.norm().item())
            if not (math.isfinite(np_) and math.isfinite(nn_) and np_ > 1e-8 and nn_ > 1e-8):
                continue
            up = mp / np_
            un = mn / nn_
            # Deduplicate if the same question appears again across epochs
            self.entries = [e for e in self.entries if e[0] != q]
            self.entries.append((q, up, un, pos_units[q], neg_units[q]))
            added += 1
        if len(self.entries) > self.max_questions:
            self.entries = self.entries[-self.max_questions:]

        if added > 0:
            self.stale_steps = 0
        else:
            self.stale_steps += 1

        n_buf = len(self.entries)
        summary = {
            'contrastive_student_mode': 'spherical_proto_neg',
            'mixed_questions_batch': added,
            'queue_size': n_buf,
            'queue_max': self.max_questions,
            'stale_steps': self.stale_steps,
            'theta_global_deg': 0.0,
            'lda_kappa': 0.0,
            'lda_d_prime': 0.0,
            'lda_delta_m': 0.0,
            's_conf': 0.0,
            'effective_alpha': 0.0,
            'injected': False,
            'fallback_reason': None,
        }
        if n_buf < self.min_questions:
            summary['fallback_reason'] = 'queue_below_min_questions'
            return {}, 0.0, summary
        if self.stale_steps > self.max_stale:
            summary['fallback_reason'] = 'queue_stale_expired'
            return {}, 0.0, summary

        u_pos_stack = torch.stack([e[1] for e in self.entries]).mean(0).float()
        u_neg_stack = torch.stack([e[2] for e in self.entries]).mean(0).float()
        up_n, un_n = float(u_pos_stack.norm().item()), float(u_neg_stack.norm().item())
        if not (math.isfinite(up_n) and math.isfinite(un_n) and up_n > 1e-8 and un_n > 1e-8):
            summary['fallback_reason'] = 'sv_degenerated'
            return {}, 0.0, summary
        u_plus = u_pos_stack / up_n
        u_minus = u_neg_stack / un_n
        chord = u_plus - u_minus
        chord_n = float(chord.norm().item())
        if not math.isfinite(chord_n) or chord_n < 1e-8:
            summary['fallback_reason'] = 'sv_degenerated'
            return {}, 0.0, summary
        theta_rad = 2.0 * math.atan2(chord_n, float((u_plus + u_minus).norm().item()))
        summary['theta_global_deg'] = round(math.degrees(theta_rad), 4)

        # Equal-question-weight per-token 1D-LDA on margin m = u . (u_plus - u_minus)
        m1_p, m2_p, m1_n, m2_n = [], [], [], []
        for _, _, _, pu_list, nu_list in self.entries:
            qp1, qp2 = [], []
            for ut in pu_list:
                mv = ut.float() @ chord
                qp1.append(float(mv.mean().item()))
                qp2.append(float((mv * mv).mean().item()))
            qn1, qn2 = [], []
            for ut in nu_list:
                mv = ut.float() @ chord
                qn1.append(float(mv.mean().item()))
                qn2.append(float((mv * mv).mean().item()))
            if qp1 and qn1:
                m1_p.append(sum(qp1) / len(qp1))
                m2_p.append(sum(qp2) / len(qp2))
                m1_n.append(sum(qn1) / len(qn1))
                m2_n.append(sum(qn2) / len(qn2))
        if not m1_p:
            summary['fallback_reason'] = 'sv_degenerated'
            return {}, 0.0, summary
        mu_p = sum(m1_p) / len(m1_p)
        mu_n = sum(m1_n) / len(m1_n)
        var_p = max(0.0, sum(m2_p) / len(m2_p) - mu_p * mu_p)
        var_n = max(0.0, sum(m2_n) / len(m2_n) - mu_n * mu_n)
        var_pool = 0.5 * (var_p + var_n)
        delta_m = mu_p - mu_n
        summary['lda_delta_m'] = round(delta_m, 6)
        if delta_m <= 1e-8 or var_pool <= 1e-12:
            summary['fallback_reason'] = 'sv_degenerated'
            return {}, 0.0, summary
        kappa_lda = delta_m / var_pool
        d_prime = delta_m / math.sqrt(var_pool)
        if not math.isfinite(kappa_lda) or kappa_lda <= 0.0:
            summary['fallback_reason'] = 'sv_degenerated'
            return {}, 0.0, summary

        s_conf = (n_buf / (n_buf + self.m0)) * (self.stale_gamma ** self.stale_steps)
        eff_alpha = max(0.0, min(1.0, float(alpha) * s_conf))
        summary['lda_kappa'] = round(kappa_lda, 4)
        summary['lda_d_prime'] = round(d_prime, 4)
        summary['s_conf'] = round(s_conf, 5)
        summary['effective_alpha'] = round(eff_alpha, 5)
        if eff_alpha <= 0.0:
            summary['fallback_reason'] = 'zero_alpha'
            return {}, 0.0, summary

        summary['injected'] = True
        return {layer: (u_plus * float(kappa_lda), u_minus)}, eff_alpha, summary


def apply_v61_srpo_routing(batch, rows, *, lambda_grpo, denom_ref=40000):
    """V6.1 SRPO sample routing on top of wrong-only OPD advantages already attached to batch:
      - S+ (normal EOS & correct): Dr.GRPO positive advantage lambda_grpo * (1 - r_bar_q)
        where r_bar_q averages binary reward over all rollouts of question q (S+=1, S-/invalid=0).
        All-correct questions (r_bar_q = 1) stay masked out (zero advantage).
      - S- (normal EOS & wrong): preserve aligned OPD advantages and mask already attached.
      - invalid (truncated/repeated/unparseable): strictly masked out (zero loss).
      - Denominator floor protection: if 0 < total_valid < denom_ref, scale advantages by
        total_valid / denom_ref (mathematically identical to dividing loss by max(|V|, denom_ref)).
    """
    tensors = batch.batch
    adv = tensors['advantages'].clone()
    eff_mask = tensors['response_mask'].bool().clone()
    lengths = tensors['attention_mask'][:, -tensors['responses'].shape[1]:].sum(-1).tolist()

    by_q = defaultdict(list)
    for row in rows:
        by_q[row['question_id']].append(row)
    r_bar_by_q = {
        qid: sum(1.0 for r in q_rows if r.get('sv_student_positive', False)) / max(len(q_rows), 1)
        for qid, q_rows in by_q.items()
    }

    pos_grpo_trajs = 0
    pos_grpo_tokens = 0
    pos_allright_skipped = 0
    neg_opd_trajs = 0
    neg_opd_tokens = 0
    inv_trajs = 0
    pos_adv_sum = 0.0

    for i, (row, length) in enumerate(zip(rows, lengths, strict=True)):
        length = int(length)
        if row.get('sv_student_positive', False):
            r_bar = r_bar_by_q[row['question_id']]
            pos_adv = float(lambda_grpo) * (1.0 - r_bar)
            if pos_adv > 1e-8 and length > 0:
                eff_mask[i].fill_(False)
                eff_mask[i, :length] = True
                adv[i].fill_(0.0)
                adv[i, :length] = pos_adv
                pos_grpo_trajs += 1
                pos_grpo_tokens += length
                pos_adv_sum += pos_adv
            else:
                eff_mask[i].fill_(False)
                adv[i].fill_(0.0)
                pos_allright_skipped += 1
        elif row.get('sv_student_negative', False):
            ntok = int(eff_mask[i].sum().item())
            if ntok > 0:
                neg_opd_trajs += 1
                neg_opd_tokens += ntok
        else:
            eff_mask[i].fill_(False)
            adv[i].fill_(0.0)
            inv_trajs += 1

    total_valid = int(eff_mask.sum().item())
    denom_ref_val = int(denom_ref) if denom_ref else 0
    denom_scale = 1.0
    if 0 < total_valid < denom_ref_val:
        denom_scale = float(total_valid) / float(denom_ref_val)
        adv = adv * denom_scale

    adv = adv.detach()
    tensors['advantages'] = adv
    tensors['returns'] = adv.clone()
    tensors['token_level_scores'] = adv.clone()
    tensors['token_level_rewards'] = adv.clone()
    tensors['response_mask'] = eff_mask.to(tensors['response_mask'].dtype)
    batch.meta_info['steer_opd_valid_tokens'] = total_valid

    return {
        'lambda_grpo': float(lambda_grpo),
        'denom_ref': denom_ref_val,
        'denom_scale': round(denom_scale, 6),
        'pos_grpo_trajectories': pos_grpo_trajs,
        'pos_grpo_tokens': pos_grpo_tokens,
        'pos_allright_skipped': pos_allright_skipped,
        'mean_pos_adv': round(pos_adv_sum / pos_grpo_trajs, 5) if pos_grpo_trajs else 0.0,
        'neg_opd_trajectories': neg_opd_trajs,
        'neg_opd_tokens': neg_opd_tokens,
        'invalid_trajectories': inv_trajs,
        'total_valid_tokens': total_valid,
    }





