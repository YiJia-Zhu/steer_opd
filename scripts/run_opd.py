#!/usr/bin/env python3
"""Preview, prepare, or launch an OPD recipe from a JSON file."""

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from prepare_training_runtime import prepare
from steer_opd.generation_policy import student_sampling
from steer_opd.training.verl_plan import DEDICATED_GPU_PROFILES, PACKAGED_DATA, SINGLE_GPU_PROFILE


ROOT = Path(__file__).resolve().parents[1]
TRAINER = (sys.executable, '-m', 'steer_opd.training.verl_entry')


def validate_config(config):
    method, schedule = config['method'], config['schedule']
    if method not in ('vanilla', 'dynamic', 'static') or schedule not in ('quick', 'formal'):
        raise ValueError('Expected method vanilla, dynamic, or static and schedule quick or formal')
    if 'filtered_training' in config and (
        type(config['filtered_training']) is not bool or schedule != 'quick' or method == 'static'
    ):
        raise ValueError('filtered_training is a boolean option for dynamic and vanilla quick OPD')
    training, evaluation = config['training'], config['evaluation']
    if 'actor_rope_fp32' in training and (type(training['actor_rope_fp32']) is not bool or method == 'static'):
        raise ValueError('actor_rope_fp32 requires a boolean and a vanilla or dynamic run')
    aux_rules = ('solution_median', 'solution_half', 'solution_mean', 'solution_residual',
                 'solution_retained', 'solution_bounded', 'solution_weighted_positive',
                 'solution_soft_vote', 'solution_weighted_vote', 'solution_mixed_opd', 'solution_opd_plus',
                 'solution_sum', 'solution_discount', 'solution_reference_discount', 'solution_control', 'solution_reverse')
    if 'v7_pool' in training and type(training['v7_pool']) is not bool and training['v7_pool'] not in (
            'smooth', 'odds', 'ties', 'scaled_bonus', *aux_rules):
        raise ValueError('Unsupported training.v7_pool')
    solution = training.get('v7_pool') in aux_rules
    if solution and (not training.get('actor_rope_fp32') or training['rollouts_per_question'] != 4
                     or config['gpu'].get('profile') != SINGLE_GPU_PROFILE or not training.get('solution_manifest')):
        raise ValueError('Solution scoring requires a pinned cache, one GPU, four rollouts and FP32 RoPE')
    if not solution and 'solution_manifest' in training:
        raise ValueError('Unexpected solution cache')
    if training.get('v7_pool'):
        if (method != 'dynamic' or training['loss'] != 'traditional_opd'
                or not isinstance(config['steering'], dict)
                or config['steering'].get('alpha') != 0
                or set(config['steering']) - {'alpha', 'operator', 'teacher_layer', 'sv_max_context_len',
                                               'inbatch_positive_only', 'prefix_tokens', 'apply_prefix_tokens'}
                or 'teacher_reference_rollouts' in config or 'teacher_reference_sampling' in config):
            raise ValueError('V7 uses the dynamic grader with raw OPD, alpha=0 and no reference generation')
    sampling = config['sampling'] if method == 'static' else config['student_sampling']
    if method != 'static':
        paths = (config['student'], config['teacher'], config['input_data_dir'],
                 *(config['tokenizer_paths'][role] for role in ('student', 'teacher')))
        if any(not isinstance(path, str) or not path.strip() for path in paths):
            raise ValueError('OPD requires paths for both model weights, both tokenizers, and the training question pool')
        context = config['teacher_scoring']['max_context_tokens']
        if type(context) is not int or context < 1:
            raise ValueError('teacher_scoring.max_context_tokens must be a positive integer')
    expected_sampling = student_sampling({'presence_penalty': sampling['presence_penalty']})
    if any(sampling[key] != expected for key, expected in expected_sampling.items()):
        raise ValueError('Sampling must match the OPD rollout protocol (temperature 0.7, top_p 0.8, top_k 20)')
    if training['loss'] not in ('traditional_opd', 'compass_opd', 'self_contrastive_opd') or (training['rollouts_per_question'], training['seed']) != (4, 42):
        raise ValueError('This OPD protocol uses traditional_opd, compass_opd, or self_contrastive_opd, four rollouts per question, and base seed 42')
    if 'lr_scheduler' in training:
        if training['lr_scheduler'] not in ('constant', 'cosine') or method == 'static':
            raise ValueError('training.lr_scheduler must be constant or cosine (for dynamic or vanilla OPD)')
    if 'min_lr_ratio' in training and training['min_lr_ratio'] is not None:
        mlr = training['min_lr_ratio']
        if training.get('lr_scheduler') != 'cosine' or type(mlr) not in (int, float) or not 0.0 <= float(mlr) <= 1.0:
            raise ValueError('training.min_lr_ratio requires training.lr_scheduler == "cosine" and a value in [0, 1]')
    if 'mask_repetitive_suffix' in training:
        if type(training['mask_repetitive_suffix']) is not bool or method == 'static':
            raise ValueError('training.mask_repetitive_suffix is a boolean option for dynamic and vanilla OPD')
    if 'repetition_max_pattern_size' in training and training['repetition_max_pattern_size'] is not None:
        if type(training['repetition_max_pattern_size']) is not int or training['repetition_max_pattern_size'] < 1:
            raise ValueError('training.repetition_max_pattern_size must be a positive integer')
    expected_benchmarks = {'MATH-500': 100} if schedule == 'quick' else {'MATH-500': 500, 'AIME2025': 30}
    extend = 'extend_from' in training
    if extend and (schedule != 'formal' or method == 'static' or not training['extend_from']
                   or training.get('lr_scheduler') != 'constant'):
        raise ValueError('Extensions require a source checkpoint and constant LR formal OPD')
    external = evaluation.get('external', extend)
    if (type(external) is not bool or (extend and not external)
            or (external and (schedule != 'formal' or method == 'static'))):
        raise ValueError('External evaluation requires formal vanilla or dynamic OPD and is mandatory for extensions')
    samples = {'MATH-500': 1, 'AIME2025': 4} if external else 1
    if (evaluation['benchmarks'] != expected_benchmarks or evaluation['samples_per_question'] != samples
            or evaluation['before_training'] is not (schedule == 'formal' and not external)):
        raise ValueError(f'Evaluation must match the {schedule} benchmark protocol')
    evaluation_tokens = evaluation.get('max_response_tokens', sampling['max_response_tokens'])
    if type(evaluation_tokens) is not int or evaluation_tokens < 1:
        raise ValueError('evaluation.max_response_tokens must be a positive integer')
    if type(config['overlap_metrics']) is not bool:
        raise ValueError('overlap_metrics must be a JSON boolean')
    ids = config['gpu']['ids']
    if not isinstance(ids, list) or not ids or any(type(gpu) is not int for gpu in ids):
        raise ValueError('gpu.ids must be a list of physical GPU indices')
    if type(config['gpu'].get('split_a100_rollout', False)) is not bool:
        raise ValueError('gpu.split_a100_rollout must be a JSON boolean')
    if 'teacher_memory' in config['gpu'] and config['gpu']['teacher_memory'] is not None:
        tm = config['gpu']['teacher_memory']
        if type(tm) not in (int, float) or not 0.0 < float(tm) < 1.0:
            raise ValueError('gpu.teacher_memory must lie strictly in (0, 1)')
    steering = config['steering']
    if method == 'vanilla' and steering != {'alpha': 0}:
        raise ValueError('Vanilla uses an unsteered teacher (alpha=0)')
    if method == 'dynamic':
        if not isinstance(steering, dict):
            raise ValueError('Dynamic steering must be a JSON object')
        steering.setdefault('operator', 'slerp')
        steering.setdefault('alpha', 0.1)
        steering.setdefault('teacher_layer', 35)
        steering.setdefault('sv_max_context_len', 24575)
        steering.setdefault('inbatch_positive_only', True)
        steering.setdefault('prefix_tokens', 512)
        steering.setdefault('apply_prefix_tokens', 512)
        required = {'operator', 'alpha', 'teacher_layer', 'sv_max_context_len'}
        optional = {'inbatch_positive_only', 'apply_positive_only', 'probe_set', 'probe_teacher_pools', 'ema_beta', 'prefix_tokens', 'teacher_layers', 'layer_alphas',
                    'apply_prefix_tokens', 'apply_low_entropy_quantile', 'protect_math_tokens', 'orth_axes',
                    'zeroleak_gamma', 'tangent_gamma', 'tangent_err_floor', 'per_question',
                    'student_sv_path', 'student_layer', 'student_alpha',
                    'frozen_bank', 'variant', 'disc_alpha', 'eqdepth_disc_bank', 'disc_min_position',
                    'style_anchor_coef',
                    'term_teacher_pools', 'term_closing_tokens', 'term_apply_tokens', 'term_alpha', 'term_operator',
                    'ht_tau',
                    'history_probe_set', 'wrong_only_update', 'contrastive_student_mode',
                    'cs_opd_filter', 'cs_opd_tau',
                    'v61_srpo_lambda_grpo', 'v61_denom_ref', 'v61_queue_size',
                    'v61_min_questions', 'v61_m0', 'v61_stale_gamma', 'v61_max_stale'}
        if not required <= steering.keys() <= required | optional:
            raise ValueError('Dynamic steering requires the operator, alpha, layer and capture context')
        if type(steering['inbatch_positive_only']) is not bool:
            raise ValueError('steering.inbatch_positive_only must be a JSON boolean')
        if 'apply_positive_only' in steering and type(steering['apply_positive_only']) is not bool:
            raise ValueError('steering.apply_positive_only must be a JSON boolean')
        if ('probe_set' in steering) != ('probe_teacher_pools' in steering):
            raise ValueError('Dynamic probe mode requires both steering.probe_set and steering.probe_teacher_pools')
        if 'probe_set' in steering:
            for key in ('probe_set', 'probe_teacher_pools'):
                if not isinstance(steering[key], str) or not steering[key].strip():
                    raise ValueError(f'steering.{key} must be a nonempty path')
        if 'ema_beta' in steering:
            beta = steering['ema_beta']
            if type(beta) not in (int, float) or not 0.0 <= float(beta) < 1.0:
                raise ValueError('steering.ema_beta must lie in [0, 1)')
        if 'prefix_tokens' in steering and steering['prefix_tokens'] is not None:
            pt = steering['prefix_tokens']
            if type(pt) is not int or pt < 1:
                raise ValueError('steering.prefix_tokens must be a positive integer')
        if 'teacher_layers' in steering and steering['teacher_layers'] is not None:
            tl = steering['teacher_layers']
            if not isinstance(tl, list) or not tl or any(type(x) is not int or not 0 <= x < 40 for x in tl) or len(set(tl)) != len(tl):
                raise ValueError('steering.teacher_layers must be a nonempty list of unique layer indices in [0, 40)')
        if 'layer_alphas' in steering and steering['layer_alphas'] is not None:
            la = steering['layer_alphas']
            tl = steering.get('teacher_layers')
            if (not isinstance(la, list) or not isinstance(tl, list) or len(la) != len(tl)
                    or any(type(x) not in (int, float) or not 0.0 < float(x) <= 1.0 for x in la)):
                raise ValueError('steering.layer_alphas must be a list of floats in (0, 1] matching steering.teacher_layers')
            if steering['operator'] not in ('slerp', 'deficit_slerp'):
                raise ValueError('steering.layer_alphas requires slerp or deficit_slerp operator')
        if 'apply_prefix_tokens' in steering and steering['apply_prefix_tokens'] is not None:
            apt = steering['apply_prefix_tokens']
            if type(apt) is not int or apt < 1:
                raise ValueError('steering.apply_prefix_tokens must be a positive integer')
        if 'apply_low_entropy_quantile' in steering and steering['apply_low_entropy_quantile'] is not None:
            alq = steering['apply_low_entropy_quantile']
            if type(alq) not in (int, float) or not 0.0 < float(alq) < 1.0:
                raise ValueError('steering.apply_low_entropy_quantile must lie strictly in (0, 1)')
        if 'protect_math_tokens' in steering:
            if type(steering['protect_math_tokens']) is not bool:
                raise ValueError('steering.protect_math_tokens must be a JSON boolean')
            if steering['protect_math_tokens'] and steering.get('apply_low_entropy_quantile') is None:
                raise ValueError('steering.protect_math_tokens requires steering.apply_low_entropy_quantile')
        if 'orth_axes' in steering and steering['orth_axes'] is not None:
            if 'probe_set' not in steering:
                raise ValueError('steering.orth_axes requires probe mode (steering.probe_set)')
            if not isinstance(steering['orth_axes'], str) or not steering['orth_axes'].strip():
                raise ValueError('steering.orth_axes must be a nonempty path')
        if 'zeroleak_gamma' in steering and steering['zeroleak_gamma'] is not None:
            zlg = steering['zeroleak_gamma']
            if type(zlg) not in (int, float) or not float(zlg) > 0.0:
                raise ValueError('steering.zeroleak_gamma must be a positive number')
            if steering.get('apply_low_entropy_quantile') is None:
                raise ValueError('steering.zeroleak_gamma requires steering.apply_low_entropy_quantile')
        if 'tangent_gamma' in steering and steering['tangent_gamma'] is not None:
            tgg = steering['tangent_gamma']
            if type(tgg) not in (int, float) or not float(tgg) > 0.0:
                raise ValueError('steering.tangent_gamma must be a positive number')
            if steering.get('apply_low_entropy_quantile') is None:
                raise ValueError('steering.tangent_gamma requires steering.apply_low_entropy_quantile')
            if steering.get('zeroleak_gamma') is not None:
                raise ValueError('Choose either steering.tangent_gamma or steering.zeroleak_gamma, not both')
        if 'tangent_err_floor' in steering and steering['tangent_err_floor'] is not None:
            tef = steering['tangent_err_floor']
            if type(tef) not in (int, float) or not float(tef) > 0.0:
                raise ValueError('steering.tangent_err_floor must be a positive number')
        if 'per_question' in steering:
            if type(steering['per_question']) is not bool:
                raise ValueError('steering.per_question must be a JSON boolean')
            if steering['per_question'] and 'probe_set' in steering:
                raise ValueError('steering.per_question uses batch teacher references, not probe_set')
        if any(k in steering for k in ('student_sv_path', 'student_layer', 'student_alpha')):
            if not all(k in steering and steering[k] is not None for k in ('student_sv_path', 'student_layer', 'student_alpha')):
                raise ValueError('Student-side SV requires student_sv_path, student_layer, and student_alpha together')
            if not isinstance(steering['student_sv_path'], str) or not steering['student_sv_path'].strip():
                raise ValueError('steering.student_sv_path must be a nonempty path')
            if type(steering['student_layer']) is not int or not 0 <= steering['student_layer'] < 36:
                raise ValueError('steering.student_layer must be an integer in [0, 36)')
            sa = steering['student_alpha']
            if type(sa) not in (int, float) or not 0.0 < float(sa) <= 1.0:
                raise ValueError('steering.student_alpha must lie in (0, 1]')
        if 'frozen_bank' in steering and steering['frozen_bank'] is not None:
            if not isinstance(steering['frozen_bank'], str) or not steering['frozen_bank'].strip():
                raise ValueError('steering.frozen_bank must be a nonempty path')
            if 'probe_set' in steering or steering.get('per_question') or steering.get('eqdepth_disc_bank') is not None:
                raise ValueError('steering.frozen_bank cannot be combined with probe_set, per_question, or eqdepth_disc_bank')
        elif steering.get('variant', 'open') != 'open' or (steering.get('disc_alpha') is not None and steering.get('eqdepth_disc_bank') is None):
            raise ValueError('Non-default steering.variant requires frozen_bank, and disc_alpha requires bicomp_* or eqdepth_disc_bank')
        if 'variant' in steering:
            if steering['variant'] not in ('open', 'close', 'spta', 'disc', 'bicomp_bnd', 'bicomp_all', 'bicomp_def', 'bicomp_spta_late'):
                raise ValueError('Unknown steering.variant')
        if steering.get('eqdepth_disc_bank') is not None:
            eqb = steering['eqdepth_disc_bank']
            if not isinstance(eqb, str) or not eqb.strip() or 'probe_set' not in steering or steering['operator'] != 'slerp':
                raise ValueError('steering.eqdepth_disc_bank requires probe_set, slerp operator, and a nonempty bank path')
            da = steering.get('disc_alpha')
            if type(da) not in (int, float) or not 0.0 < float(da) <= 1.0:
                raise ValueError('steering.eqdepth_disc_bank requires steering.disc_alpha in (0, 1]')
            if 'disc_min_position' in steering and (type(steering['disc_min_position']) is not int or steering['disc_min_position'] < 0):
                raise ValueError('steering.disc_min_position must be a nonnegative integer')
        elif steering.get('variant', 'open').startswith('bicomp'):
            da = steering.get('disc_alpha')
            if type(da) not in (int, float) or not 0.0 < float(da) <= 1.0:
                raise ValueError('Bi-component steering.variant requires steering.disc_alpha in (0, 1]')
        elif steering.get('disc_alpha') is not None:
            raise ValueError('steering.disc_alpha is only valid with bicomp_* steering.variant or eqdepth_disc_bank')
        if 'style_anchor_coef' in steering and steering['style_anchor_coef'] is not None:
            sac = steering['style_anchor_coef']
            if type(sac) not in (int, float) or not float(sac) > 0.0:
                raise ValueError('steering.style_anchor_coef must be a positive number')
        if any(k in steering and steering[k] is not None for k in ('term_teacher_pools', 'term_alpha', 'term_closing_tokens', 'term_apply_tokens', 'term_operator')):
            if 'probe_set' not in steering:
                raise ValueError('Dual-SV termination steering requires probe mode (steering.probe_set)')
            if not isinstance(steering.get('term_teacher_pools'), str) or not steering['term_teacher_pools'].strip():
                raise ValueError('steering.term_teacher_pools must be a nonempty path')
            ta = steering.get('term_alpha')
            if type(ta) not in (int, float) or not 0.0 < float(ta) <= 1.0:
                raise ValueError('steering.term_alpha must lie in (0, 1]')
            for k_int in ('term_closing_tokens', 'term_apply_tokens'):
                if k_int in steering and steering[k_int] is not None:
                    v_int = steering[k_int]
                    if type(v_int) is not int or v_int < 1:
                        raise ValueError(f'steering.{k_int} must be a positive integer')
            if steering.get('term_operator') is not None and steering['term_operator'] not in ('slerp', 'deficit_slerp'):
                raise ValueError('steering.term_operator must be slerp or deficit_slerp')
        if 'ht_tau' in steering and steering['ht_tau'] is not None:
            ht = steering['ht_tau']
            if type(ht) not in (int, float) or not float(ht) > 0.0:
                raise ValueError('steering.ht_tau must be a positive number')
            if any(steering.get(k) is not None for k in ('apply_low_entropy_quantile', 'zeroleak_gamma', 'tangent_gamma', 'term_alpha')):
                raise ValueError('steering.ht_tau cannot be combined with entropy gates, zeroleak/tangent, or term steering')
        if 'history_probe_set' in steering and steering['history_probe_set'] is not None:
            if not isinstance(steering['history_probe_set'], str) or not steering['history_probe_set'].strip():
                raise ValueError('steering.history_probe_set must be a nonempty path')
        if 'wrong_only_update' in steering and type(steering['wrong_only_update']) is not bool:
            raise ValueError('steering.wrong_only_update must be a JSON boolean')
        if 'contrastive_student_mode' in steering and steering['contrastive_student_mode'] is not None:
            if steering['contrastive_student_mode'] not in ('measure_only', 'wrong_minus_right', 'right_minus_wrong', 'spherical_proto_neg'):
                raise ValueError('Invalid steering.contrastive_student_mode')
        if 'v61_srpo_lambda_grpo' in steering and steering['v61_srpo_lambda_grpo'] is not None:
            if type(steering['v61_srpo_lambda_grpo']) not in (int, float) or float(steering['v61_srpo_lambda_grpo']) < 0.0:
                raise ValueError('steering.v61_srpo_lambda_grpo must be a nonnegative number')
        for k_int in ('v61_denom_ref', 'v61_queue_size', 'v61_min_questions', 'v61_max_stale'):
            if k_int in steering and steering[k_int] is not None:
                if type(steering[k_int]) is not int or steering[k_int] < (0 if k_int in ('v61_denom_ref', 'v61_max_stale') else 1):
                    raise ValueError(f'Invalid steering.{k_int}')
        if 'v61_m0' in steering and steering['v61_m0'] is not None:
            if type(steering['v61_m0']) not in (int, float) or float(steering['v61_m0']) < 0.0:
                raise ValueError('steering.v61_m0 must be a nonnegative number')
        if 'v61_stale_gamma' in steering and steering['v61_stale_gamma'] is not None:
            if type(steering['v61_stale_gamma']) not in (int, float) or not 0.0 < float(steering['v61_stale_gamma']) <= 1.0:
                raise ValueError('steering.v61_stale_gamma must lie in (0, 1]')
        if 'cs_opd_filter' in steering and type(steering['cs_opd_filter']) is not bool:
            raise ValueError('steering.cs_opd_filter must be a JSON boolean')
        if 'cs_opd_tau' in steering and steering['cs_opd_tau'] is not None:
            if type(steering['cs_opd_tau']) not in (int, float) or float(steering['cs_opd_tau']) < 0.0:
                raise ValueError('steering.cs_opd_tau must be a nonnegative number')
        if 'teacher_reference_rollouts' in config:
            path = config['teacher_reference_rollouts']
            if not isinstance(path, str) or not path.strip():
                raise ValueError('teacher_reference_rollouts must be a nonempty path')
            if 'teacher_reference_sampling' in config:
                raise ValueError('Choose teacher_reference_rollouts or online reference sampling, not both')
        if 'teacher_reference_sampling' in config:
            reference = config['teacher_reference_sampling']
            fields = {'temperature', 'top_p', 'top_k', 'presence_penalty'}
            if not fields <= reference.keys() <= fields | {'max_response_tokens'}:
                raise ValueError('teacher_reference_sampling requires temperature, top_p, top_k and presence_penalty, with optional max_response_tokens')
            if 'max_response_tokens' in reference:
                length = reference['max_response_tokens']
                if type(length) is not int or length < 1:
                    raise ValueError('teacher_reference_sampling.max_response_tokens must be a positive integer')
    if method == 'static':
        if not {'operator', 'alpha', 'teacher_layer', 'bank'} <= steering.keys():
            raise ValueError('Static steering requires operator, alpha, teacher_layer, and bank')
        if steering['bank'] is not None and not (isinstance(steering['bank'], str) and steering['bank'].strip()):
            raise ValueError('steering.bank must be a non-empty path or null')
        if schedule == 'formal' and steering['bank'] is None:
            profile = config['gpu'].get('profile')
            if profile not in (*DEDICATED_GPU_PROFILES, SINGLE_GPU_PROFILE) and len(ids) != 2:
                raise ValueError('Automatic static bank preparation requires a dedicated teacher profile or a shared pool of one or two GPUs')
            if 'preparation' not in steering:
                raise ValueError('Automatic static bank preparation requires steering.preparation')


def training_arguments(config, mode, *, experiment, bank=None):
    training, evaluation, checkpoint, gpu, steering = (
        config[key] for key in ('training', 'evaluation', 'checkpoint', 'gpu', 'steering'))
    method = config['method']
    if method == 'static':
        sampling = config['sampling']
        score_context = sampling['score_context_tokens']
    else:
        sampling = config['student_sampling']
        score_context = config['teacher_scoring']['max_context_tokens']
    flags = {
        'config': experiment, 'run-name': config['run_name'], 'train-output-root': config['train_output_root'],
        'resume-from': training.get('extend_from'),
        'loss': training['loss'], 'anchor-coef': training.get('anchor_coef'),
        'reference-model': training.get('reference_model'),
        'learning-rate': training['learning_rate'],
        'batch-size': training['batch_size'], 'total-steps': training['total_steps'],
        'max-response-length': sampling['max_response_tokens'], 'score-max-model-len': score_context,
        'evaluation-max-response-length': evaluation.get('max_response_tokens', sampling['max_response_tokens']),
        'presence-penalty': sampling['presence_penalty'],
        'evaluation-freq': (training['total_steps'] + 1 if config['schedule'] == 'quick' and evaluation['every'] in (0, -1, None) else evaluation['every']),
        'save-freq': checkpoint['archive_every'], 'checkpoint-retention': checkpoint['retention'],
        'gpu-ids': ','.join(map(str, gpu['ids'])), 'wait-seconds': gpu['wait_seconds'],
        'gpu-profile': gpu.get('profile'), 'student-vllm-runner': gpu.get('student_vllm_runner'),
        'rollout-memory': gpu.get('rollout_memory'),
        'alpha': steering['alpha'], 'operator': steering.get('operator'),
        'teacher-layer': steering.get('teacher_layer'), 'sv-bank': bank,
    }
    if gpu.get('rollout_exclude_ids'):
        flags['student-rollout-exclude-gpus'] = ','.join(map(str, gpu['rollout_exclude_ids']))
    if training.get('lr_scheduler') is not None and method in ('dynamic', 'vanilla'):
        flags['lr-scheduler'] = training['lr_scheduler']
    if training.get('min_lr_ratio') is not None and method in ('dynamic', 'vanilla'):
        flags['min-lr-ratio'] = training['min_lr_ratio']
    if method == 'dynamic':
        flags['sv-max-context-len'] = steering['sv_max_context_len']
        flags['reference-max-tokens'] = config.get('teacher_reference_sampling', {}).get('max_response_tokens')
        if 'probe_set' in steering:
            flags['sv-probe-set'] = steering['probe_set']
            flags['sv-probe-teacher-pools'] = steering['probe_teacher_pools']
        if 'ema_beta' in steering:
            flags['sv-ema-beta'] = steering['ema_beta']
        if steering.get('prefix_tokens') is not None:
            flags['sv-prefix-tokens'] = steering['prefix_tokens']
        if steering.get('teacher_layers') is not None:
            flags['sv-teacher-layers'] = ','.join(map(str, steering['teacher_layers']))
        if steering.get('layer_alphas') is not None:
            flags['sv-layer-alphas'] = ','.join(map(str, steering['layer_alphas']))
        if steering.get('apply_prefix_tokens') is not None:
            flags['sv-apply-prefix-tokens'] = steering['apply_prefix_tokens']
        if steering.get('apply_low_entropy_quantile') is not None:
            flags['sv-apply-low-entropy-quantile'] = steering['apply_low_entropy_quantile']
        if steering.get('orth_axes') is not None:
            flags['sv-orth-axes'] = steering['orth_axes']
        if steering.get('zeroleak_gamma') is not None:
            flags['sv-zeroleak-gamma'] = steering['zeroleak_gamma']
        if steering.get('tangent_gamma') is not None:
            flags['sv-tangent-gamma'] = steering['tangent_gamma']
        if steering.get('tangent_err_floor') is not None:
            flags['sv-tangent-err-floor'] = steering['tangent_err_floor']
        if steering.get('student_sv_path') is not None:
            flags['sv-student-sv-path'] = steering['student_sv_path']
            flags['sv-student-layer'] = steering['student_layer']
            flags['sv-student-alpha'] = steering['student_alpha']
        if steering.get('frozen_bank') is not None:
            flags['sv-frozen-bank'] = steering['frozen_bank']
        if steering.get('variant') is not None:
            flags['sv-variant'] = steering['variant']
        if steering.get('disc_alpha') is not None:
            flags['sv-disc-alpha'] = steering['disc_alpha']
        if steering.get('eqdepth_disc_bank') is not None:
            flags['sv-eqdepth-disc-bank'] = steering['eqdepth_disc_bank']
        if steering.get('disc_min_position') is not None:
            flags['sv-disc-min-position'] = steering['disc_min_position']
        if steering.get('style_anchor_coef') is not None:
            flags['sv-style-anchor-coef'] = steering['style_anchor_coef']
        if steering.get('term_teacher_pools') is not None:
            flags['sv-term-teacher-pools'] = steering['term_teacher_pools']
            flags['sv-term-alpha'] = steering['term_alpha']
            if steering.get('term_closing_tokens') is not None:
                flags['sv-term-closing-tokens'] = steering['term_closing_tokens']
            if steering.get('term_apply_tokens') is not None:
                flags['sv-term-apply-tokens'] = steering['term_apply_tokens']
            if steering.get('term_operator') is not None:
                flags['sv-term-operator'] = steering['term_operator']
        if steering.get('ht_tau') is not None:
            flags['sv-ht-tau'] = steering['ht_tau']
        if steering.get('history_probe_set') is not None:
            flags['sv-history-probe-set'] = steering['history_probe_set']
        if steering.get('contrastive_student_mode') is not None:
            flags['sv-contrastive-student-mode'] = steering['contrastive_student_mode']
        if steering.get('cs_opd_tau') is not None:
            flags['sv-cs-opd-tau'] = steering['cs_opd_tau']
        if steering.get('v61_srpo_lambda_grpo') is not None:
            flags['v61-srpo-lambda-grpo'] = steering['v61_srpo_lambda_grpo']
        if steering.get('v61_denom_ref') is not None:
            flags['v61-denom-ref'] = steering['v61_denom_ref']
        if steering.get('v61_queue_size') is not None:
            flags['v61-queue-size'] = steering['v61_queue_size']
        if steering.get('v61_min_questions') is not None:
            flags['v61-min-questions'] = steering['v61_min_questions']
        if steering.get('v61_m0') is not None:
            flags['v61-m0'] = steering['v61_m0']
        if steering.get('v61_stale_gamma') is not None:
            flags['v61-stale-gamma'] = steering['v61_stale_gamma']
        if steering.get('v61_max_stale') is not None:
            flags['v61-max-stale'] = steering['v61_max_stale']
        if training.get('repetition_max_pattern_size') is not None:
            flags['repetition-max-pattern-size'] = training['repetition_max_pattern_size']
    argv = [mode]
    for flag, value in flags.items():
        if value is not None:
            argv.extend((f'--{flag}', str(value)))
    switches = {
        'plan-only': mode == '--check', 'overlap-metrics': config['overlap_metrics'],
        'student-vllm-sync-scheduling': gpu.get('sync_scheduling', False),
        'no-actor-activation-offload': not gpu.get('actor_activation_offload', True),
        'keep-teacher-resident': gpu.get('keep_teacher_resident', False),
        'split-a100-rollout': gpu.get('split_a100_rollout', False),
        'sv-protect-math-tokens': method == 'dynamic' and bool(steering.get('protect_math_tokens', False)),
        'sv-per-question': method == 'dynamic' and bool(steering.get('per_question', False)),
        'no-sv-inbatch-positive-only': method == 'dynamic' and (steering.get('inbatch_positive_only', True) is False),
        'sv-apply-positive-only': method == 'dynamic' and bool(steering.get('apply_positive_only', False)),
        'sv-wrong-only-update': method == 'dynamic' and bool(steering.get('wrong_only_update', False)),
        'sv-cs-opd-filter': method == 'dynamic' and bool(steering.get('cs_opd_filter', False)),
        'mask-repetitive-suffix': method in ('dynamic', 'vanilla') and bool(training.get('mask_repetitive_suffix', False)),
    }
    argv.extend(f'--{flag}' for flag, enabled in switches.items() if enabled)
    return argv


def hold_launch_lock(path, locks):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = locks.enter_context(path.open('a'))
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise ValueError(f'Another process is launching this run: {path}') from None
    # Keep the lock in the training process after exec replaces this launcher.
    os.set_inheritable(lock.fileno(), True)


def static_preparation(config, mode):
    import run_full_pipeline as pipeline

    steering = config['steering']
    gpu = config['gpu']
    single_gpu = gpu.get('profile') == SINGLE_GPU_PROFILE
    prep = steering['preparation']
    args = [
        '--gpu-ids', ','.join(map(str, gpu['ids'])),
        '--wait-seconds', str(gpu['wait_seconds']),
        '--operator', steering['operator'], '--alpha', str(steering['alpha']),
        '--teacher-layer', str(steering['teacher_layer']),
        '--sv-max-context-len', str(prep['max_context_tokens']),
        '--reference-max-tokens', str(prep['teacher_max_response_tokens']),
        '--source-max-tokens', str(prep['student_max_response_tokens']),
        '--presence-penalty', str(prep['teacher_presence_penalty']),
    ]
    source = prep.get('base_question_source')
    if single_gpu:
        args.extend(('--input-data-dir', PACKAGED_DATA, '--prep-gpu-memory', '0.96'))
        source = source or str(Path(PACKAGED_DATA) / 'questions_source.json')
    elif source is None and mode == '--check':
        source = pipeline.read_json(ROOT / 'configs/ablation.json')['base_question_source']
    if source is not None:
        args.extend(('--base-question-source', source))
    cfg, prep_command = pipeline.preparation(pipeline.parser().parse_args(args), teacher_tp=1 if single_gpu else 2)
    if single_gpu:
        prep_command[prep_command.index('--param-name') + 1] += '_teacher_tp1_single_gpu'
        cfg = pipeline.build_config(pipeline.ablation_parser().parse_args(prep_command))
    elif gpu.get('profile') in DEDICATED_GPU_PROFILES:
        prep_command[prep_command.index('--teacher-tp') + 1] = '1'
        prep_command[prep_command.index('--gpu-memory') + 1] = '0.96'
        # TP1 uses a new preparation identity. Existing TP2 results keep their paths.
        prep_command[prep_command.index('--param-name') + 1] += '_teacher_tp1'
        prep_command.extend(('--teacher-gpu-id', str(gpu['ids'][0])))
        cfg = pipeline.build_config(pipeline.ablation_parser().parse_args(prep_command))
    return cfg, prep_command


def static_bank(config, mode, env, locks):
    steering = config['steering']
    experiment = 'configs/ablation.json'
    if steering['bank'] is not None or config['schedule'] == 'quick':
        return experiment, steering['bank']

    # Use the full pipeline's preparation and committed-bank validation for new static runs.
    import run_full_pipeline as pipeline

    cfg, prep_command = static_preparation(config, mode)
    expected_bank = pipeline.component_target(cfg, 'bank_teacher') / 'S-T_global.pt'
    if mode == '--check':
        return experiment, expected_bank

    metadata = ROOT / pipeline.metadata_dir(cfg)
    hold_launch_lock(metadata / 'full_pipeline.lock', locks)
    if not (ROOT / cfg['input_data_dir'] / 'questions_source.json').is_file():
        pipeline.prepare_pool(cfg)
    preview = training_arguments(config, '--check', experiment=experiment, bank=expected_bank)
    subprocess.run([*TRAINER, *preview], env={**env, 'CUDA_VISIBLE_DEVICES': ''},
                   stdout=subprocess.DEVNULL, check=True)
    pipeline.run_command([sys.executable, 'scripts/launch_ablation.py', '--run', *prep_command], env)
    launch_config = metadata / 'launch_config.json'
    saved = pipeline.read_json(launch_config)
    receipt_fields = {'gpu_acceptance_binding', 'gpu_acceptance_receipt'}
    if {k: v for k, v in saved.items() if k not in receipt_fields} != {
            k: v for k, v in cfg.items() if k not in receipt_fields}:
        raise ValueError('Completed preparation config differs from the requested parameters')
    return launch_config, pipeline.committed_bank(cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--single-gpu', type=int, metavar='ID',
                        help='Share one physical GPU and use a separate run name')
    parser.add_argument('--rollout-memory', type=float, metavar='FRACTION',
                        help='Override only student vLLM GPU memory utilization and use a separate run name')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='Print the effective CPU training plan (default)')
    mode.add_argument('--prepare', action='store_true', help='Freeze the run plan and datasets on CPU')
    mode.add_argument('--run', action='store_true', help='Start or resume training')
    args = parser.parse_args()
    config_path = args.config.resolve()
    try:
        config = json.loads(config_path.read_text())
        if args.single_gpu is not None:
            same_gpu = config['gpu'].get('profile') == SINGLE_GPU_PROFILE and config['gpu']['ids'] == [args.single_gpu]
            config['gpu'].update(ids=[args.single_gpu], profile=SINGLE_GPU_PROFILE,
                                 split_a100_rollout=False, keep_teacher_resident=False, rollout_exclude_ids=[])
            if not same_gpu:
                config['run_name'] += f'_single_gpu{args.single_gpu}_policy0'
        if args.rollout_memory is not None:
            if not 0 < args.rollout_memory < 1:
                raise ValueError('--rollout-memory must be in (0,1)')
            config['gpu']['rollout_memory'] = args.rollout_memory
            config['run_name'] += f'_rollout{args.rollout_memory:g}'
        validate_config(config)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(f'{args.config}: {exc}')

    os.chdir(ROOT)
    launch_mode = '--run' if args.run else '--prepare' if args.prepare else '--check'
    if not args.run:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    method = config['method']
    if args.prepare and method == 'static' and config['schedule'] == 'formal' and config['steering']['bank'] is None:
        parser.error('Static formal --prepare requires an existing steering.bank path')
    source = prepare(baseline=method == 'vanilla', dynamic_sv=method == 'dynamic',
                     v7_pool=bool(config['training'].get('v7_pool', False)),
                     quick=config['schedule'] == 'quick', extend='extend_from' in config['training'],
                     external_evaluation=config['evaluation'].get('external', False))
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join((str(source), os.environ.get('PYTHONPATH', '')))}
    with ExitStack() as locks:
        experiment, bank = config_path, None
        if args.run or args.prepare:
            from steer_opd.training.paths import training_output_dir
            from steer_opd.training.verl_plan import PAIR

            output = training_output_dir(config, config['run_name'], PAIR)
            hold_launch_lock(output / 'metadata/opd_launch.lock', locks)
        if method == 'static':
            experiment, bank = static_bank(config, launch_mode, env, locks)
        command = [*TRAINER, *training_arguments(config, launch_mode, experiment=experiment, bank=bank)]
        os.execve(sys.executable, command, env)


if __name__ == '__main__':
    main()
