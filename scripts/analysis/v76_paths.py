"""Immutable run labels for raw and SFT54 initializations."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/step_6_summary/transfer'
MODELS = {
    'granite': 'granite-4.1-3b',
    'deepseek': 'DeepSeek-R1-Distill-Qwen-1.5B',
    'olmo': 'Olmo-3-7B-Instruct',
}
TAGS = {'granite': 'granite41_3b', 'deepseek': 'r1_distill_15b', 'olmo': 'olmo3_7b'}
TAGS.update({key + '_sft54': tag + '_sft54' for key, tag in list(TAGS.items())})
R1_CLOSED = 'deepseek_closed_sft54'
TAGS[R1_CLOSED] = 'r1_distill_15b_closed_sft54'
GRANITE_DEDUP = 'granite_dedup_sft54'
TAGS[GRANITE_DEDUP] = 'granite41_3b_dedup_sft54'
R1_LOW = 'deepseek_low_sft54'
LOW_KEYS = {k: k + '_low_sft54' for k in MODELS}
TAGS.update({v: TAGS[k] + '_low_sft54' for k, v in LOW_KEYS.items()})
REQUIRED = ('granite_sft54', 'deepseek_sft54', 'olmo_sft54')
QWEN_LOW = 'qwen_low_sft54'
MODELS['qwen'] = 'Qwen3-4B'
TAGS.update(qwen='qwen3_4b', qwen_low_sft54='qwen3_4b_low_sft54')
COMMON_LOW = (*LOW_KEYS.values(), QWEN_LOW)
FIRST = {key: BASE / key / 'first' for key in TAGS}
FIRST['granite'] = BASE.parent / 'granite41_3b/steps24/v76g/01'
FIRST['olmo'] = BASE.parent / 'olmo3_7b/steps24/vanilla/01'


def original_key(key):
    if key == GRANITE_DEDUP:
        return 'granite'
    return 'deepseek' if key == R1_CLOSED else key.removesuffix('_sft54').removesuffix('_low')


def student(key):
    if key.endswith('_sft54'):
        rate = '2e6' if key in COMMON_LOW else '2e5'
        return f'outputs/step_4_train/sft_coldstart/{TAGS[key]}_dapo_tpass_n2048_le8k_lr{rate}_bs32_ep1_ordered_seed42/hf_model'
    return 'assets/models/' + MODELS[key]
