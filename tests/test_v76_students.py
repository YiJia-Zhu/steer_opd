"""Keep each student swap tied to the original formal step-24 protocols."""
import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'runtime/training')]


@pytest.mark.parametrize('name', ['vanilla', 'v76g'])
@pytest.mark.parametrize('tag, student', [
    ('granite41_3b', 'granite-4.1-3b'),
    ('olmo3_7b', 'Olmo-3-7B-Instruct'),
    ('r1_distill_15b', 'DeepSeek-R1-Distill-Qwen-1.5B'),
])
def test_student_swap(name, tag, student):
    from run_opd import validate_config
    from steer_opd.training.paths import training_output_dir

    configs = ROOT / 'configs/opd'
    original = json.loads((configs / f'dapo_tpass_{name}_step24_rope32.json').read_text())
    actual = json.loads((configs / f'{tag}_{name}_step24.json').read_text())
    original['student'] = original['tokenizer_paths']['student'] = f'assets/models/{student}'
    original['run_name'] = original['run_name'].replace('formal_', f'formal_{tag}_', 1)
    if (tag, name) != ('granite41_3b', 'vanilla'):
        original['teacher_scoring']['max_context_tokens'] = 49152
    if (tag, name) == ('granite41_3b', 'v76g'):
        original['training']['extend_from'] = (
            'outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_granite-4.1-3b/'
            'dapo_tpass_n10336_opd_train_v1/shared/'
            'formal_granite41_3b_dapo_tpass_v76g_step24_lr1e6_maskrep_16k_gpu0_rope32_shared60/'
            'checkpoints/global_step_16'
        )
        original['run_name'] = original['run_name'].replace('_v76g_', '_v76g_ctx49k_', 1)
    assert actual == original
    validate_config(actual)
    out = training_output_dir(actual, actual['run_name'], 'legacy')
    assert out.parts[-4:] == (f'T_Qwen3.5-35B-A3B_S_{student}', 'dapo_tpass_n10336_opd_train_v1',
                             'shared', actual['run_name'])
    assert training_output_dir({}, 'test', 'legacy').parts[-2:] == ('legacy', 'test')


@pytest.mark.parametrize('arch', ['granite', 'qwen2'])
def test_default_rope_matches_native_at_long_positions(arch):
    from actor_linear_backward import configure_actor_rope
    from transformers import GraniteConfig, Qwen2Config
    from transformers.models.granite.modeling_granite import GraniteRotaryEmbedding
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

    config = GraniteConfig(hidden_size=2560, num_attention_heads=40, max_position_embeddings=131072,
                           rope_parameters={'rope_type': 'default', 'rope_theta': 10_000_000.0})
    actor = GraniteRotaryEmbedding(config)
    if arch == 'qwen2':
        actor = Qwen2RotaryEmbedding(Qwen2Config(hidden_size=1536, num_attention_heads=12,
                                    rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0}))
    x = torch.empty(1, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2048, 8192, 16383, 16384, 16385, 32769]])
    expected = actor(x, ids)
    configure_actor_rope(actor)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        got = actor(x, ids)
    for a, b in zip(expected, got, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert b[0, 4, 0] != b[0, 5, 0]
    actor.inv_freq = actor.inv_freq.bfloat16()
    with pytest.raises(ValueError, match='FP32'):
        configure_actor_rope(actor)


def test_olmo_keeps_native_yarn_and_sliding_frequencies():
    from actor_linear_backward import configure_actor_rope
    from transformers import Olmo3Config
    from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding

    config = Olmo3Config(max_position_embeddings=65536, rope_parameters={
        'full_attention': dict(rope_type='yarn', factor=8.0, original_max_position_embeddings=8192,
                               attention_factor=1.2079441541679836, rope_theta=500000.0),
        'sliding_attention': dict(rope_type='default', rope_theta=500000.0),
    })
    actor = Olmo3RotaryEmbedding(config)
    x = torch.empty(1, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 4095, 4096, 8192, 16384, 16385, 32769]])
    expected = {k: actor(x, ids, k) for k in actor.layer_types}
    assert expected['full_attention'][0][0, 0, 0] > expected['sliding_attention'][0][0, 0, 0]
    configure_actor_rope(actor)
    for k, pair in expected.items():
        with torch.autocast('cpu', dtype=torch.bfloat16):
            got = actor(x, ids, layer_type=k)
        for a, b in zip(pair, got, strict=True):
            assert b.dtype == torch.float32
            torch.testing.assert_close(a, b, atol=0, rtol=0)
