import asyncio
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from steer_opd.training.rollout_seeds import ROLLOUT_GROUP_FIELD, question_rollout_groups


@pytest.fixture
def split_rollout():
    from steer_opd.training.verl_entry import activate_verl

    activate_verl()
    from steer_opd.training import split_rollout

    return split_rollout


def test_split_routes_64_requests_per_server_without_reordering(split_rollout):
    from steer_opd.training.verl_agent import _RolloutServer

    questions = [f'q{i}' for i in range(32)] * 4
    groups = question_rollout_groups(questions).tolist()
    assert groups == ([0] * 16 + [1] * 16) * 4
    assert question_rollout_groups(['a', 'b', 'c', 'a']).tolist() == [0, 0, 1, 0]
    router = split_rollout.QuestionSplitRouter({'3090': '3090-server', 'a100': 'a100-server'})

    class Client:
        async def generate(self, request_id, sampling_params):
            assert ROLLOUT_GROUP_FIELD not in sampling_params
            address, server = router.acquire_server(request_id)
            router.release_server(address)
            return SimpleNamespace(server=server, token_ids=[1], stop_reason=None, extra_fields={})

    async def generate():
        server = _RolloutServer(Client())
        return await asyncio.gather(*(
            server.generate(request_id=str(i), sampling_params={ROLLOUT_GROUP_FIELD: group})
            for i, group in enumerate(groups)
        ))

    assert [result.server for result in asyncio.run(generate())] == [
        'a100-server' if group else '3090-server' for group in groups
    ]
    assert router.get_total_inflight() == 0


def test_vllm_cli_omits_scheduler_limits_for_both_servers(split_rollout):
    from verl.workers.rollout.vllm_rollout.utils import build_cli_args_from_config

    server = object.__new__(split_rollout.SplitRolloutServer)
    for size in (1, 4):
        server.config = SimpleNamespace(data_parallel_size=size)
        engine_kwargs = {}
        server._preprocess_engine_kwargs(engine_kwargs)
        cli = build_cli_args_from_config({
            'max_num_seqs': 256, 'max_num_batched_tokens': 32768,
            'data_parallel_size': size, **engine_kwargs,
        })
        assert cli == ['--data_parallel_size', str(size)]
        assert server._dp_rank_for_session('opd-session') is None


def test_sleep_and_weight_install_reach_every_dp_rank(split_rollout):
    server = object.__new__(split_rollout.SplitRolloutServer)
    server.config = SimpleNamespace(data_parallel_size=4)
    server.model_config = SimpleNamespace(lora_rank=0, lora={})
    all_ranks = AsyncMock(side_effect=[[['ok']] * 4, [None] * 4, [None] * 4])
    server.engine = SimpleNamespace(
        engine_core=SimpleNamespace(call_utility_all_async=all_ranks), is_sleeping=AsyncMock(return_value=True),
    )

    async def run():
        assert await server.collective_rpc('update_weights_from_ipc') == ['ok'] * 4
        await server._sleep_hybrid()

    asyncio.run(run())
    assert [call.args[0] for call in all_ranks.call_args_list] == [
        'collective_rpc', 'sleep', 'reset_encoder_cache',
    ]


def test_a100_weight_transfer_routes_one_sender_and_preserves_version(split_rollout):
    from steer_opd.training.rollout_weight_transfer import A100WeightTransfer

    trainer, receiver = A100WeightTransfer.build_topology(4, 1, [1234, None, None, None, None])
    assert trainer == {'rank': [0, -1, -1, -1], 'port': [1234] * 4}
    assert receiver == {'rank': [1], 'port': [1234]}

    messages, tensors = deque(), deque()
    sender = A100WeightTransfer(2048, is_master=True)
    sender.rank, sender.device = 0, 'cpu'
    sender.group = SimpleNamespace(broadcast_obj=lambda message, src: messages.append(message))
    sender._broadcast = lambda tensor: tensors.append(tensor.clone())
    target = A100WeightTransfer(2048)
    target.device = 'cpu'
    target.group = SimpleNamespace(broadcast_obj=lambda message, src: messages.popleft())
    target._broadcast = lambda tensor: tensor.copy_(tensors.popleft())

    async def transfer():
        weight = torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)
        await sender.send_weights(iter([('weight', weight)]), global_steps=7)
        [(name, received)] = [item async for item in target.receive_weights(global_steps=7)]
        assert name == 'weight' and torch.equal(weight, received)
        await sender.send_weights(iter([]), global_steps=8)
        with pytest.raises(RuntimeError, match='version differs'):
            await anext(target.receive_weights(global_steps=7))

    asyncio.run(transfer())


def test_weight_updates_wait_for_a100_before_resuming_3090_rollout(split_rollout, monkeypatch):
    from verl.checkpoint_engine import CheckpointEngineManager
    from verl.workers.config.rollout import CheckpointEngineConfig

    calls = []

    def init(self, config, actor_wg, replicas):
        self.backend = config.backend
        self.replicas = replicas

    async def sync(self, step):
        calls.append((self.backend, step, [replica.replica_rank for replica in self.replicas]))
        if step == 8 and self.backend != 'naive':
            raise RuntimeError('A100 sync failed')

    monkeypatch.setattr(CheckpointEngineManager, '__init__', init)
    monkeypatch.setattr(CheckpointEngineManager, 'update_weights', sync)
    manager = split_rollout.SplitCheckpointManager(
        CheckpointEngineConfig(backend='steer_opd_a100'), object(),
        [SimpleNamespace(replica_rank=0), SimpleNamespace(replica_rank=1)],
    )
    manager.update_weights(7)
    with pytest.raises(RuntimeError, match='A100 sync failed'):
        manager.update_weights(8)
    assert calls == [('steer_opd_a100', 7, [1]), ('naive', 7, [0, 1]), ('steer_opd_a100', 8, [1])]
