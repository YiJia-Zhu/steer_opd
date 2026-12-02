import json
from types import SimpleNamespace

import pytest
import torch

from steer_opd.training.failure_report import configure_token_trace, save_failure_report


def test_failure_report_uses_only_the_failed_attempt(tmp_path):
    logs = tmp_path / 'logs'
    logs.mkdir()
    console = logs / 'console.log'
    events = logs / 'training_events.jsonl'
    console.write_text('CUDA out of memory from old attempt\n')
    events.write_text(json.dumps({'event': 'optimizer_update_committed', 'step': 1}) + '\n')
    offsets = {path.name: path.stat().st_size for path in (console, events)}
    with console.open('a') as stream:
        stream.write('\x1b[36mAssertion `index out of bounds: 0 <= tmp1 < 151936` failed.\x1b[0m\n')
        stream.write('Dumping scheduler output for model execution: SchedulerOutput(scheduled_new_reqs=[], '
                     'num_output_tokens=[35, 37], total_num_scheduled_tokens=2)\n')
        stream.write('(Runner pid=52) Unhandled error: ray::Worker.update_actor() (pid=53, ip=127.0.0.1)\n')
        stream.write('(Runner pid=52)   File "/tmp/activation_offload.py", line 493, in wrapped_method\n')
        stream.write('(Runner pid=52) torch.AcceleratorError: CUDA error: invalid resource handle\n')
        stream.write('(raylet) 4 Workers (tasks / actors) killed due to memory pressure (OOM)\n')
    with events.open('a') as stream:
        stream.write(json.dumps({'event': 'phase_end', 'status': 'completed', 'step': 0,
                                 'phase': 'bare_student_benchmark_evaluation'}) + '\n')
        stream.write(json.dumps({'event': 'resources', 'time': 'during update', 'gpus': [{'memory_mib': 1234}],
                                 'host_memory': {'total_bytes': 1000, 'available_bytes': 10}}) + '\n')
        stream.write(json.dumps({'event': 'phase_end', 'status': 'failed', 'step': 1, 'phase': 'student_update',
                                 'seconds': 5.6, 'valid_tokens': 762268}) + '\n')
        stream.write(json.dumps({'event': 'resources', 'time': 'after shutdown', 'gpus': [{'memory_mib': 15}],
                                 'host_memory': {'total_bytes': 1000, 'available_bytes': 900}}) + '\n')
    record = {'pid': 42, 'gpus': [{'index': 3}], 'log_offsets': offsets}
    launch = tmp_path / 'launch'
    save_failure_report(launch, logs, record, 1)
    report = json.loads((launch / 'failure.json').read_text())
    assert report['exit_code'] == 1
    assert report['committed_updates_this_attempt'] == 0
    assert report['last_completed_evaluation_this_attempt'] == 0
    assert 'cuda_out_of_memory' not in report['console_evidence']
    assert report['console_evidence']['cuda_index_assert']['byte_offset'] == offsets['console.log']
    assert report['console_evidence']['cuda_index_assert']['message'].startswith('Assertion')
    assert report['vllm_scheduler'] == {'no_new_requests': True, 'scheduled_tokens': 2,
                                        'cached_requests': 2, 'cached_output_tokens_range': [35, 37]}
    assert report['first_failed_phase']['phase'] == 'student_update'
    assert report['first_failed_phase']['valid_tokens'] == 762268
    assert report['last_resources_before_failure']['time'] == 'during update'
    assert report['last_resources']['time'] == 'after shutdown'
    assert report['lowest_host_memory_sample'] == {'time': 'during update', 'total_bytes': 1000, 'available_bytes': 10}
    assert 'ray_host_oom' in report['console_evidence']
    cuda = report['console_evidence']['cuda_invalid_resource_handle']
    assert cuda['ray_task'] == {'name': 'Worker.update_actor', 'pid': 53}
    assert cuda['reported_trace_frames'][-1]['path'] == '/tmp/activation_offload.py'
    assert cuda['reported_trace_frames'][-1]['line'] == 493


def test_failure_report_matches_vllm_errors_to_the_admitted_gpu(tmp_path):
    logs = tmp_path / 'logs'
    logs.mkdir()
    (logs / 'console.log').write_text(
        '(vLLMHttpServer pid=50) INFO:vLLMHttpServer, replica_rank: 2, node_rank: 0, '
        'CUDA_VISIBLE_DEVICES: GPU-third, master_address: 127.0.0.1\n'
        '(vLLMHttpServer pid=50) Assertion `idx_dim >= 0 && "scatter gather kernel index out of bounds"` failed.\n'
        '(vLLMHttpServer pid=50) Dumping scheduler output for model execution: SchedulerOutput('
        "scheduled_new_reqs=[], scheduled_cached_reqs=CachedRequestData(req_ids=['a', 'b'], "
        'num_computed_tokens=[650, 660], num_output_tokens=[579, 581]), total_num_scheduled_tokens=2)\n'
        'ray.exceptions.RayTaskError(ValueError): ray::vLLMHttpServer.generate() (pid=50, ip=127.0.0.1)\n'
        '  File "/test/utils.py", line 189, in extract_response_topk_logprobs\n'
        'ValueError: sampler top-k ids must be nonnegative and log-probs must be finite or -inf\n'
    )
    (logs / 'training_events.jsonl').touch()
    record = {'pid': 42, 'gpus': [{'uuid': 'GPU-third', 'index': 3}],
              'log_offsets': {'console.log': 0, 'training_events.jsonl': 0}}
    launch = tmp_path / 'launch'
    save_failure_report(launch, logs, record, 1)
    report = json.loads((launch / 'failure.json').read_text())
    evidence = report['console_evidence']
    replica = {'pid': 50, 'replica_rank': 2, 'node_rank': 0,
               'cuda_visible_devices': ['GPU-third'], 'physical_gpu_ids': [3]}
    assert evidence['cuda_index_assert']['vllm_replica'] == replica
    assert evidence['vllm_scheduler_dump']['vllm_replica'] == replica
    assert evidence['sampler_topk_validation']['vllm_replica'] == replica
    assert evidence['sampler_topk_validation']['reported_trace_frames'][0]['line'] == 189
    assert report['vllm_scheduler']['cached_request_sample'] == [
        {'request_id': 'a', 'num_computed_tokens': 650, 'num_output_tokens': 579},
        {'request_id': 'b', 'num_computed_tokens': 660, 'num_output_tokens': 581},
    ]


@pytest.mark.parametrize('soname, compatible', [('libcudart.so.13', True), ('libcudart.so.11.0', False)])
def test_flash_attention_check_uses_linked_cuda_runtime(monkeypatch, soname, compatible):
    from steer_opd.training import verl_entry

    monkeypatch.setattr(torch.version, 'cuda', '13.0')
    monkeypatch.setattr(verl_entry, 'find_spec', lambda _: SimpleNamespace(origin='/test/flash_attn_2_cuda.so'))
    monkeypatch.setattr(verl_entry.shutil, 'which', lambda _: '/test/readelf')
    monkeypatch.setattr(verl_entry.subprocess, 'check_output',
                        lambda *args, **kwargs: f'(NEEDED) Shared library: [{soname}]')
    if compatible:
        assert verl_entry.check_flash_attention_runtime()['flash_cudart_sonames'] == [soname]
    else:
        with pytest.raises(RuntimeError, match='FlashAttention CUDA runtime mismatch'):
            verl_entry.check_flash_attention_runtime()


def test_trace_configuration_retains_the_original_sampling_settings(tmp_path):
    from omegaconf import OmegaConf

    rollout = {'top_k': 20, 'engine_kwargs': {'vllm': {'max_logprobs': 16, 'logprobs_mode': 'raw_logprobs'}}}
    cfg = OmegaConf.create({'actor_rollout_ref': {'rollout': rollout}, 'ray_kwargs': {'ray_init': {}}})
    OmegaConf.set_struct(cfg, True)
    configure_token_trace(cfg, tmp_path / 'process.json')
    result = cfg.actor_rollout_ref.rollout
    assert result.top_k == 20
    assert result.engine_kwargs.vllm.max_logprobs == 16
    assert result.engine_kwargs.vllm.logprobs_mode == 'raw_logprobs'
    assert result.engine_kwargs.vllm.worker_cls.endswith('.TokenTraceWorker')
    assert cfg.ray_kwargs.ray_init.runtime_env.env_vars.STEER_OPD_ROLLOUT_TOKEN_TRACE_DIR == str(
        tmp_path / 'rollout_token_trace')


def test_rollout_router_excludes_only_the_admitted_physical_gpu(tmp_path, monkeypatch):
    import ray
    from steer_opd.training.rollout_routes import configure_rollout_routes

    monkeypatch.setattr(ray, 'get', lambda value: value)
    addresses = ['a', 'b', 'c']
    active = addresses.copy()
    workers = [SimpleNamespace(__ray_call__=SimpleNamespace(remote=lambda _, uuid=uuid: [uuid]))
               for uuid in ('GPU-third', 'GPU-first', 'GPU-second')]
    manager = SimpleNamespace(
        get_replicas=lambda: [SimpleNamespace(workers=[worker]) for worker in workers],
        get_addresses=lambda: addresses,
        global_load_balancer=SimpleNamespace(
            remove_servers=SimpleNamespace(remote=lambda items: [active.remove(item) for item in items]),
            get_all_servers=SimpleNamespace(remote=lambda: active),
        ),
    )
    plan = {'settings': {'gpu_pool': [1, 2, 3], 'student_rollout_exclude_gpus': [3]},
            'shared_admission': {'gpu_uuids': ['GPU-teacher', 'GPU-first', 'GPU-second', 'GPU-third'],
                                 'gpu_ids': [0, 1, 2, 3]}}
    configure_rollout_routes(manager, plan, tmp_path)
    assert active == ['b', 'c']
    record = json.loads((tmp_path / 'training_events.jsonl').read_text())
    assert record['serving_gpu_ids'] == [1, 2] and record['fsdp_gpu_ids'] == [1, 2, 3]


def test_trace_distinguishes_bad_sample_from_bad_embedding_input(tmp_path, monkeypatch):
    pytest.importorskip('vllm.v1.worker.gpu.model_runner')
    from steer_opd.training.rollout_token_trace import GPUModelRunner, TokenTraceModelRunner

    runner = object.__new__(TokenTraceModelRunner)
    runner.vocab_size = 12
    runner.trace_dir = tmp_path
    runner.trace_sampled = {}
    batch = SimpleNamespace(input_ids=torch.tensor([3, 4]), query_start_loc_np=[0, 1, 2],
                            idx_mapping_np=[8, 9], num_reqs=2, req_ids=['a', 'b'],
                            positions=torch.tensor([31, 32]), is_prefilling_np=[False, False],
                            num_tokens=2, num_tokens_after_padding=2, has_prefill=False)
    monkeypatch.setattr(GPUModelRunner, 'prepare_inputs', lambda *args: batch)
    forwarded = []
    monkeypatch.setattr(GPUModelRunner, 'postprocess_sampled', lambda *args: forwarded.append(args))
    descriptor = SimpleNamespace(cg_mode='FULL')
    assert runner.prepare_inputs(None, None, descriptor, 0) is batch
    mapping = torch.tensor([8, 9])
    counts = torch.tensor([1, 0])
    runner.postprocess_sampled(mapping, torch.tensor([[5], [-1]]), counts, None)
    assert len(forwarded) == 1  # An unsampled row may contain a sentinel.
    batch.input_ids[0] = -1
    with pytest.raises(RuntimeError, match='Invalid rollout token ID'):
        runner.prepare_inputs(None, None, descriptor, 0)
    packet, = tmp_path.glob('worker_*.json')
    received = json.loads(packet.read_text())
    assert received['stage'] == 'embedding_input'
    assert received['request_id'] == 'a' and received['position'] == 31
    assert received['previous_sampled_token_ids'] == [5]
    with pytest.raises(RuntimeError, match='Invalid rollout token ID'):
        runner.postprocess_sampled(mapping, torch.tensor([[12], [5]]), counts, None)
    sampled = json.loads(packet.read_text())
    assert sampled['stage'] == 'sampler_output'
    assert sampled['token_id'] == 12 and sampled['request_id'] == 'a'
    assert len(forwarded) == 1
    monkeypatch.setattr(GPUModelRunner, 'load_model', lambda *args: None)
    runner.sampler = SimpleNamespace(sample=lambda *args: (torch.tensor([5, 12]), None))
    runner.load_model()
    with pytest.raises(RuntimeError, match='Invalid rollout token ID'):
        runner.sampler.sample(None, mapping)
    sampled = json.loads(packet.read_text())
    assert sampled['stage'] == 'sampler_output_before_logprobs' and sampled['request_id'] == 'b'


def test_v1_token_trace_records_bad_id_before_gather(tmp_path, monkeypatch):
    pytest.importorskip('vllm.v1.worker.gpu.model_runner')
    from steer_opd.training.rollout_token_trace import trace_v1_sampling

    sampled = torch.tensor([4, 5])
    runner = SimpleNamespace(sampler=SimpleNamespace(sample=lambda logits, **kwargs: (sampled, None)),
                             input_batch=SimpleNamespace(req_ids=['a', 'b']))
    monkeypatch.setenv('VERL_REPLICA_RANK', '2')
    trace_v1_sampling(runner, tmp_path)
    logits = torch.zeros(2, 12)
    assert runner.sampler.sample(logits=logits, sampling_metadata=None)[0] is sampled
    assert list(tmp_path.iterdir()) == []
    sampled[1] = 12
    with pytest.raises(RuntimeError, match='Invalid rollout token ID'):
        runner.sampler.sample(logits=logits, sampling_metadata=None)
    packet, = tmp_path.glob('worker_*.json')
    record = json.loads(packet.read_text())
    assert record['runner'] == 'v1' and record['replica_rank'] == '2'
    assert record['stage'] == 'sampler_output_before_logprobs'
    assert record['token_id'] == 12 and record['request_id'] == 'b' and record['sampler_row'] == 1
