"""Run a memory-limited V7 probe on the local H200 with an explicit sharing budget."""
from pathlib import Path
import datetime as dt
import fcntl
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_on_idle_gpus as gpu


def launch(name):
    probes = {'pilot': ('opd', [], 0.78), 'segments': ('opd', [], 0.52), 'gradient': ('opd', [], 0.77), 'replay': ('opd', [], 0.48), 'geometry': ('easysteer', ['--capture'], 0.60), 'teacher': ('easysteer', [], 0.60),
              'update': ('opd', [], 0.55), 'update71': ('opd', ['--smooth'], 0.55),
              'generate': ('opd', ['v71'], 0.55), 'generate72': ('opd', ['v72'], 0.55)}
    env_name, args, fraction = probes[name]
    script = Path(__file__).with_name(f'v7_{name.rstrip("0123456789")}.py')
    command = [str(ROOT / f'.venv-{env_name}/bin/python'), str(script), *args]
    folder = ROOT / 'outputs/step_6_summary/v7' / f'{name}_shared_{dt.datetime.now():%Y%m%d_%H%M%S}'
    folder.mkdir(parents=True)
    record = folder / 'process.json'
    leases = ROOT / '.runtime/gpu_leases.json'
    with (ROOT / '.runtime/gpu_admission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        live = [x for x in json.loads(leases.read_text()) if x['start_ticks'] is not None
                and x['start_ticks'] == gpu.process_ticks(x['pid'])] if leases.exists() else []
        before = []
        for _ in range(2):
            row = next(r for r in gpu.snapshot() if r['index'] == 0)
            total = int(subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=memory.total',
                                                 '--format=csv,noheader,nounits'], text=True))
            if ('H200' not in row['name'] or row['project_owned'] or any(row['uuid'] in x['uuids'] for x in live)
                    or total * (1-fraction) - row['memory_mib'] < 24576):
                raise RuntimeError(f'Insufficient headroom or another project run on device 0: {row}')
            before.append(row)
            if len(before) == 1:
                time.sleep(2)
        info = dict(command=command, before=before, mode='shared_probe', memory_fraction=fraction,
                    started_at=dt.datetime.now(dt.timezone.utc).isoformat())
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=row['uuid'], STEER_OPD_GPU_ADMISSION=str(record),
                   V7_MEMORY_FRACTION=str(fraction), PYTHONUNBUFFERED='1')
        child = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True)
        info.update(pid=child.pid, start_ticks=gpu.process_ticks(child.pid))
        gpu.write_json(record, info)
        live.append(dict(pid=child.pid, start_ticks=info['start_ticks'], uuids=[row['uuid']], process_record=str(record)))
        gpu.write_json(leases, live)
    print(record, flush=True)
    try:
        info['exit_code'] = child.wait()
    except BaseException:
        gpu.stop_owned_group(child, info['start_ticks'])
        raise
    finally:
        info['finished_at'] = dt.datetime.now(dt.timezone.utc).isoformat()
        gpu.write_json(record, info)
    return info['exit_code']


if __name__ == '__main__':
    raise SystemExit(launch(sys.argv[1]))
