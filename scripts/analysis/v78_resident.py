"""Run both updates in Slurm, optionally resuming a saved first update."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def memory_file():
    """Some Conda builds omit the Python binding even on Linux with glibc support."""
    if hasattr(os, "memfd_create"):
        return os.memfd_create("v78-gradient")
    import ctypes
    create = ctypes.CDLL(None, use_errno=True).memfd_create
    create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    create.restype = ctypes.c_int
    fd = create(b"v78-gradient", 1)  # MFD_CLOEXEC
    if fd < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return fd


def wait_for(path, seconds=240):
    end = time.monotonic()+seconds
    print("waiting for", path, flush=True)
    while not (path.is_file() and path.stat().st_size):
        if time.monotonic() > end:
            raise TimeoutError(path)
        time.sleep(2.)


def layout(key):
    directory = {"olmo": "Olmo-3-7B-Instruct", "granite": "granite-4.1-3b", "qwen": "Qwen3-4B",
                 "deepseek": "DeepSeek-R1-Distill-Qwen-1.5B"}
    if key not in directory:
        raise ValueError("Unknown remote student")
    return Path(os.environ.get("V78_RESIDENT_MODEL", Path.home()/"data/huggingface_models"/directory[key]))


def required_space(model, *, persist=False):
    # The original shards and the two outputs use the same BF16 tensor shapes.
    total = sum(p.stat().st_size for p in model.glob("model*.safetensors"))
    if not total:
        raise FileNotFoundError(model)
    return (4 if persist else 2)*total + 3*(1 << 30)


def check_resume(folder, workers, checkpoint_id):
    from v77_train import fingerprint
    if any((folder/name).exists() for name in ("second.json", "choose2.pt", "query2.pt", "support2.pt", "scores.sha256",
                                               "student.json", "student.result.json", "teacher.json", "teacher.result.json",
                                               "query2.result.pt", "step2.pt", "update2.json", "model2", "eval.json")):
        raise FileExistsError("Second batch has already been started on disk")
    info = json.loads((folder/"update1.json").read_text())
    pilot = json.loads((folder/"pilot.json").read_text())
    backward = "v7_gradient.py" if folder.name == "u77_med8" else "v78_shared_loss.py"
    if (info["arm"] != folder.name or info["step"] != 1 or info.get("gradient_storage") == "job_memory"
            or info["binding"] != fingerprint(folder/"step1.pt")
            or info["worker"] != fingerprint(workers/"v77_worker.py")
            or info["optimizer_source"] != fingerprint(workers/"v77_train.py")
            or info["backward_source"] != fingerprint(workers/backward)
            or info["gradient_sha256"] != fingerprint(folder/"gradient1.pt")
            or info["updated_model"] != checkpoint_id(folder/"model1")
            or pilot["model"] != info["updated_model"] or pilot["binding"] != fingerprint(folder.parent/"pilot.json")):
        raise ValueError("Saved state does not match the approved first update")


def teacher_budget(*, actions=False):
    budget = ["--fraction", os.getenv("V78_TEACHER_FRACTION", ".90" if actions else ".96")]
    if "V78_TEACHER_OFFLOAD" in os.environ or actions:
        budget.extend(["--offload", os.getenv("V78_TEACHER_OFFLOAD", "16")])
    return budget


def panel():
    root = Path("local/v77")
    workers = Path(__file__).resolve().parent
    key = os.environ.get("V78_RESIDENT_STUDENT", "granite")
    arm = os.environ.get("V78_RESIDENT_ARM", "u78_prior")
    if arm not in ("u78_prior", "u78_half", "u78_token", "u78_valid", "u78_fisher", "u78_pure",
                   "u78_full", "u78_skew", "u78_cold", "u78_both", "u78_loo", "u77_med8"):
        raise ValueError("Unknown experiment")
    folder = root/key/arm
    model = layout(key)
    teacher = ["bash", root/"v78_support.sh", "teacher", *teacher_budget()]
    resume = os.getenv("V78_RESUME_SECOND", "0") == "1"
    if not os.environ.get("SLURM_JOB_ID") or (folder/"update1.json").exists() != resume:
        raise RuntimeError("Check allocation and saved update before starting")
    persist = os.getenv("V78_SAVE_GRADIENT", "0") == "1"
    if arm == "u77_med8" and not persist:
        raise ValueError("The sampled-action worker requires a persistent first gradient")
    if resume:
        if not persist:
            raise RuntimeError("Resuming requires a saved gradient")
        from rt_core.ckpt_hash import checkpoint_content_id
        check_resume(folder, workers, checkpoint_content_id)
    elif (folder/"gradient1.pt").exists():
        raise RuntimeError("First gradient already exists")
    needed = required_space(model)//2 if resume else required_space(model, persist=persist)
    if shutil.disk_usage(folder).free < needed:
        raise RuntimeError("Insufficient space for checkpoints and requested gradient storage")

    def generate(name, step):
        subprocess.run([sys.executable, workers/"v77_worker.py", root/key/(name+".json"),
                        folder/f"model{step}", folder/(name+".json"), "--fraction", ".83",
                        "--tokenizer", model], check=True)

    def score_actions(path):
        env = dict(os.environ, VLLM_USE_V2_MODEL_RUNNER="1", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                   PYTORCH_ALLOC_CONF="expandable_segments:True")
        subprocess.run([sys.executable, workers/"v78_teacher.py", "--actions", "--batch", "4",
                        *teacher_budget(actions=True), path], env=env, check=True)

    def score_pending():
        # An optional, independent teacher request can use this GPU between student stages.
        path = os.getenv("V78_PENDING_TEACHER")
        if not path:
            return
        src = Path(path)
        if not src.is_file() or src.with_suffix(".result"+src.suffix).exists():
            return
        if src.suffix == ".pt":
            subprocess.run([*teacher, src], check=True)
        elif src.suffix == ".json":
            score_actions(src)
        else:
            raise ValueError("Unexpected teacher query type")

    fd = None if persist else memory_file()
    try:
        def update(step):
            env = dict(os.environ, PYTORCH_ALLOC_CONF="expandable_segments:True")
            env.pop("V78_GRADIENT_FD", None)
            if fd is not None:
                env["V78_GRADIENT_FD"] = str(fd)
            subprocess.run([sys.executable, workers/"v77_worker.py", folder/f"step{step}.pt", model,
                            folder/f"update{step}.json", "--fraction", ".97"], check=True,
                           pass_fds=() if fd is None else (fd,), env=env)

        if not resume:
            update(1)
            generate("pilot", 1)
        wait_for(folder/"approved.sha256", 420)
        subprocess.run(["sha256sum", "-c", folder/"approved.sha256"], check=True)
        score_pending()
        generate("second", 1)
        score_pending()
        if arm == "u77_med8":
            wait_for(folder/"scores.sha256", 480)
            subprocess.run(["sha256sum", "-c", folder/"scores.sha256"], check=True)
            subprocess.run([sys.executable, workers/"v77_worker.py", folder/"student.json", folder/"model1",
                            folder/"student.result.json", "--fraction", ".83"], check=True)
            score_actions(folder/"teacher.json")
        else:
            wait_for(folder/"choose2.pt", 480)
            subprocess.run([sys.executable, workers/"v78_support_worker.py", folder], check=True)
            subprocess.run([*teacher, folder/"query2.pt"], check=True)
        wait_for(folder/"step2.pt", 720)
        if shutil.disk_usage(folder).free < required_space(model)//2:
            raise RuntimeError("Insufficient space for second checkpoint")
        update(2)
    finally:
        if fd is not None:
            os.close(fd)
    score_pending()
    generate("eval", 2)


if __name__ == "__main__":
    panel()
