import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

from ..evaluation import clinical_sim as _cs
from ..evaluation import customize as _cz
from ..evaluation.benchmark import run_benchmark
from . import build_doctor_dataset as _bdd
from . import capture_doctor as _cap


def enable_capture():
    """record the doctor's exact history in every result."""
    _cap.enable(_cs)
    doctor = _cz.custom_prompts().get("doctor")
    if doctor and not doctor.startswith(_cap.DOCTOR_MARK):
        warnings.warn(f"the custom doctor prompt does not start with {_cap.DOCTOR_MARK!r}: "
                      "capture_doctor recognises the doctor by that opening, so these "
                      "encounters will have doctor_messages = None", stacklevel=2)


def collect(cases="medcase", doctor=None, output=None, **benchmark_kwargs):
    """run_benchmark with capture on."""
    enable_capture()
    return run_benchmark(cases=cases, doctor=doctor, output=output, **benchmark_kwargs)


def _flags(opts):
    argv = []
    for key, value in opts.items():
        if value is None or value is False:
            continue
        flag = "--" + key.replace("_", "-")
        if value is True:
            argv.append(flag)
        elif isinstance(value, (list, tuple)):
            argv += [flag, *map(str, value)]
        else:
            argv += [flag, str(value)]
    return argv


def build_dataset(results, out="doctor_sft", val_frac=0.05, exclude_cases=None,
                  include_incorrect=False, keep_forced=False, keep_image_cases=False,
                  scenarios=("standard",), min_trained_turns=3, approx=False,
                  check_approx=False):
    """results -> sft dataset. returns the summary."""
    results = [results] if isinstance(results, (str, Path)) else list(results)
    argv = [str(r) for r in results] + _flags({
        "out": out, "val_frac": val_frac, "exclude_cases": exclude_cases,
        "include_incorrect": include_incorrect, "keep_forced": keep_forced,
        "keep_image_cases": keep_image_cases, "scenarios": list(scenarios),
        "min_trained_turns": min_trained_turns, "approx": approx, "check_approx": check_approx})
    saved = sys.argv  # the script parses sys.argv
    sys.argv = ["build_doctor_dataset.py", *argv]
    try:
        _bdd.main()
    finally:
        sys.argv = saved
    summary = Path(out) / "summary.json"
    return None if check_approx or not summary.exists() else json.loads(summary.read_text())


def train(data="doctor_sft", hub_repo=None, model=None, nproc=1, background=False,
          log="train_doctor.log", **opts):
    """lora fine-tuning in a separate process."""
    if not hub_repo:
        raise ValueError("hub_repo is required: the checkpoints and the model go to Hugging Face")
    argv = _flags({"data": data, "hub_repo": hub_repo, "model": model, **opts})
    module = ["-m", "anamnex.finetuning.train_doctor"]
    cmd = ([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(nproc),
            *module, *argv] if nproc > 1 else [sys.executable, *module, *argv])
    env = {**os.environ, "PYTHONUNBUFFERED": "1",
           "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF",
                                                     "expandable_segments:True")}
    if background:
        p = subprocess.Popen(cmd, stdout=open(log, "a"), stderr=subprocess.STDOUT, env=env,
                             start_new_session=True)
        print(f"Training started (PID {p.pid}); follow it with: tail -f {log}")
        return p
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                          text=True, bufsize=1) as p, open(log, "a") as f:
        for line in p.stdout:
            print(line, end="")
            f.write(line)
    if p.returncode:
        raise RuntimeError(f"train_doctor.py exited with code {p.returncode}; see {log}")
    return p.returncode


def use_in_arena(model_id):
    """fine-tuned model as the doctor."""
    _cs.LOCAL_TEXT_ONLY.add(model_id)
    spec = f"local:{model_id}"
    _cs.set_models(doctor=spec)
    return spec
