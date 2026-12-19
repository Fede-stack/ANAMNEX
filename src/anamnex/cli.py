import argparse
import json
import sys
from pathlib import Path


def _prompts(items):
    out = {}
    for item in items or []:
        role, sep, path = item.partition("=")
        if not sep:
            raise SystemExit(f"--prompt expects ROLE=FILE, got {item!r}")
        out[role.strip()] = Path(path).read_text(encoding="utf-8")
    return out


def _temperature(items):
    if not items:
        return "unchanged"
    if len(items) == 1 and "=" not in items[0]:
        return float(items[0])
    return {k.strip(): float(v) for k, _, v in (i.partition("=") for i in items)}


def _read(path_or_text):
    p = Path(path_or_text)
    return p.read_text(encoding="utf-8") if p.is_file() else path_or_text


def cmd_generate(a):
    from .generation import generate_case
    res = generate_case(a.id, _read(a.report), a.diagnosis,
                        presentation=_read(a.presentation) if a.presentation else "",
                        out=a.out, title=a.title, model=a.model, registry_model=a.registry_model,
                        overwrite=a.overwrite, move_trigger=not a.no_move_trigger,
                        temperature=a.temperature, prompts=_prompts(a.prompt),
                        keep_backups=a.keep_backups, keep_cost=a.keep_cost)
    print(json.dumps({k: v for k, v in res.items() if k != "calls"}, indent=2))


def cmd_generate_dataset(a):
    from .generation import generate_from_dataset
    generate_from_dataset(n=a.n, split=a.split, seed=a.seed, pmcids=a.pmcids, out=a.out,
                          workers=a.workers, move_trigger=not a.no_move_trigger,
                          model=a.model, registry_model=a.registry_model,
                          temperature=a.temperature, prompts=_prompts(a.prompt),
                          keep_backups=a.keep_backups, keep_cost=a.keep_cost)


def cmd_build_medcase(a):
    from .generation import build_medcase
    build_medcase.main(a.args)


def cmd_simulate(a):
    from .evaluation import run_case
    run_case(a.case_dir, max_turns=a.max_turns, scenario=a.scenario, **_models(a))


def cmd_evaluate(a):
    from .evaluation import run_benchmark
    if a.capture:
        from .finetuning import enable_capture
        enable_capture()
    run_benchmark(cases=a.cases, output=a.output, case_ids=a.ids, limit=a.limit,
                  max_turns=a.max_turns, scenario=a.scenario, workers=a.workers,
                  verbose=a.verbose, resume=not a.no_resume, **_models(a))


def cmd_build_doctor_dataset(a):
    from .finetuning import build_doctor_dataset
    saved, sys.argv = sys.argv, ["build_doctor_dataset.py", *a.args]
    try:
        build_doctor_dataset.main()
    finally:
        sys.argv = saved


def cmd_train_doctor(a):
    import subprocess
    cmd = [sys.executable, "-m", "anamnex.finetuning.train_doctor", *a.args]
    if a.nproc > 1:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(a.nproc),
               "-m", "anamnex.finetuning.train_doctor", *a.args]
    sys.exit(subprocess.call(cmd))


def cmd_live(a):
    from .evaluation import launch_live
    launch_live(cases=a.cases, case_dir=a.case_dir, max_turns=a.max_turns, out=a.out,
                share=a.share, server_port=a.port, inbrowser=not a.no_browser, **_models(a))


def _models(a):
    m = {k: getattr(a, k) for k in ("doctor", "patient", "examiner", "supervisor", "data")
         if getattr(a, k, None)}
    if a.clerk is not None:
        m["clerk"] = None if a.clerk.lower() == "none" else a.clerk
    if a.prompt:
        m["prompts"] = _prompts(a.prompt)
    t = _temperature(a.temperature)
    if t != "unchanged":
        m["temperature"] = t
    return m


def _add_custom(p):
    p.add_argument("--prompt", action="append", metavar="ROLE=FILE",
                   help="replace a prompt with the text of FILE (repeatable); "
                        "roles: doctor, patient, clerk, examiner, supervisor, resident, "
                        "generalist, specialist, panel")
    p.add_argument("--temperature", nargs="+", metavar="T | ROLE=T",
                   help="one value for every role, or ROLE=T pairs (doctor, patient, clerk, "
                        "examiner, supervisor, panel, data)")


def _add_models(p, doctor=True):
    if doctor:
        p.add_argument("--doctor", help='e.g. "openrouter:google/gemma-4-31b-it"')
    p.add_argument("--patient")
    p.add_argument("--data", help="model behind the generic clerk (with --clerk none)")
    p.add_argument("--clerk", help='"none" = generic LLM clerk instead of the fine-tuned one')
    p.add_argument("--examiner")
    if doctor:
        p.add_argument("--supervisor", help="attending, for the doctor_in_training scenario")
        p.add_argument("--scenario", default="standard",
                       choices=["standard", "doctor_in_training", "specialty_network"])
    p.add_argument("--max-turns", type=int, default=50)
    _add_custom(p)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="anamnex", description="Anamnex diagnostic arena")
    sub = ap.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="build one case from a case report")
    g.add_argument("--id", required=True, help="case folder name")
    g.add_argument("--report", required=True, help="case report: file path or text")
    g.add_argument("--diagnosis", required=True, help="established diagnosis")
    g.add_argument("--presentation", help="case presentation: file path or text (optional)")
    g.add_argument("--title")
    g.add_argument("--out", default="medcase")
    g.add_argument("--model", default="google/gemini-3.5-flash-lite")
    g.add_argument("--registry-model", default="google/gemini-3.8-flash")
    g.add_argument("--overwrite", action="store_true")
    g.add_argument("--no-move-trigger", action="store_true")
    g.add_argument("--keep-backups", action="store_true", help="keep finding_registry_to.v1/v2.json")
    g.add_argument("--keep-cost", action="store_true", help="keep generation_cost.json")
    g.add_argument("--temperature", type=float, help="temperature of every generation call")
    g.add_argument("--prompt", action="append", metavar="NAME=FILE",
                   help="replace a prompt: script, registry, presentation, trigger")
    g.set_defaults(func=cmd_generate)

    d = sub.add_parser("generate-dataset", help="build cases from MedCaseReasoning")
    d.add_argument("--n", type=int, default=5)
    d.add_argument("--split", default="train", choices=["train", "val", "test"])
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--pmcids", nargs="*")
    d.add_argument("--out", default="medcase")
    d.add_argument("--workers", type=int, default=4)
    d.add_argument("--model", default="google/gemini-3.5-flash-lite")
    d.add_argument("--registry-model", default="google/gemini-3.8-flash")
    d.add_argument("--no-move-trigger", action="store_true")
    d.add_argument("--keep-backups", action="store_true", help="keep finding_registry_to.v1/v2.json")
    d.add_argument("--keep-cost", action="store_true", help="keep generation_cost.json")
    d.add_argument("--temperature", type=float, help="temperature of every generation call")
    d.add_argument("--prompt", action="append", metavar="NAME=FILE",
                   help="replace a prompt: script, registry, presentation, trigger")
    d.set_defaults(func=cmd_generate_dataset)

    b = sub.add_parser("build-medcase", help="build_medcase.py's own CLI (--estimate, "
                                             "--registry-only, --check-names, ...)")
    b.add_argument("args", nargs=argparse.REMAINDER)
    b.set_defaults(func=cmd_build_medcase)

    s = sub.add_parser("simulate", help="play one case, with the transcript on screen")
    s.add_argument("--case-dir", required=True)
    _add_models(s)
    s.set_defaults(func=cmd_simulate)

    e = sub.add_parser("evaluate", help="run the benchmark over a folder of cases")
    e.add_argument("--cases", default="medcase")
    e.add_argument("--output")
    e.add_argument("--ids", nargs="*", help="only these case folders")
    e.add_argument("--limit", type=int)
    e.add_argument("--workers", type=int, default=1)
    e.add_argument("--verbose", action="store_true")
    e.add_argument("--no-resume", action="store_true")
    e.add_argument("--capture", action="store_true",
                   help="record the doctor's exact history (doctor_messages), for fine-tuning")
    _add_models(e)
    e.set_defaults(func=cmd_evaluate)

    lv = sub.add_parser("live", help="open the interface in which you play the doctor")
    lv.add_argument("--cases", default="medcase", help="folder of cases to choose from")
    lv.add_argument("--case-dir", help="open one case only")
    lv.add_argument("--out", default="live_sessions", help="where the sessions are saved")
    lv.add_argument("--share", action="store_true", help="public link (remote machines)")
    lv.add_argument("--port", type=int)
    lv.add_argument("--no-browser", action="store_true")
    _add_models(lv, doctor=False)
    lv.set_defaults(func=cmd_live)

    bd = sub.add_parser("build-doctor-dataset", help="results -> SFT dataset for the doctor "
                                                     "(build_doctor_dataset.py's own options)")
    bd.add_argument("args", nargs=argparse.REMAINDER)
    bd.set_defaults(func=cmd_build_doctor_dataset)

    td = sub.add_parser("train-doctor", help="LoRA fine-tuning of the doctor "
                                             "(train_doctor.py's own options)")
    td.add_argument("--nproc", type=int, default=1, help="GPUs (torchrun when more than one)")
    td.add_argument("args", nargs=argparse.REMAINDER)
    td.set_defaults(func=cmd_train_doctor)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
