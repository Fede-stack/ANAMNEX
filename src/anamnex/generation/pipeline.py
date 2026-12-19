import contextlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

from . import build_medcase as _bm
from . import move_trigger as _mt

CASE_REPORT = "case_report.md"

# build_medcase and move_trigger read their prompts from module globals
_PROMPTS = {"script": (_bm, "SCRIPT_BUILDER_PROMPT"),
            "registry": (_bm, "REGISTRY_TEXT_PROMPT"),
            "presentation": (_bm, "INITIAL_PRESENTATION_PROMPT"),
            "trigger": (_mt, "TRIGGER_PROMPT")}
DEFAULT_PROMPTS = {k: getattr(m, c) for k, (m, c) in _PROMPTS.items()}
_prompt_lock = threading.Lock()


def get_prompt(name, default=False):
    """prompt in use for a role, or its default."""
    if name not in _PROMPTS:
        raise ValueError(f"unknown prompt {name!r}; choose from {tuple(_PROMPTS)}")
    m, c = _PROMPTS[name]
    return DEFAULT_PROMPTS[name] if default else getattr(m, c)


@contextlib.contextmanager
def use_prompts(prompts=None):
    """temporary generation prompts."""
    prompts = {k: v for k, v in (prompts or {}).items() if v is not None}
    for k, v in prompts.items():
        if k not in _PROMPTS:
            raise ValueError(f"unknown prompt {k!r}; choose from {tuple(_PROMPTS)}")
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"the {k} prompt must be a non-empty string")
    if not prompts:
        yield
        return
    with _prompt_lock:
        saved = {k: getattr(*_PROMPTS[k]) for k in prompts}
        try:
            for k, v in prompts.items():
                setattr(*_PROMPTS[k], v)
            yield
        finally:
            for k, v in saved.items():
                setattr(*_PROMPTS[k], v)


def _need_key():
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("Set OPENROUTER_API_KEY: case generation runs on OpenRouter.")


def write_case_report(case_dir, presentation, report, title=None, overwrite=False):
    """save the source text as case_report.md."""
    path = Path(case_dir) / CASE_REPORT
    if path.exists() and not overwrite:
        return path
    prompt = (presentation or "").strip() or (report or "")[:4000].strip()
    path.write_text(f"# {title or Path(case_dir).name}\n\n## Case prompt\n\n{prompt}\n\n"
                    f"## Case report\n\n{(report or '').strip()}\n", encoding="utf-8")
    return path


def _tidy(case_dir, keep_backups=False, keep_cost=False):
    names = ([] if keep_backups else [_bm.F_REGISTRY_V1, _mt.F_REGISTRY_V2]) \
        + ([] if keep_cost else [_bm.F_COST])
    for name in names:
        (Path(case_dir) / name).unlink(missing_ok=True)


def _trigger_args(model, reasoning, temperature=None):
    return SimpleNamespace(model=model, max_tokens=4000, temperature=temperature,
                           reasoning=reasoning)


def generate_case(case_id, report, diagnosis, presentation="", out="medcase", title=None,
                  article_link=None, model=_bm.DEFAULT_MODEL, reasoning="minimal",
                  registry_model=_bm.DEFAULT_REGISTRY_MODEL, registry_reasoning="low",
                  temperature=None, max_tokens=32000, overwrite=False, move_trigger=True,
                  prompts=None, keep_backups=False, keep_cost=False):
    """one case report -> one case folder."""
    _need_key()
    args = SimpleNamespace(out=Path(out), model=model, reasoning=reasoning,
                           registry_model=registry_model, registry_reasoning=registry_reasoning,
                           temperature=temperature, max_tokens=max_tokens, overwrite=overwrite,
                           registry_only=False)
    args.out.mkdir(parents=True, exist_ok=True)
    row = {"pmcid": case_id, "case_prompt": presentation or "", "text": report,
           "final_diagnosis": diagnosis, "title": title, "article_link": article_link}
    with use_prompts(prompts):
        res = _bm.process_case(row, args)
        case_dir = args.out / _bm.safe_dirname(case_id)
        write_case_report(case_dir, presentation, report, title, overwrite=overwrite)
        if move_trigger:
            _, status, moved = _mt.process(
                case_dir, _trigger_args(registry_model, registry_reasoning, temperature),
                overwrite=overwrite)
            res["moved_to_prior"] = moved
    _tidy(case_dir, keep_backups, keep_cost)
    res["case_dir"] = str(case_dir)
    return res


def generate_from_dataset(n=5, split="train", seed=42, pmcids=None, out="medcase",
                          workers=4, move_trigger=True, min_age=5, prompts=None,
                          keep_backups=False, keep_cost=False, **build_kwargs):
    """cases from medcasereasoning, then case_report.md and move_trigger."""
    _need_key()
    with use_prompts(prompts):
        return _from_dataset(n, split, seed, pmcids, out, workers, move_trigger, min_age,
                             build_kwargs, keep_backups, keep_cost)


def _from_dataset(n, split, seed, pmcids, out, workers, move_trigger, min_age, build_kwargs,
                  keep_backups, keep_cost):
    results = _bm.run(n=n, split=split, seed=seed, pmcids=pmcids, out=out, workers=workers,
                      min_age=min_age, **build_kwargs) or []
    ok = [str(r["pmcid"]) for r in results if r["status"] in ("ok", "skipped")]
    if ok:
        ds, _ = _bm.load_cases(split, 0, seed, ok, min_age=0)
        for r in ds:
            case_dir = Path(out) / _bm.safe_dirname(r["pmcid"])
            if case_dir.is_dir():
                write_case_report(case_dir, r.get("case_prompt"), r.get("text"), r.get("title"))
        if move_trigger:
            llm = _trigger_args(build_kwargs.get("registry_model", _bm.DEFAULT_REGISTRY_MODEL),
                                build_kwargs.get("registry_reasoning", "low"),
                                build_kwargs.get("temperature"))
            dirs = [Path(out) / _bm.safe_dirname(p) for p in ok]
            with ThreadPoolExecutor(max(1, workers)) as pool:
                futs = {pool.submit(_mt.process, d, llm): d.name for d in dirs if d.is_dir()}
                for fut in as_completed(futs):
                    try:
                        _, _, moved = fut.result()
                        if moved:
                            print(f"{futs[fut]}: moved to the chart -> {moved}", flush=True)
                    except Exception as e:
                        print(f"{futs[fut]}: move_trigger error: {e}", flush=True)
        for p in ok:
            _tidy(Path(out) / _bm.safe_dirname(p), keep_backups, keep_cost)
    return results
