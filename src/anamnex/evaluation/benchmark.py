import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import clinical_sim as _cs
from . import customize as _cz

_UNCHANGED = "unchanged"


def configure(doctor=None, patient=None, examiner=None, data=None, supervisor=None,
              clerk=_UNCHANGED, scenario=None, prompts=None, temperature=_UNCHANGED):
    """models, scenario, prompts and temperatures for the next runs."""
    if prompts:
        _cz.set_prompts(**prompts)
    if temperature is None:
        _cz.set_temperature(None)
    elif isinstance(temperature, dict):
        _cz.set_temperature(**temperature)
    elif temperature != _UNCHANGED:
        _cz.set_temperature(temperature)
    if scenario:
        if scenario not in _cs.SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; choose one of {_cs.SCENARIOS}")
        _cs.SCENARIO = scenario
    return _cs.set_models(patient=patient, doctor=doctor, data=data, examiner=examiner,
                          supervisor=supervisor, clerk=clerk)


def _is_case(d):
    return ((d / _cs.DIAGNOSIS_FILENAME).exists() and (d / _cs.SCRIPT_FILENAME).exists()
            and any((d / n).exists() for n in _cs.REGISTRY_TO_FILENAMES)
            and any((d / n).exists() for n in _cs.PRESENTATION_FILENAMES))


def list_cases(cases="medcase", case_ids=None, limit=None):
    """complete case folders under cases."""
    dirs = sorted(d for d in Path(cases).iterdir()
                  if d.is_dir() and not d.name.startswith(("_", ".")) and _is_case(d))
    if case_ids:
        wanted = set(map(str, case_ids))
        dirs = [d for d in dirs if d.name in wanted]
    return dirs[:limit] if limit else dirs


def run_case(case_dir, max_turns=_cs.MAX_TURNS, scenario=None, verbose=True, **models):
    """play one case."""
    if models or scenario:
        configure(scenario=scenario, **models)
    result = _cs.run(case_dir, max_turns=max_turns, verbose=verbose)
    result["settings"] = _cz.settings()
    return result


def _slug(spec):
    return re.sub(r"[^A-Za-z0-9.]+", "_", _cs.split_model(spec)[1]).strip("_")


def summarize(results):
    """verdict counts, accuracy, mean turns."""
    graded = [r for r in results if r.get("verdict") in ("correct", "incorrect")]
    counts = {}
    for r in results:
        counts[r.get("verdict", "error")] = counts.get(r.get("verdict", "error"), 0) + 1
    n = len(graded)
    return {"cases": len(results), "graded": n, "verdicts": counts,
            "accuracy": round(counts.get("correct", 0) / n, 4) if n else None,
            "mean_turns": (round(sum(r.get("turns_used", 0) for r in graded) / n, 2)
                           if n else None)}


def _save(path, results):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run_benchmark(cases="medcase", output=None, case_ids=None, limit=None,
                  max_turns=_cs.MAX_TURNS, scenario="standard", workers=1, verbose=False,
                  resume=True, **models):
    """play every case, grade, save to json. returns (results, summary)."""
    chosen = configure(scenario=scenario, **models)
    output = Path(output or f"results_{scenario}_{_slug(chosen['doctor'])}.json")
    results = []
    if resume and output.exists():
        results = [r for r in json.loads(output.read_text(encoding="utf-8"))
                   if r.get("verdict") != "error"]
    done = {Path(r["case"]).name for r in results}
    todo = [d for d in list_cases(cases, case_ids, limit) if d.name not in done]
    print(f"Cases to play: {len(todo)} (already in {output.name}: {len(done)}) | "
          f"doctor {chosen['doctor']} | scenario {scenario}")

    lock = threading.Lock()

    def play(d):
        try:
            res = _cs.run(d, max_turns=max_turns, verbose=verbose)
            res["settings"] = _cz.settings()
            return res
        except (Exception, SystemExit) as e:  # clinical_sim exits on api errors
            return {"case": str(d), "verdict": "error",
                    "error": f"{type(e).__name__}: {str(e)[:500]}"}

    with ThreadPoolExecutor(max(1, workers)) as pool:
        futs = {pool.submit(play, d): d for d in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            with lock:
                results.append(res)
                _save(output, results)
            print(f"[{i}/{len(todo)}] {futs[fut].name}: {res.get('verdict')}"
                  + (f" — {res['error'][:120]}" if res.get("error") else ""), flush=True)

    summary = summarize(results)
    print(f"Summary: {summary}\nSaved to {output}")
    return results, summary
