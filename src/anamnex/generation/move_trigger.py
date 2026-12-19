#!/usr/bin/env python3
"""Sposta in "prior" il referto dell'esame che ha motivato la visita.

Quando il paziente arriva dal dottore PER il risultato di un esame (un reperto incidentale, una
scansione di controllo anomala), quel referto è già noto al momento della visita: nella realtà il
medico lo ha in mano. Questo passaggio lo individua in "findings" e lo sposta in "prior", così
clinical_sim.py lo mostra nella cartella iniziale e, se il dottore lo ordina, lo restituisce come
"già in cartella".

Per ogni medcase/<pmcid>/ legge:
  case_report.md (sezione "Case prompt"), true_diagnosis.json, initial_presentation.txt,
  finding_registry_to.json (formato v2: background / prior / findings)
Una chiamata piccola per caso: il modello vede solo i nomi e i risultati di "findings", non l'articolo.

Non sposta mai:
  - una voce con valori presi anche DOPO l'inizio della visita (resterebbero nascosti i nuovi);
  - una voce il cui risultato da solo stabilisce o nomina la diagnosi da trovare.
Nei casi in cui il paziente arriva per dei sintomi non sposta niente.

Ogni registro modificato viene salvato prima come finding_registry_to.v2.json; il registro viene
marcato con "trigger_checked": true, così un nuovo run salta i casi già fatti.

Uso da notebook:
  import move_trigger as mt
  mt.run(pmcids=["PMC1910601", "PMC1079925"])     # prova
  mt.run(workers=8)                                # tutti
Da terminale:
  python move_trigger.py --workers 8
"""

import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

from build_medcase import DEFAULT_REGISTRY_MODEL, F_REGISTRY, call_llm, write_atomic

F_REGISTRY_V2 = "finding_registry_to.v2.json"
PROMPTED_LABEL = "Before this encounter (the result that prompted this visit): "

TRIGGER_PROMPT = """You prepare a case for a diagnostic simulation. A physician meets the patient at the moment the
clinical question that leads to the TARGET DIAGNOSIS arises. You receive the case presentation, the
referral slip the physician reads, and the list of investigations the physician can order.

Find the investigation(s) whose result PROMPTED this encounter: the result the patient was sent
for, or that raised the question, and that was obtained BEFORE the physician met the patient (e.g.
"a CT done for appendicitis showed lytic lesions in the spine" -> that CT; "a follow-up scan showed
uptake in the mediastinum" -> that scan). In reality the physician already holds that report.

Return nothing when:
- the patient presents because of symptoms, and no earlier test result prompted the visit (this is
  the usual case);
- the result was obtained only after the physician met the patient;
- the entry also contains values obtained after the start of the encounter (several time points
  reaching into the current work-up);
- the entry's result by itself establishes or names the TARGET DIAGNOSIS (it would give the answer
  away).
When in doubt, return nothing. Use the test names exactly as listed.

Reply with JSON only, no markdown fences:
{"prompting_tests": ["<exact test name>", ...], "reason": "one short sentence"}"""


def case_prompt_of(case_dir):
    p = case_dir / "case_report.md"
    if not p.exists():
        return ""
    text = p.read_text(encoding="utf-8")
    m = re.search(r"^## Case prompt\s*\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    return (m.group(1) if m else "").strip()


def build_message(case_dir, reg, max_result=500):
    diag = json.loads((case_dir / "true_diagnosis.json").read_text(encoding="utf-8")).get("diagnosis", "")
    pres_p = case_dir / "initial_presentation.txt"
    referral = pres_p.read_text(encoding="utf-8").strip() if pres_p.exists() else ""
    lines = []
    for e in reg.get("findings", []):
        res = str(e.get("result", ""))
        lines.append(f"- {e.get('test')}: {res[:max_result] + (' …' if len(res) > max_result else '')}")
    return (f"TARGET DIAGNOSIS: {diag}\n\n"
            f"CASE PRESENTATION:\n{case_prompt_of(case_dir)}\n\n"
            f"REFERRAL SLIP:\n{referral}\n\n"
            f"INVESTIGATIONS THE PHYSICIAN CAN ORDER:\n" + "\n".join(lines))


def process(case_dir, llm_args, overwrite=False):
    reg_p = case_dir / F_REGISTRY
    if not reg_p.exists():
        return case_dir.name, "skipped (no registry)", []
    reg = json.loads(reg_p.read_text(encoding="utf-8"))
    if "prior" not in reg or "background" not in reg:
        return case_dir.name, "skipped (registry not v2)", []
    if reg.get("trigger_checked") and not overwrite:
        return case_dir.name, "skipped", []
    if not reg.get("findings"):
        reg["trigger_checked"] = True
        write_atomic(reg_p, json.dumps(reg, ensure_ascii=False, indent=2))
        return case_dir.name, "ok", []

    out, _usage = call_llm(TRIGGER_PROMPT, build_message(case_dir, reg), llm_args, json_mode=True)
    names = out.get("prompting_tests") if isinstance(out, dict) else None
    names = [str(n).strip() for n in (names or []) if str(n).strip()]
    by_name = {str(e.get("test", "")).strip().lower(): e for e in reg["findings"]}
    moving = [by_name[n.lower()] for n in names if n.lower() in by_name]
    # never empty "findings" completely: something must remain to be ordered
    if moving and len(moving) >= len(reg["findings"]):
        moving = []

    if moving:
        backup = case_dir / F_REGISTRY_V2
        if not backup.exists():
            backup.write_text(reg_p.read_text(encoding="utf-8"), encoding="utf-8")
        prior_names = {str(e.get("test", "")).strip().lower() for e in reg["prior"]}
        for e in moving:
            reg["findings"].remove(e)
            moved = dict(e)
            if not moved["result"].startswith(PROMPTED_LABEL):
                moved["result"] = PROMPTED_LABEL + moved["result"]
            if moved["test"].strip().lower() in prior_names:   # names must stay unique in "prior"
                moved["test"] = f"{moved['test']} (the study that prompted this visit)"
            reg["prior"].append(moved)
        reg["moved_to_prior"] = [e["test"] for e in moving]
    reg["trigger_checked"] = True
    write_atomic(reg_p, json.dumps(reg, ensure_ascii=False, indent=2))
    return case_dir.name, "ok", [e["test"] for e in moving]


def run(cases="medcase", pmcids=None, model=DEFAULT_REGISTRY_MODEL, reasoning="low", workers=8,
        overwrite=False):
    dirs = sorted(d for d in Path(cases).iterdir() if d.is_dir() and not d.name.startswith("_"))
    if pmcids:
        dirs = [d for d in dirs if d.name in set(pmcids)]
    llm_args = SimpleNamespace(model=model, max_tokens=4000, temperature=None, reasoning=reasoning)
    moved, errors, lock = {}, {}, threading.Lock()
    counts = {}
    with ThreadPoolExecutor(max(1, workers)) as pool:
        futs = {pool.submit(process, d, llm_args, overwrite): d.name for d in dirs}
        for i, f in enumerate(as_completed(futs), 1):
            pmcid = futs[f]
            try:
                _, status, names = f.result()
            except Exception as e:  # noqa: BLE001
                status, names = f"error: {type(e).__name__}: {e}", []
                errors[pmcid] = status
            with lock:
                counts[status.split(":")[0]] = counts.get(status.split(":")[0], 0) + 1
                if names:
                    moved[pmcid] = names
                    print(f"[{i}/{len(dirs)}] {pmcid}: spostati in prior → {names}", flush=True)
                elif status.startswith("error"):
                    print(f"[{i}/{len(dirs)}] {pmcid}: {status}", flush=True)
    print(f"\nEsiti: {counts} | casi con un esame spostato: {len(moved)}")
    if errors:
        print(f"Errori (rilancia con pmcids=...): {sorted(errors)[:20]}")
    return moved


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default="medcase")
    ap.add_argument("--pmcids", nargs="*")
    ap.add_argument("--model", default=DEFAULT_REGISTRY_MODEL)
    ap.add_argument("--reasoning", default="low")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    run(a.cases, a.pmcids, a.model, a.reasoning, a.workers, a.overwrite)
