#!/usr/bin/env python3
"""Genera i casi dell'arena a partire da zou-lab/MedCaseReasoning con un LLM via OpenRouter.

Per ogni caso crea medcase/<pmcid>/ con:
  patient_script.md         script del paziente      (case_prompt + text + final_diagnosis)
  finding_registry_to.json  registro esami e referti (text)
  initial_presentation.txt  presentazione iniziale   (dallo script)
  true_diagnosis.json       diagnosi finale          (final_diagnosis, nessuna chiamata LLM)
  generation_cost.json      token e costo di ogni chiamata

Uso:
  # 1) stima dei costi, senza chiamare il modello (non serve la API key)
  python build_medcase.py --estimate --n 200

  # 2) prova reale su pochi casi: misura il costo vero
  export OPENROUTER_API_KEY=sk-or-...
  python build_medcase.py --n 5

  # 3) campione più grande (riprende da dove si era fermato, i casi completi vengono saltati)
  python build_medcase.py --n 200 --workers 8

  # 3b) rigenera SOLO i registri (v2: prior/findings) di tutte le cartelle già presenti in medcase/
  #     il registro vecchio viene salvato una volta come finding_registry_to.v1.json
  python build_medcase.py --registry-only --from-folders --workers 8

  # 4) controllo dei nomi: foglio di invio e script devono dare lo stesso nome al paziente
  python build_medcase.py --check-names                    # solo elenco
  python build_medcase.py --check-names --reset-bad-names  # poi rilancia con --pmcids <elenco>
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from prompts import (
    INITIAL_PRESENTATION_PROMPT,
    REGISTRY_TEXT_PROMPT,
    SCRIPT_BUILDER_PROMPT,
    initial_presentation_message,
    registry_text_message,
    script_builder_message,
)

API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"
DATASET = "zou-lab/MedCaseReasoning"
DEFAULT_MODEL = "google/gemini-3.5-flash-lite"
DEFAULT_REGISTRY_MODEL = "google/gemini-3.8-flash"
PRICES = {}  # modello -> (USD/M input, USD/M output), riempito in main()
FALLBACK_PRICE = (0.30, 2.50)  # USD per milione di token (input, output), se /models non risponde

F_SCRIPT = "patient_script.md"
F_REGISTRY = "finding_registry_to.json"
F_PRESENTATION = "initial_presentation.txt"
F_DIAGNOSIS = "true_diagnosis.json"
F_COST = "generation_cost.json"
F_REGISTRY_V1 = "finding_registry_to.v1.json"  # backup del registro prima della rigenerazione
REQUIRED = [F_SCRIPT, F_REGISTRY, F_PRESENTATION, F_DIAGNOSIS]

# Ipotesi per la sola modalità --estimate (token di output, reasoning escluso)
CHARS_PER_TOKEN = 4.0
EST_SCRIPT_OUT = 5000
EST_PRESENTATION_OUT = 250
EST_REGISTRY_OUT_RATIO = 0.4  # output del registro ~ 40% dei token del report
EST_REGISTRY_OUT_MIN, EST_REGISTRY_OUT_MAX = 800, 10000


# --------------------------------------------------------------------------- dataset

_UNITS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
          "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
         "eighty": 80, "ninety": 90}
_NUM = (r"\d+(?:\.\d+)?|(?:" + "|".join(_TENS) + r")(?:[- ](?:" + "|".join(_UNITS) + r"))?|"
        + "|".join(sorted(_UNITS, key=len, reverse=True)))
_UNIT = r"(years?|yrs?|months?|mos?|weeks?|wks?|days?|hours?|hrs?)"
_AGE_PATTERNS = [
    re.compile(rf"\b({_NUM})\s*-?\s*{_UNIT}\s*-?\s*old\b", re.I),       # 3-year-old, 6 months old
    re.compile(rf"\baged?\s*(?:of\s*)?({_NUM})\s*{_UNIT}?", re.I),         # aged 4 years, age 72
    re.compile(r"\b(newborn|neonate|neonatal|preterm|premature infant|infant|toddler)\b", re.I),
]
_UNIT_YEARS = {"y": 1, "m": 1 / 12, "w": 1 / 52, "d": 1 / 365, "h": 1 / 8760}


def _to_number(tok):
    tok = tok.lower().replace(" ", "-")
    try:
        return float(tok)
    except ValueError:
        parts = tok.split("-")
        return float(_TENS.get(parts[0], 0) + _UNITS.get(parts[-1], 0) if parts[0] in _TENS
                     else _UNITS.get(parts[0], 0))


def patient_age_years(case_prompt):
    """Età del paziente in anni dalla prima menzione nel case_prompt; None se non trovata."""
    best = None  # (posizione, età)
    for pat in _AGE_PATTERNS:
        m = pat.search(case_prompt or "")
        if not m or (best and m.start() >= best[0]):
            continue
        if m.lastindex == 1 and not m.group(1)[0].isdigit() and m.group(1).lower() not in _UNITS \
                and m.group(1).lower().split("-")[0].split(" ")[0] not in _TENS:
            age = 0.0  # newborn, infant, toddler...
            if m.group(1).lower() == "toddler":
                age = 2.0
        else:
            num = _to_number(m.group(1))
            unit = (m.group(2) or "y").lower() if m.lastindex and m.lastindex >= 2 else "y"
            age = num * _UNIT_YEARS[unit[0]]
        best = (m.start(), age)
    return best[1] if best else None


def load_cases(split, n, seed, pmcids, min_age=5):
    from datasets import load_dataset

    ds = load_dataset(DATASET, split=split)
    split_size = len(ds)
    if pmcids:  # i pmcid vengono cercati in tutti gli split
        from datasets import concatenate_datasets
        wanted = {str(p) for p in pmcids}
        parts = [load_dataset(DATASET, split=sp).filter(lambda r: str(r["pmcid"]) in wanted)
                 for sp in ("train", "val", "test")]
        ds = concatenate_datasets(parts)
        found = set(ds["pmcid"])
        missing = wanted - {str(p) for p in found}
        print(f"pmcid richiesti: {len(wanted)} | trovati: {len(found)}"
              + (f" | non trovati: {sorted(missing)[:10]}{'...' if len(missing) > 10 else ''}" if missing else ""))
        if len(ds) > len(found):  # stesso pmcid in più split: tieni la prima occorrenza
            seen = set()
            ds = ds.filter(lambda r: not (r["pmcid"] in seen or seen.add(r["pmcid"])))
    else:
        ds = ds.shuffle(seed=seed)  # l'ordine casuale non dipende dal filtro: i campioni restano stabili
    if min_age:
        before = len(ds)
        ds = ds.filter(lambda r: (a := patient_age_years(r["case_prompt"])) is None or a >= min_age)
        print(f"Filtro età: esclusi {before - len(ds)} casi con paziente sotto i {min_age} anni "
              f"(restano {len(ds)})")
    if n and not pmcids:
        ds = ds.select(range(min(n, len(ds))))
    return ds, split_size


def write_atomic(path, text):
    """Scrive su un file temporaneo e poi lo rinomina: mai file scritti a metà."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def safe_dirname(pmcid):
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(pmcid).strip()) or "unknown"


# --------------------------------------------------------------------------- OpenRouter

def get_price(model):
    """Prezzo (input, output) in USD per milione di token, letto da OpenRouter."""
    try:
        r = requests.get(MODELS_URL, timeout=30)
        r.raise_for_status()
        for m in r.json()["data"]:
            if m["id"] == model:
                p = m["pricing"]
                return float(p["prompt"]) * 1e6, float(p["completion"]) * 1e6, True
    except Exception as e:  # noqa: BLE001
        print(f"[warn] prezzo non letto da OpenRouter ({e}); uso il fallback", file=sys.stderr)
    return FALLBACK_PRICE[0], FALLBACK_PRICE[1], False


def parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise


class FatalRequestError(RuntimeError):
    """Errore 4xx (tranne 429): inutile riprovare con la stessa richiesta."""


def _reasoning_body(level):
    if level == "default":
        return None
    if level == "none":
        return {"enabled": False}
    return {"effort": level, "exclude": True}


def call_llm(system, user, args, json_mode=False, retries=4, reasoning_level=None, model=None):
    """Chiama il modello. Ritorna (testo o dict, usage). Riprova su errori di rete/429/5xx/JSON."""
    headers = {
        "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
        "Content-Type": "application/json",
        "X-Title": "medical-arena-builder",
    }
    last_err = None
    for attempt in range(retries):
        body = {
            "model": model or args.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": args.max_tokens,
        }
        if args.temperature is not None:  # per Gemini 3.x Google consiglia di non impostarla
            body["temperature"] = args.temperature
        reasoning = _reasoning_body(reasoning_level or args.reasoning)
        if reasoning:
            body["reasoning"] = reasoning
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        try:
            r = requests.post(API_URL, headers=headers, json=body, timeout=600)
            if r.status_code == 429 or r.status_code >= 500:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
            if r.status_code >= 400:
                msg = r.text[:1000]
                raise FatalRequestError(f"HTTP {r.status_code}: {msg}")
            data = r.json()
            if "error" in data:
                raise RuntimeError(str(data["error"])[:500])
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
            if choice.get("finish_reason") == "length":
                raise RuntimeError("output troncato (max_tokens): alza max_tokens")
            usage = data.get("usage", {}) or {}
            out = parse_json(content) if json_mode else content.strip()
            if not out:
                raise RuntimeError("risposta vuota")
            return out, usage
        except FatalRequestError:
            raise
        except (requests.RequestException, RuntimeError, json.JSONDecodeError, KeyError) as e:
            last_err = e
            time.sleep(min(60, 2 ** attempt + random.random()))
    raise RuntimeError(f"chiamata fallita dopo {retries} tentativi: {last_err}")


_BAD_ALIAS = re.compile(
    r"^\s*(supplementary\s+|suppl\.?\s+)?(fig(ure)?s?|tables?|panels?|videos?|images?)\.?\s*[a-z]?\d",
    re.I)


# voci di esame obiettivo il cui "risultato" è in realtà l'anamnesi
_EXAM_TEST = re.compile(r"\b(appearance|general|physical examination|clinical examination|"
                        r"general condition|general state|status|presentation)\b", re.I)
_NOT_EXAM_TEST = re.compile(r"\b(ct|mri|x-ray|radiograph|ultrasound|scan|biopsy|culture|serum|"
                            r"blood|urine|level|count)\b", re.I)
_HISTORY_TEXT = re.compile(r"\b\d+[- ](year|month|week|day)s?[- ]old\b|\bhistory of\b|"
                           r"\bpresent(ed|s|ing) (with|to)\b|\bcomplain(ed|s|t|ts|ing)?\b|"
                           r"\badmitted (with|for|to)\b|\breferred (with|for|to)\b", re.I)


def _is_history_entry(f):
    test, result = str(f.get("test", "")), str(f.get("result", ""))
    return bool(_EXAM_TEST.search(test) and not _NOT_EXAM_TEST.search(test)
                and _HISTORY_TEXT.search(result))


def clean_registry(reg):
    """Toglie le voci che riportano l'anamnesi come esame obiettivo e gli alias non validi
    (riferimenti a figure/tabelle, doppioni, alias uguali al nome di un test).
    Lavora su "findings" e, se c'è, su "prior" (ogni lista per conto suo).
    Ritorna (registro, numero di correzioni)."""
    total = 0
    for key in ("findings", "prior"):
        if key in reg or key == "findings":
            reg[key], n = _clean_list(reg.get(key) or [])
            total += n
    return reg, total


def _clean_list(findings):
    before = len(findings)
    findings = [f for f in findings if not _is_history_entry(f)]
    dropped = before - len(findings)
    test_names = {str(f.get("test", "")).strip().lower() for f in findings}
    removed = 0
    for f in findings:
        own = str(f.get("test", "")).strip().lower()
        seen, kept = set(), []
        for a in f.get("aliases") or []:
            key = str(a).strip().lower()
            if (not key or _BAD_ALIAS.search(key) or key in seen or key == own
                    or (key in test_names and key != own)):
                removed += 1
                continue
            seen.add(key)
            kept.append(str(a).strip())
        f["aliases"] = kept
    return findings, removed + dropped


def clean_existing(out="medcase"):
    """Applica clean_registry ai finding_registry_to.json già generati (nessuna chiamata al modello)."""
    files = sorted(Path(out).glob(f"*/{F_REGISTRY}"))
    total = 0
    for path in files:
        reg, removed = clean_registry(json.loads(path.read_text(encoding="utf-8")))
        if removed:
            write_atomic(path, json.dumps(reg, ensure_ascii=False, indent=2))
            total += removed
    print(f"Puliti {len(files)} registri: {total} correzioni (voci di anamnesi e alias non validi)")
    return total


def _script_identity(script):
    """Testo della sezione '2. Identity...' dello script (fino alla sezione successiva)."""
    m = re.search(r"^##\s*2\.[^\n]*\n(.*?)(?=^##\s*\d+\.|\Z)", script, re.M | re.S)
    return m.group(1) if m else ""


def check_names(out="medcase", reset=False):
    """Controlla che il nome di initial_presentation.json compaia nella sezione 2 dello script.

    Ritorna i pmcid disallineati. Con reset=True cancella initial_presentation.txt/.json di quei
    casi: il run successivo con --pmcids rigenera solo la presentazione (una chiamata per caso).
    """
    bad = []
    for case_dir in sorted(p for p in Path(out).iterdir() if p.is_dir()):
        pj_path, script_path = case_dir / "initial_presentation.json", case_dir / F_SCRIPT
        if not (pj_path.exists() and script_path.exists()):
            continue
        name = str(json.loads(pj_path.read_text(encoding="utf-8")).get("name") or "").strip()
        identity = _script_identity(script_path.read_text(encoding="utf-8"))
        first = name.split()[0] if name else ""
        if not first or not re.search(rf"\b{re.escape(first)}\b", identity, re.I):
            bad.append(case_dir.name)
            print(f"  {case_dir.name}: nome nel foglio di invio {name!r} non trovato nella sezione 2")
            if reset:
                for f in (F_PRESENTATION, "initial_presentation.json"):
                    (case_dir / f).unlink(missing_ok=True)
    print(f"Nomi disallineati: {len(bad)}" + (" (presentazioni cancellate: rilancia con "
                                              "--pmcids per rigenerarle)" if reset and bad else ""))
    return bad


def usage_record(step, usage, model, reasoning=None):
    price_in, price_out = PRICES.get(model, FALLBACK_PRICE)
    pt = usage.get("prompt_tokens", 0) or 0
    ct = usage.get("completion_tokens", 0) or 0
    rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
    cost = usage.get("cost")
    if cost is None:  # fallback: calcolo dai token
        cost = pt * price_in / 1e6 + ct * price_out / 1e6
    return {"step": step, "model": model, "reasoning": reasoning, "prompt_tokens": pt, "completion_tokens": ct,
            "reasoning_tokens": rt, "cost_usd": float(cost)}


# --------------------------------------------------------------------------- un caso

def process_case(row, args):
    case_dir = args.out / safe_dirname(row["pmcid"])
    case_dir.mkdir(parents=True, exist_ok=True)
    p = {name: case_dir / name for name in REQUIRED}

    calls = []

    # --registry-only: rigenera solo il registro (v2), lasciando script e presentazione
    if args.registry_only:
        if not p[F_SCRIPT].exists():
            return {"pmcid": row["pmcid"], "status": "skipped (no script)", "cost_usd": 0.0, "calls": []}
        if not args.overwrite and _is_v2(p[F_REGISTRY]):
            return {"pmcid": row["pmcid"], "status": "skipped", "cost_usd": 0.0, "calls": []}
        backup = case_dir / F_REGISTRY_V1
        if p[F_REGISTRY].exists() and not backup.exists():
            backup.write_text(p[F_REGISTRY].read_text(encoding="utf-8"), encoding="utf-8")
        calls.append(build_registry(row, args, p[F_REGISTRY]))
        _append_cost(case_dir, calls, args)
        return {"pmcid": row["pmcid"], "status": "ok", "cost_usd": calls[0]["cost_usd"], "calls": calls}

    if not args.overwrite and all(f.exists() for f in p.values()):
        return {"pmcid": row["pmcid"], "status": "skipped", "cost_usd": 0.0, "calls": []}

    # 1) diagnosi vera (nessuna chiamata)
    write_atomic(p[F_DIAGNOSIS], json.dumps({
        "pmcid": row["pmcid"],
        "diagnosis": row["final_diagnosis"],
        "title": row.get("title"),
        "article_link": row.get("article_link"),
    }, ensure_ascii=False, indent=2))

    # 2) script del paziente
    if args.overwrite or not p[F_SCRIPT].exists():
        msg = script_builder_message(row["case_prompt"], row["text"], row["final_diagnosis"])
        script, usage = call_llm(SCRIPT_BUILDER_PROMPT, msg, args)
        write_atomic(p[F_SCRIPT], script + "\n")
        calls.append(usage_record("script", usage, args.model, args.reasoning))
    script = p[F_SCRIPT].read_text(encoding="utf-8")

    # 3) registro degli esami
    if args.overwrite or not p[F_REGISTRY].exists():
        calls.append(build_registry(row, args, p[F_REGISTRY]))

    # 4) presentazione iniziale
    if args.overwrite or not p[F_PRESENTATION].exists():
        pres, usage = call_llm(INITIAL_PRESENTATION_PROMPT, initial_presentation_message(script), args, json_mode=True)
        write_atomic(p[F_PRESENTATION], pres["initial_presentation"].strip() + "\n")
        write_atomic((case_dir / "initial_presentation.json"), 
            json.dumps(pres, ensure_ascii=False, indent=2))
        calls.append(usage_record("presentation", usage, args.model, args.reasoning))

    _append_cost(case_dir, calls, args)
    return {"pmcid": row["pmcid"], "status": "ok",
            "cost_usd": sum(c["cost_usd"] for c in calls), "calls": calls}


def _is_v2(path):
    """True se il registro esiste ed è già nel formato v2 (con le chiavi prior e background)."""
    if not path.exists():
        return False
    try:
        reg = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return "prior" in reg and "background" in reg


def build_registry(row, args, path):
    """Registro v2: background (diagnosi già note), prior (loro esami), findings (esami ordinabili)."""
    msg = registry_text_message(row["text"], row.get("case_prompt") or "", row["final_diagnosis"])
    reg, usage = call_llm(REGISTRY_TEXT_PROMPT, msg, args, json_mode=True,
                          reasoning_level=args.registry_reasoning, model=args.registry_model)
    if not isinstance(reg, dict) or "findings" not in reg:
        raise RuntimeError("registro senza chiave 'findings'")
    reg = {"background": str(reg.get("background") or "").strip(),
           "prior": reg.get("prior") or [],
           "findings": reg.get("findings") or []}
    reg, _ = clean_registry(reg)
    write_atomic(path, json.dumps(reg, ensure_ascii=False, indent=2))
    return usage_record("registry", usage, args.registry_model, args.registry_reasoning)


def _append_cost(case_dir, calls, args):
    """Costo: si somma a quello di eventuali run precedenti."""
    cost_file = case_dir / F_COST
    previous = json.loads(cost_file.read_text())["calls"] if cost_file.exists() and not args.overwrite else []
    all_calls = previous + calls
    write_atomic(cost_file, json.dumps({
        "model": args.model, "registry_model": args.registry_model, "reasoning": args.reasoning,
        "registry_reasoning": args.registry_reasoning, "temperature": args.temperature,
        "total_cost_usd": round(sum(c["cost_usd"] for c in all_calls), 6),
        "calls": all_calls,
    }, indent=2))


# --------------------------------------------------------------------------- stima

def estimate(ds, args, split_size):
    (pi, po), (ri, ro) = PRICES[args.model], PRICES[args.registry_model]
    tok = lambda s: len(s) / CHARS_PER_TOKEN  # noqa: E731
    rows = []
    for r in ds:
        text_t = tok(r["text"])
        s_in = tok(SCRIPT_BUILDER_PROMPT) + tok(script_builder_message(r["case_prompt"], r["text"], r["final_diagnosis"]))
        g_in = tok(REGISTRY_TEXT_PROMPT) + tok(registry_text_message(r["text"], r["case_prompt"],
                                                                    r["final_diagnosis"]))
        g_out = min(EST_REGISTRY_OUT_MAX, max(EST_REGISTRY_OUT_MIN, EST_REGISTRY_OUT_RATIO * text_t))
        p_in = tok(INITIAL_PRESENTATION_PROMPT) + EST_SCRIPT_OUT
        tin = s_in + g_in + p_in
        tout = EST_SCRIPT_OUT + g_out + EST_PRESENTATION_OUT + 3 * args.est_reasoning
        cost = ((s_in + p_in) * pi + g_in * ri
                + (EST_SCRIPT_OUT + EST_PRESENTATION_OUT + 2 * args.est_reasoning) * po
                + (g_out + args.est_reasoning) * ro) / 1e6
        rows.append((tin, tout, cost))

    n = len(rows)
    costs = sorted(c for *_, c in rows)
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    print(f"\nSTIMA ({n} casi; script e presentazione: {args.model}; registro: {args.registry_model})")
    print(f"  token input medi per caso : {mean([r[0] for r in rows]):,.0f}")
    print(f"  token output medi per caso: {mean([r[1] for r in rows]):,.0f}  "
          f"(di cui reasoning ipotizzato: {3 * args.est_reasoning:,})")
    print(f"  costo per caso  media ${mean(costs):.4f} | mediana ${costs[n // 2]:.4f} | "
          f"min ${costs[0]:.4f} | max ${costs[-1]:.4f}")
    for k in (100, 1000):
        print(f"  {k:>5} casi ≈ ${mean(costs) * k:,.2f}")
    if split_size:
        print(f"  split intero ({split_size} casi) ≈ ${mean(costs) * split_size:,.2f}")
    print("  NB: è una stima a ~4 caratteri/token con output ipotizzati; "
          "il dato vero lo dà un run con --n 5.")


# --------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=5, help="numero di casi da campionare (0 = tutto lo split)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pmcids", nargs="*", help="elabora solo questi pmcid")
    ap.add_argument("--min-age", type=float, default=5,
                    help="esclude i pazienti più giovani di così (anni); 0 = nessun filtro")
    ap.add_argument("--out", type=Path, default=Path("medcase"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--reasoning", default="minimal", choices=["none", "default", "minimal", "low", "medium", "high"],
                    help="sforzo di ragionamento; i token di reasoning si pagano come output")
    ap.add_argument("--registry-model", default=DEFAULT_REGISTRY_MODEL,
                    help="modello usato solo per il registro degli esami")
    ap.add_argument("--registry-reasoning", default="low",
                    choices=["none", "default", "minimal", "low", "medium", "high"],
                    help="sforzo di ragionamento solo per il registro degli esami")
    ap.add_argument("--temperature", type=float, default=None,
                    help="di default non inviata (Google la sconsiglia per Gemini 3.x)")
    ap.add_argument("--max-tokens", type=int, default=32000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--registry-only", action="store_true",
                    help="rigenera solo finding_registry_to.json (formato v2), salta i registri già v2")
    ap.add_argument("--from-folders", action="store_true",
                    help="elabora i pmcid delle cartelle già presenti in --out (tutti gli split)")
    ap.add_argument("--estimate", action="store_true", help="solo stima dei costi, nessuna chiamata al modello")
    ap.add_argument("--est-reasoning", type=int, default=0,
                    help="(--estimate) token di reasoning ipotizzati per chiamata")
    ap.add_argument("--check-names", action="store_true",
                    help="controlla che il nome del foglio di invio coincida con lo script, poi esce")
    ap.add_argument("--reset-bad-names", action="store_true",
                    help="(--check-names) cancella le presentazioni disallineate per rigenerarle")
    args = ap.parse_args(argv)

    if args.check_names:
        return check_names(args.out, reset=args.reset_bad_names)

    for m in dict.fromkeys([args.model, args.registry_model]):
        price_in, price_out, live = get_price(m)
        PRICES[m] = (price_in, price_out)
        print(f"Modello {m}: ${price_in:.2f}/M input, ${price_out:.2f}/M output "
              f"({'OpenRouter' if live else 'fallback'})")

    if args.from_folders:
        args.pmcids = sorted(d.name for d in args.out.iterdir() if d.is_dir() and not d.name.startswith("_"))
        args.min_age = 0  # le cartelle esistenti hanno già passato il filtro
    ds, split_size = load_cases(args.split, args.n, args.seed, args.pmcids, args.min_age)

    if args.estimate:
        estimate(ds, args, split_size)
        return

    if "OPENROUTER_API_KEY" not in os.environ:
        sys.exit("Imposta OPENROUTER_API_KEY (oppure usa --estimate).")

    args.out.mkdir(exist_ok=True)
    results, lock = [], threading.Lock()
    def record(i, total, pmcid, fn):
        try:
            res = fn()
        except Exception as e:  # noqa: BLE001
            res = {"pmcid": pmcid, "status": f"error: {e}", "cost_usd": 0.0, "calls": []}
        with lock:
            results.append(res)
        print(f"[{i}/{total}] {pmcid}: {res['status']}  ${res['cost_usd']:.4f}", flush=True)

    try:
        if args.workers <= 1:  # nel thread principale: un'interruzione ferma tutto subito
            for i, row in enumerate(ds, 1):
                record(i, len(ds), row["pmcid"], lambda row=row: process_case(row, args))
        else:
            pool = ThreadPoolExecutor(max_workers=args.workers)
            futures = {pool.submit(process_case, row, args): row["pmcid"] for row in ds}
            try:
                for i, fut in enumerate(as_completed(futures), 1):
                    record(i, len(futures), futures[fut], fut.result)
            finally:  # su interruzione: i casi non ancora iniziati vengono annullati
                pool.shutdown(wait=False, cancel_futures=True)
    except KeyboardInterrupt:
        print("\nInterrotto: i file già completati restano, al prossimo run si riparte da lì.")

    # riepilogo
    log = args.out / "_generation_log.csv"
    new = not log.exists()
    with log.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["pmcid", "status", "step", "prompt_tokens", "completion_tokens",
                        "reasoning_tokens", "cost_usd", "model", "reasoning"])
        for r in results:
            for c in r["calls"] or [{}]:
                w.writerow([r["pmcid"], r["status"], c.get("step"), c.get("prompt_tokens"),
                            c.get("completion_tokens"), c.get("reasoning_tokens"),
                            c.get("cost_usd"), c.get("model"), c.get("reasoning")])

    done = [r for r in results if r["status"] == "ok" and len(r["calls"]) == (1 if args.registry_only else 3)]
    errors = [r for r in results if r["status"].startswith("error")]
    total = sum(r["cost_usd"] for r in results)
    print(f"\nCompletati {len(done)} | saltati {sum(r['status'] == 'skipped' for r in results)} "
          f"| errori {len(errors)} | spesa di questo run ${total:.4f}")
    if done:
        per_case = sum(r["cost_usd"] for r in done) / len(done)
        by_step = {}
        for r in done:
            for c in r["calls"]:
                s = by_step.setdefault(c["step"], [0, 0, 0, 0.0])
                s[0] += c["prompt_tokens"]; s[1] += c["completion_tokens"]
                s[2] += c["reasoning_tokens"]; s[3] += c["cost_usd"]
        print(f"Costo REALE medio per caso: ${per_case:.4f}")
        for step, (pt, ct, rt, cost) in by_step.items():
            k = len(done)
            print(f"  {step:<13} in {pt / k:>7,.0f} | out {ct / k:>7,.0f} (reasoning {rt / k:,.0f}) | ${cost / k:.4f}")
        for k in (100, 1000):
            print(f"  {k:>5} casi ≈ ${per_case * k:,.2f}")
        print(f"  split intero ({split_size}) ≈ ${per_case * split_size:,.2f}")
    for r in errors:
        print(f"  ERRORE {r['pmcid']}: {r['status']}")
    return results


def run(n=1, split="train", seed=42, pmcids=None, out="medcase", model=DEFAULT_MODEL,
        reasoning="minimal", workers=1, overwrite=False, estimate=False, max_tokens=32000,
        min_age=5, registry_reasoning="low", temperature=None, registry_model=DEFAULT_REGISTRY_MODEL,
        registry_only=False, from_folders=False):
    """Comodo da notebook: run(n=1), run(n=20, workers=4), run(estimate=True, n=500),
    run(registry_only=True, pmcids=["PMC1079925"]), run(registry_only=True, from_folders=True, workers=8)."""
    argv = ["--n", str(n), "--split", split, "--seed", str(seed), "--out", str(out),
            "--model", model, "--reasoning", reasoning, "--workers", str(workers),
            "--max-tokens", str(max_tokens), "--min-age", str(min_age),
            "--registry-reasoning", registry_reasoning, "--registry-model", registry_model]
    if temperature is not None:
        argv += ["--temperature", str(temperature)]
    if pmcids:
        argv += ["--pmcids", *pmcids]
    if overwrite:
        argv.append("--overwrite")
    if estimate:
        argv.append("--estimate")
    if registry_only:
        argv.append("--registry-only")
    if from_folders:
        argv.append("--from-folders")
    return main(argv)


if __name__ == "__main__":
    main()