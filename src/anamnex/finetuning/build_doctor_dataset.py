#!/usr/bin/env python3
"""
Dataset SFT per il MEDICO: dalle conversazioni di un modello forte nell'arena (JSON di clinical_sim)
a esempi multi-turno in formato chat, su cui il modello piccolo impara a fare domande, chiedere esami
e concludere con la diagnosi.

INPUT
    Uno o più JSON di risultati (lista di dict, come results_standard_<modello>.json).
    Fonte della storia del medico, per ogni conversazione:
      1. `doctor_messages` (registrata da capture_doctor.py): la storia ESATTA vista dal medico.
      2. con --approx, per i risultati vecchi senza `doctor_messages`: ricostruzione dal transcript
         usando DOCTOR_PROMPT e turn_note di clinical_sim. È un'approssimazione: verificala prima
         con --check-approx su risultati che hanno anche doctor_messages.

FILTRI (default)
    - solo diagnosi corrette (verdict == "correct"); --include-incorrect per tenerle tutte;
    - niente conclusioni forzate (forced_conclusion) né conversazioni con immagini
      (--keep-image-cases per tenerle, con "[image]" al posto dell'immagine);
    - solo lo scenario "standard" (--scenarios per cambiarlo);
    - i casi in --exclude-cases (es. il test set dell'arena) vengono esclusi del tutto.

LOSS PER TURNO
    Tutti i turni restano nel contesto, ma la loss si calcola solo sulle azioni "buone".
    Sono escluse dalla loss (train_mask = false) le azioni del medico:
      - con formato non valido (non iniziano con ASK:/TEST:/DIAGNOSIS:/PASS:, o seguite da un avviso);
      - che chiedono un esame NON AVAILABLE;
      - che ripetono una richiesta già fatta ("Already provided", o testo identico a un'azione precedente).

OUTPUT (cartella --out)
    train.jsonl, val.jsonl   {"id", "case", "teacher", "split", "messages", "train_mask", "meta"}
                             train_mask ha un booleano per ogni messaggio "assistant", in ordine
    rejected.jsonl           conversazioni scartate e motivo
    summary.json             conteggi

Uso:
    python build_doctor_dataset.py results_standard_*.json --out doctor_sft \
        --exclude-cases arena_test_cases.json
"""
import argparse
import glob
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ACTIONS = ("ASK:", "TEST:", "DIAGNOSIS:", "PASS:")
TURN_NOTE = re.compile(r"\n*\[Turn \d+ of \d+\..*$", re.S)


# ------------------------------------------------------------------ utilità

def norm(s):
    return " ".join(str(s).split()).casefold()


def merge_same_role(msgs):
    """Unisce messaggi consecutivi dello stesso ruolo, come fa clinical_sim per i modelli locali."""
    out = []
    for m in msgs:
        if out and out[-1]["role"] == m["role"]:
            out[-1] = {"role": m["role"], "content": out[-1]["content"] + "\n\n" + m["content"]}
        else:
            out.append(dict(m))
    return out


def final_action(transcript):
    for line in reversed(transcript or []):
        for pref in ("DOCTOR (forced): ", "DOCTOR: "):
            if line.startswith(pref):
                return line[len(pref):].strip()
    return None


def load_results(paths):
    for p in paths:
        data = json.load(open(p, encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("results", [data])
        for r in data:
            yield p, r


def load_case_list(path):
    if not path:
        return set()
    txt = Path(path).read_text(encoding="utf-8")
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):          # es. split_cases.json {"val": [...], "test": [...]}
            obj = [c for v in obj.values() if isinstance(v, list) for c in v]
        return {norm(c) for c in obj}
    except json.JSONDecodeError:
        return {norm(l) for l in txt.splitlines() if l.strip()}


# ------------------------------------------------------------------ ricostruzione approssimata

def approx_messages(r, sim):
    """Ricostruisce la storia del medico dal transcript (solo scenario standard)."""
    msgs = [{"role": "system", "content": sim.DOCTOR_PROMPT},
            {"role": "user", "content": r["doctor_opening_message"]}]
    max_turns = getattr(sim, "MAX_TURNS", 50)
    show = r.get("show_turns", getattr(sim, "SHOW_TURNS", False))
    invalid = getattr(sim, "INVALID_FORMAT", None)
    t, turn = r["transcript"], 0
    last_result = {}
    i = 0
    while i < len(t):
        e = t[i]
        if not e.startswith("DOCTOR"):
            i += 1
            continue
        action = e.split(": ", 1)[1] if ": " in e else ""
        turn += 1
        if show and hasattr(sim, "turn_note"):
            msgs[-1]["content"] += "\n\n" + sim.turn_note(turn, max_turns)
        msgs.append({"role": "assistant", "content": action})
        i += 1
        up = action.upper()
        if up.startswith("DIAGNOSIS:"):
            break
        if i < len(t) and t[i].startswith("PATIENT: "):
            msgs.append({"role": "user", "content": "Patient: " + t[i][len("PATIENT: "):]})
            i += 1
        elif i < len(t) and t[i].startswith("RESULT ("):
            msgs.append({"role": "user", "content": t[i]})
            body = t[i].split("): ", 1)[1] if "): " in t[i] else t[i]
            last_result[norm(action.split(":", 1)[1])] = body
            i += 1
        elif up.startswith("TEST:"):
            # richiesta ripetuta: clinical_sim non la scrive nel transcript (forma di replay_diagnosis.py)
            prev = last_result.get(norm(action.split(":", 1)[1]))
            msgs.append({"role": "user", "content": "Already provided earlier in this encounter: "
                         + (prev[:200] if prev else "(see the earlier result)")
                         + " Do not request it again; take the next step."})
        elif not up.startswith(ACTIONS) and invalid:
            msgs.append({"role": "user", "content": invalid})
        else:
            msgs.append({"role": "user", "content": "(unknown)"})
    return msgs


# ------------------------------------------------------------------ maschera della loss

def turn_labels(msgs):
    """Per ogni messaggio assistant: (train?, motivo)."""
    labels, seen = [], set()
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        a = m["content"].strip()
        nxt = msgs[i + 1]["content"] if i + 1 < len(msgs) else ""
        nxt_head = TURN_NOTE.sub("", nxt)[:400]
        key = norm(a)
        if not a.upper().startswith(ACTIONS):
            lab = (False, "formato non valido")
        elif re.search(r"\binvalid\b|not a valid|wrong format", nxt_head, re.I) and not nxt_head.startswith("Patient:"):
            lab = (False, "formato non valido")
        elif "NOT AVAILABLE" in nxt_head:
            lab = (False, "esame non disponibile")
        elif "already provided" in nxt_head.lower() or key in seen:
            lab = (False, "richiesta ripetuta")
        else:
            lab = (True, "ok")
        seen.add(key)
        labels.append(lab)
    return labels


# ------------------------------------------------------------------ main

def build_one(r, args, sim):
    """Restituisce (messages, meta) oppure solleva ValueError con il motivo dello scarto."""
    if r.get("scenario", "standard") not in args.scenarios:
        raise ValueError(f"scenario {r.get('scenario')}")
    if not args.include_incorrect and not (r.get("verdict") == "correct" or r.get("correct") is True):
        raise ValueError("diagnosi non corretta")
    if r.get("forced_conclusion") and not args.keep_forced:
        raise ValueError("conclusione forzata")

    approx = False
    msgs = r.get("doctor_messages")
    if not msgs:
        if not args.approx:
            raise ValueError("manca doctor_messages (usa capture_doctor o --approx)")
        msgs, approx = approx_messages(r, sim), True
    if r.get("doctor_images") and not args.keep_image_cases:
        raise ValueError("conversazione con immagini")

    msgs = [{"role": m["role"], "content": m["content"].rstrip()} for m in msgs]
    if msgs[-1]["role"] != "assistant":
        fa = final_action(r.get("transcript"))
        if not fa:
            raise ValueError("azione finale non trovata nel transcript")
        msgs.append({"role": "assistant", "content": fa})
    msgs = merge_same_role(msgs)
    if msgs[0]["role"] != "system" or msgs[1]["role"] != "user":
        raise ValueError("struttura inattesa (manca system o primo user)")
    if not msgs[-1]["content"].upper().startswith("DIAGNOSIS:"):
        raise ValueError("l'ultima azione non è una DIAGNOSIS")
    return msgs, approx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+", help="JSON dei risultati (anche con wildcard)")
    ap.add_argument("--out", default="doctor_sft")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--exclude-cases", default=None,
                    help="file con i casi da escludere (lista JSON, split_cases.json o un caso per riga)")
    ap.add_argument("--include-incorrect", action="store_true")
    ap.add_argument("--keep-forced", action="store_true")
    ap.add_argument("--keep-image-cases", action="store_true")
    ap.add_argument("--scenarios", nargs="+", default=["standard"])
    ap.add_argument("--min-trained-turns", type=int, default=3)
    ap.add_argument("--approx", action="store_true",
                    help="ricostruisce dal transcript i risultati senza doctor_messages (richiede clinical_sim)")
    ap.add_argument("--check-approx", action="store_true",
                    help="confronta la ricostruzione con doctor_messages e termina")
    args = ap.parse_args()

    paths = sorted({p for pat in args.results for p in glob.glob(pat)})
    sim = None
    if args.approx or args.check_approx:
        import os, sys
        sys.path.insert(0, os.getcwd())          # clinical_sim.py nella cartella da cui lanci lo script
        import clinical_sim as sim

    if args.check_approx:
        same = tot = 0
        for _, r in load_results(paths):
            if not r.get("doctor_messages") or r.get("scenario", "standard") != "standard":
                continue
            exact = merge_same_role([{"role": m["role"], "content": m["content"].rstrip()}
                                     for m in r["doctor_messages"]])
            rec = merge_same_role([{"role": m["role"], "content": m["content"].rstrip()}
                                   for m in approx_messages(r, sim)])[:len(exact)]
            tot += 1
            if rec == exact:
                same += 1
            elif tot - same <= 3:
                for k, (a, b) in enumerate(zip(rec, exact)):
                    if a != b:
                        print(f"--- {r['case']} messaggio {k} ({b['role']})\nRICOSTRUITO: {a['content'][:300]!r}\n"
                              f"ESATTO:      {b['content'][:300]!r}")
                        break
        print(f"Ricostruzione identica in {same}/{tot} conversazioni")
        return

    exclude = load_case_list(args.exclude_cases)
    keep, rejected, seen = [], [], set()
    reasons = Counter()
    for path, r in load_results(paths):
        case = r.get("case", "?")
        teacher = (r.get("models") or {}).get("doctor", Path(path).stem)
        rid = f"{teacher}|{case}"
        try:
            if norm(case) in exclude:
                raise ValueError("caso escluso")
            msgs, approx = build_one(r, args, sim)
            labels = turn_labels(msgs)
            n_train = sum(t for t, _ in labels)
            if n_train < args.min_trained_turns:
                raise ValueError(f"solo {n_train} turni utili")
            h = hashlib.sha1(json.dumps(msgs, sort_keys=True).encode()).hexdigest()
            if h in seen:
                raise ValueError("duplicato")
            seen.add(h)
        except ValueError as e:
            reasons[str(e).split(" (")[0]] += 1
            rejected.append({"id": rid, "case": case, "teacher": teacher, "reason": str(e)})
            continue
        split = "val" if int(hashlib.sha1(norm(case).encode()).hexdigest(), 16) % 10_000 < args.val_frac * 10_000 else "train"
        keep.append({
            "id": rid, "case": case, "teacher": teacher, "split": split,
            "messages": msgs, "train_mask": [t for t, _ in labels],
            "meta": {"true_diagnosis": r.get("true_diagnosis"), "turns_used": r.get("turns_used"),
                     "approx": approx, "assistant_turns": len(labels), "trained_turns": sum(t for t, _ in labels),
                     "masked": dict(Counter(why for t, why in labels if not t))},
        })

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in ("train", "val"):
        with open(out / f"{s}.jsonl", "w", encoding="utf-8") as f:
            for k in keep:
                if k["split"] == s:
                    f.write(json.dumps(k, ensure_ascii=False) + "\n")
    with open(out / "rejected.jsonl", "w", encoding="utf-8") as f:
        for k in rejected:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
    masked = Counter()
    for k in keep:
        masked.update(k["meta"]["masked"])
    summary = {
        "file_letti": paths,
        "conversazioni_tenute": len(keep),
        "per_split": Counter(k["split"] for k in keep),
        "casi_distinti": len({k["case"] for k in keep}),
        "per_teacher": Counter(k["teacher"] for k in keep),
        "ricostruite_approx": sum(k["meta"]["approx"] for k in keep),
        "turni_assistant": sum(k["meta"]["assistant_turns"] for k in keep),
        "turni_con_loss": sum(k["meta"]["trained_turns"] for k in keep),
        "turni_esclusi_dalla_loss": masked,
        "scartate": len(rejected),
        "motivi_scarto": reasons,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
