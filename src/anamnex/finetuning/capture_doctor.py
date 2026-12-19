"""
Registra, per ogni simulazione di clinical_sim, la storia ESATTA che il medico ha ricevuto
(system prompt, messaggio iniziale, contatore dei turni, risposte del paziente, risultati,
avvisi di formato...) e la salva nel risultato come `doctor_messages`.

Non modifica clinical_sim.py: sostituisce dall'esterno `sim.chat` e `sim.run`.
Va attivato subito dopo l'import, prima di lanciare le simulazioni:

    import clinical_sim as sim
    import capture_doctor
    capture_doctor.enable(sim)
    ... poi le simulazioni come al solito (sim.run(...) o la tua funzione batch)

Ogni risultato avrà in più:
    "doctor_messages": [...]   la lista di messaggi dell'ULTIMA chiamata al medico (= tutta la
                               storia fino all'azione finale esclusa); le immagini, se ci sono,
                               sono sostituite da "[image]" e contate in doctor_images
    "doctor_calls": N          quante chiamate al medico ci sono state
"""
import copy
import functools
import threading

DOCTOR_MARK = "You are the physician"     # inizio del system prompt del medico in clinical_sim
_local = threading.local()


def _messages_of(args, kwargs):
    if "messages" in kwargs:
        return kwargs["messages"]
    return args[1] if len(args) > 1 else None


def _model_of(args, kwargs):
    return kwargs.get("model", args[0] if args else None)


def _is_doctor_call(sim, args, kwargs, msgs):
    if not msgs or not isinstance(msgs, list) or not isinstance(msgs[0], dict):
        return False
    first = msgs[0].get("content")
    if msgs[0].get("role") == "system" and isinstance(first, str):
        return first.startswith(DOCTOR_MARK)
    return _model_of(args, kwargs) == getattr(sim, "DOCTOR_MODEL", object())


def sanitize(messages):
    """Copia serializzabile: i contenuti multimodali diventano testo, le immagini '[image]'."""
    out, n_img = [], 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for p in c:
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(p.get("text", ""))
                else:
                    parts.append("[image]")
                    n_img += 1
            c = "".join(parts)
        elif not isinstance(c, str):
            c = str(c)
        out.append({"role": m.get("role"), "content": c})
    return out, n_img


def enable(sim):
    if getattr(sim, "_capture_doctor_enabled", False):
        return
    orig_chat, orig_run = sim.chat, sim.run

    @functools.wraps(orig_chat)
    def chat(*args, **kwargs):
        msgs = _messages_of(args, kwargs)
        rec = getattr(_local, "rec", None)
        if rec is not None and _is_doctor_call(sim, args, kwargs, msgs):
            rec["last"] = copy.deepcopy(msgs)       # la storia viene modificata dopo: copia
            rec["calls"] += 1
        return orig_chat(*args, **kwargs)

    @functools.wraps(orig_run)
    def run(*args, **kwargs):
        prev = getattr(_local, "rec", None)
        _local.rec = {"last": None, "calls": 0}
        try:
            res = orig_run(*args, **kwargs)
        finally:
            rec, _local.rec = _local.rec, prev
        if isinstance(res, dict):
            if rec["last"] is not None:
                msgs, n_img = sanitize(rec["last"])
                res["doctor_messages"] = msgs
                res["doctor_images"] = n_img
                res["doctor_calls"] = rec["calls"]
            else:
                res["doctor_messages"] = None    # chiamata al medico non intercettata
        return res

    sim.chat, sim.run = chat, run
    sim._capture_doctor_enabled = True
    print("capture_doctor attivo: i risultati conterranno 'doctor_messages'")
