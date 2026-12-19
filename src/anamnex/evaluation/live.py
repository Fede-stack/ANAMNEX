import json
import os
import re
import time
from pathlib import Path

from . import clinical_sim as _cs
from . import customize as _cz
from .benchmark import configure, list_cases

_quiet = lambda *a, **k: None


class LiveSession:

    """one encounter with a person as the doctor."""
    def __init__(self, case_dir, max_turns=_cs.MAX_TURNS, out="live_sessions", **models):
        if models:
            configure(**models)
        self.case_dir = Path(case_dir)
        self.max_turns = max_turns
        self.out = Path(out)
        (self.true_diagnosis, registry, script, (self.name, self.sex, self.age),
         self.opening) = _cs.load_saved_case(self.case_dir, max_turns, _quiet)
        self.entries, self.catalog = _cs.index_registry(registry)
        self.prior_entries = {f"P{i:03d}": e for i, e in enumerate(registry.get("prior") or [], 1)}
        self.prior_catalog = "\n".join(
            f"[{k}] {e['test']}" + (f" (also: {', '.join(e['aliases'])})" if e.get("aliases")
                                    else "") + f"\n    result: {e['result']}"
            for k, e in self.prior_entries.items())
        self.patient_history = [{"role": "system",
                                 "content": _cs.patient_prompt(script, self.name, self.sex,
                                                               self.age)}]
        self.doctor_history = [{"role": "user", "content": self.opening}]  # collects results
        self.transcript, self.delivered, self.log = [], {}, []
        self.turn, self.result = 0, None
        self.started = time.strftime("%Y-%m-%d %H:%M:%S")

    @property
    def finished(self):
        return self.result is not None

    @property
    def turns_left(self):
        return self.max_turns - self.turn

    # roll back a turn when a model call fails
    def _undo(self, n_transcript, histories):
        self.turn -= 1
        del self.transcript[n_transcript:]
        for h, n in histories:
            del h[n:]

    def _spend(self, action):
        if self.finished:
            raise RuntimeError("the encounter is over")
        if self.turn >= self.max_turns:
            raise RuntimeError("no turns left: give your diagnosis")
        self.turn += 1
        self.transcript.append(f"DOCTOR: {action}")

    def ask(self, question):
        question = " ".join(str(question).split())
        if not question:
            raise ValueError("empty question")
        n_t, n_p = len(self.transcript), len(self.patient_history)
        self._spend(f"ASK: {question}")
        self.patient_history.append({"role": "user", "content": question})
        try:
            with _cz.as_role("patient"):
                reply = _cs.chat(_cs.PATIENT_MODEL, self.patient_history, temperature=0.0)
        except (Exception, SystemExit) as e:
            self._undo(n_t, [(self.patient_history, n_p)])
            raise RuntimeError(f"the patient model failed: {e}") from None
        reply = " ".join(reply.replace("\n", " ").split()[:_cs.PATIENT_WORD_CAP])
        self.patient_history.append({"role": "assistant", "content": reply})
        self.transcript.append(f"PATIENT: {reply}")
        self.log.append({"turn": self.turn, "action": "ASK", "text": question, "reply": reply})
        return reply

    def test(self, order):
        raw = " ".join(str(order).split())
        if not raw:
            raise ValueError("empty order")
        n_t = len(self.transcript)
        self._spend(f"TEST: {raw}")
        order = _cs.clean_order(raw)
        notes = []
        n_before = len(self.doctor_history)
        delivered_before = dict(self.delivered)
        try:
            _cs.handle_test(order, self.entries, self.catalog, [], self.doctor_history,
                            self.transcript, self.delivered,
                            lambda *a, **k: notes.append(" ".join(map(str, a)).strip()),
                            image_tables=(), prior_entries=self.prior_entries,
                            prior_catalog=self.prior_catalog)
        except (Exception, SystemExit) as e:
            self._undo(n_t, [(self.doctor_history, n_before)])
            self.delivered = delivered_before
            raise RuntimeError(f"the clerk failed: {e}") from None
        new = self.doctor_history[n_before:]
        result = new[-1]["content"] if new else "(no result)"
        result = re.sub(r"^Result of .*?:\n", "", result, count=1)
        clerk = next((n for n in notes if n.startswith("[clerk:")), "")
        self.log.append({"turn": self.turn, "action": "TEST", "text": raw, "sent_to_clerk": order,
                         "result": result, "clerk": clerk})
        return result

    def diagnose(self, diagnosis, differential="", reasoning=""):
        diagnosis = " ".join(str(diagnosis).split())
        if not diagnosis:
            raise ValueError("empty diagnosis")
        if self.finished:
            raise RuntimeError("the encounter is over")
        line = f"DIAGNOSIS: {diagnosis}"
        if differential.strip():
            line += f" || DIFFERENTIAL: {' '.join(differential.split())}"
        if reasoning.strip():
            line += f" || REASONING: {' '.join(reasoning.split())}"
        try:
            verdict, explanation = _cs.grade_diagnosis(line, self.true_diagnosis)
        except (Exception, SystemExit) as e:
            raise RuntimeError(f"the examiner failed: {e}") from None
        self.transcript.append(f"DOCTOR: {line}")
        self.result = {"verdict": verdict, "explanation": explanation,
                       "doctor_diagnosis": diagnosis, "true_diagnosis": self.true_diagnosis}
        return self.result

    def record(self):
        return {"mode": "live", "case": str(self.case_dir), "started": self.started,
                "patient": {"name": self.name, "age": self.age, "sex": self.sex},
                "doctor_opening_message": self.opening,
                "models": {"patient": _cs.PATIENT_MODEL, "clerk": _cs.CLERK_MODEL or _cs.DATA_MODEL,
                           "examiner": _cs.EXAMINER_MODEL},
                "settings": _cz.settings(), "max_turns": self.max_turns, "turns_used": self.turn,
                "actions": self.log, "transcript": self.transcript,
                **({"true_diagnosis": self.true_diagnosis, **self.result} if self.result else {})}

    def save(self):
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / f"{self.case_dir.name}_{time.strftime('%Y%m%d-%H%M%S')}.json"
        path.write_text(json.dumps(self.record(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path


def build_app(cases="medcase", case_dir=None, max_turns=_cs.MAX_TURNS, out="live_sessions"):
    """gradio app, not launched."""
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no telemetry
    try:
        import gradio as gr
    except ImportError:
        raise ImportError("The live mode needs Gradio: pip install 'anamnex[live]'") from None

    choices = ([Path(case_dir).name] if case_dir else
               [d.name for d in list_cases(cases)])
    root = Path(case_dir).parent if case_dir else Path(cases)
    if not choices:
        raise FileNotFoundError(f"no complete case folder in {root}")
    chat_kwargs = {"type": "messages"} if "type" in gr.Chatbot.__init__.__code__.co_varnames else {}

    def turns_md(s):
        return f"**Turn {s.turn} of {s.max_turns}** · {s.turns_left} left" if s else ""

    def start(name):
        s = LiveSession(root / name, max_turns=max_turns, out=out)
        return (s, [], f"### {s.name}, {s.age}, {s.sex}\n\n{s.opening}", turns_md(s), "",
                gr.update(interactive=True), gr.update(interactive=True),
                gr.update(interactive=True))

    def act(kind, text, s, history):
        if s is None:
            raise gr.Error("Start a case first.")
        text = (text or "").strip()
        if not text:
            return s, history, turns_md(s), ""
        try:
            if kind == "ask":
                history = history + [{"role": "user", "content": f"**ASK** · {text}"}]
                reply = s.ask(text)
                history = history + [{"role": "assistant", "content": reply}]
            else:
                history = history + [{"role": "user", "content": f"**TEST** · {text}"}]
                result = s.test(text)
                history = history + [{"role": "assistant",
                                      "content": f"🧪 **Result**\n\n{result}"}]
        except RuntimeError as e:
            raise gr.Error(str(e))
        return s, history, turns_md(s), ""

    def diagnose(dx, ddx, why, s):
        if s is None:
            raise gr.Error("Start a case first.")
        if not (dx or "").strip():
            raise gr.Error("Write a diagnosis.")
        try:
            r = s.diagnose(dx, ddx or "", why or "")
        except RuntimeError as e:
            raise gr.Error(str(e))
        path = s.save()
        icon = {"correct": "✅", "incorrect": "❌"}.get(r["verdict"], "❔")
        md = (f"## {icon} {r['verdict'].upper()}\n\n**Your diagnosis:** {r['doctor_diagnosis']}  \n"
              f"**Reference diagnosis:** {r['true_diagnosis']}\n\n{r['explanation']}\n\n"
              f"*{s.turn} turns used · session saved to `{path}`*")
        return md, gr.update(interactive=False), gr.update(interactive=False), \
            gr.update(interactive=False)

    with gr.Blocks(title="Anamnex · live encounter") as app:
        state = gr.State(None)
        gr.Markdown("# Anamnex · live encounter\nYou are the doctor. Ask the patient one thing at "
                    "a time, order investigations by name, then commit to a diagnosis.")
        with gr.Row():
            case = gr.Dropdown(choices, value=choices[0], label="Case", scale=4)
            start_btn = gr.Button("Start encounter", variant="primary", scale=1)
        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(label="Encounter", height=480, **chat_kwargs)
                box = gr.Textbox(label="Question for the patient, or investigation to order",
                                 placeholder="e.g. When did the pain start?  /  CT of the chest",
                                 lines=1)
                with gr.Row():
                    ask_btn = gr.Button("Ask the patient", interactive=False)
                    test_btn = gr.Button("Order investigation", interactive=False)
            with gr.Column(scale=2):
                turns = gr.Markdown()
                referral = gr.Markdown("Choose a case and start the encounter.")
                with gr.Accordion("Diagnosis", open=True):
                    dx = gr.Textbox(label="Leading diagnosis")
                    ddx = gr.Textbox(label="Differential (optional)", lines=2)
                    why = gr.Textbox(label="Reasoning (optional)", lines=2)
                    dx_btn = gr.Button("Submit diagnosis", variant="stop", interactive=False)
                verdict = gr.Markdown()

        start_btn.click(start, case, [state, chat, referral, turns, verdict, ask_btn, test_btn,
                                      dx_btn], api_name="start")
        def ask(t, s, h):
            return act("ask", t, s, h)

        def order(t, s, h):
            return act("test", t, s, h)

        ask_btn.click(ask, [box, state, chat], [state, chat, turns, box], api_name="ask")
        box.submit(ask, [box, state, chat], [state, chat, turns, box], api_name=False)
        test_btn.click(order, [box, state, chat], [state, chat, turns, box], api_name="test")
        dx_btn.click(diagnose, [dx, ddx, why, state], [verdict, ask_btn, test_btn, dx_btn],
                     api_name="diagnose")
    return app


def launch_live(cases="medcase", case_dir=None, max_turns=_cs.MAX_TURNS, out="live_sessions",
                share=False, server_port=None, inbrowser=True, **models):
    """open the live interface."""
    if models:
        configure(**models)
    app = build_app(cases, case_dir, max_turns, out)
    return app.launch(share=share, server_port=server_port, inbrowser=inbrowser)
