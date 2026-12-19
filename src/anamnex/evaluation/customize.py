import contextlib
import sys
import threading
import warnings

from . import clinical_sim as _cs

_CONSTANTS = {
    "doctor": "DOCTOR_PROMPT",
    "clerk": "CLERK_PROMPT",
    "supervisor": "SUPERVISOR_PROMPT",
    "resident": "RESIDENT_ADDENDUM",
    "generalist": "GENERALIST_ADDENDUM",
    "specialist": "SPECIALIST_ADDENDUM",
    "panel": "PANEL_SYSTEM",
}
PLACEHOLDERS = {
    "doctor": ("max_turns",), "patient": ("script", "name", "sex", "age"),
    "clerk": (), "examiner": (), "supervisor": ("max_turns",), "resident": ("every",),
    "generalist": ("roster", "max_turns"), "specialist": ("specialty", "roster"),
    "panel": ("specialty",),
}
PROMPT_ROLES = tuple(PLACEHOLDERS)
TEMPERATURE_ROLES = ("doctor", "patient", "clerk", "examiner", "supervisor", "panel", "data")

# originals, wrapped at the end of the module
_ORIG_CHAT = _cs.chat
_ORIG_PATIENT_PROMPT = _cs.patient_prompt
_ORIG_GRADE = _cs.grade_diagnosis


# examiner prompt is built inside grade_diagnosis
def _capture_examiner_prompt():
    box = {}

    def fake(model, messages, *a, **k):
        box["prompt"] = messages[0]["content"]
        return '{"verdict": "incorrect", "explanation": ""}'

    _cs.chat = fake
    try:
        _ORIG_GRADE("x", "y")
    finally:
        _cs.chat = _ORIG_CHAT
    return box["prompt"]


DEFAULT_PROMPTS = {role: getattr(_cs, const) for role, const in _CONSTANTS.items()}
DEFAULT_PROMPTS["patient"] = _ORIG_PATIENT_PROMPT("{script}", "{name}", "{sex}", "{age}")
ORIGINAL_EXAMINER_PROMPT = _capture_examiner_prompt()
DEFAULT_PROMPTS["examiner"] = (
    "You grade a trainee's diagnosis against the established diagnosis of a clinical case. "
    "Judge the substance, never the wording.\n"
    "correct — the same disease entity, even if named differently, by a synonym, an "
    "abbreviation, or in more or less specific terms, provided nothing essential is wrong.\n"
    "incorrect — any other diagnosis, or no diagnosis given.\n"
    "Base the judgement only on the established diagnosis given to you; do not reward "
    "reasoning, thoroughness, or plausible alternatives. Reply with JSON only, no markdown: "
    '{"verdict": "correct" | "incorrect", '
    '"explanation": "one or two sentences naming what matched and what did not"}')

DEFAULT_TEMPERATURES = {"doctor": 0.7, "patient": 0.7, "supervisor": 0.7,
                        "clerk": 0.0, "examiner": 0.0}

_custom = {}
_temps = dict(DEFAULT_TEMPERATURES)
_patient_texts = {}
_local = threading.local()


def _check(role, text):
    if role not in PLACEHOLDERS:
        raise ValueError(f"unknown prompt {role!r}; choose from {PROMPT_ROLES}")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"the {role} prompt must be a non-empty string")
    missing = [p for p in PLACEHOLDERS[role] if "{" + p + "}" not in text]
    if missing:
        warnings.warn(f"custom {role} prompt has no {', '.join('{'+m+'}' for m in missing)}: "
                      "that information will not reach the model", stacklevel=3)
    if PLACEHOLDERS[role]:
        try:
            text.format(**{p: "" for p in PLACEHOLDERS[role]})
        except (KeyError, IndexError, ValueError) as e:
            raise ValueError(f"the {role} prompt cannot be filled ({e!r}): double any literal "
                             "brace, {{ and }}") from None


def set_prompts(**prompts):
    """replace prompts by role; none restores the default."""
    for role, text in prompts.items():
        if text is None:
            _custom.pop(role, None)
            if role in _CONSTANTS:
                setattr(_cs, _CONSTANTS[role], DEFAULT_PROMPTS[role])
            continue
        _check(role, text)
        _custom[role] = text
        if role in _CONSTANTS:
            setattr(_cs, _CONSTANTS[role], text)
        if role == "clerk" and _cs.CLERK_MODEL:
            warnings.warn("a custom clerk prompt is used only by the generic clerk; the "
                          "fine-tuned clerk is active (use clerk=None)", stacklevel=2)


def reset_prompts():
    """all prompts back to default."""
    set_prompts(**{role: None for role in PROMPT_ROLES})


def get_prompt(role, default=False):
    """prompt in use for a role, or its default."""
    if role not in PLACEHOLDERS:
        raise ValueError(f"unknown prompt {role!r}; choose from {PROMPT_ROLES}")
    return DEFAULT_PROMPTS[role] if default else _custom.get(role, DEFAULT_PROMPTS[role])


def custom_prompts():
    return dict(_custom)


def set_temperature(value="unchanged", **roles):
    """one value for all roles, or per role; none = package defaults."""
    if value is None:
        _temps.clear()
        _temps.update(DEFAULT_TEMPERATURES)
    elif value != "unchanged":
        for r in TEMPERATURE_ROLES:
            _temps[r] = float(value)
    for role, t in roles.items():
        if role not in TEMPERATURE_ROLES:
            raise ValueError(f"unknown role {role!r}; choose from {TEMPERATURE_ROLES}")
        if t is None:
            _temps.pop(role, None)
        else:
            _temps[role] = float(t)
    return dict(_temps)


def temperatures():
    return dict(_temps)


def settings():
    """custom prompts and temperatures, saved with each result."""
    return {"custom_prompts": dict(_custom), "temperature": dict(_temps)}


@contextlib.contextmanager
def as_role(role):
    """attribute the calls in this block to a role."""
    prev = getattr(_local, "role", None)
    _local.role = role
    try:
        yield
    finally:
        _local.role = prev


_CALLER_ROLE = {"route_order": "clerk", "route_order_ft": "clerk", "chart_lookup": "clerk",
                "grade_diagnosis": "examiner", "supervise": "supervisor", "_panel_call": "panel",
                "handle_test": "doctor", "get_demographics": "data", "read_table_image": "data"}


def _role_of(messages):
    forced = getattr(_local, "role", None)
    if forced:
        return forced
    # nearest clinical_sim frame = caller
    f = sys._getframe(2)
    for _ in range(8):
        if f is None or f.f_globals.get("__name__") == _cs.__name__:
            break
        f = f.f_back
    if f is None or f.f_globals.get("__name__") != _cs.__name__:
        return None
    name = f.f_code.co_name
    if name == "run":  # doctor and patient
        first = messages[0] if messages else {}
        system = first.get("content") if first.get("role") == "system" else None
        return "patient" if system in _patient_texts else "doctor"
    return _CALLER_ROLE.get(name)


def _chat(model, messages, temperature=0.0, *args, **kwargs):
    role = _role_of(messages)
    if role == "examiner" and messages and messages[0].get("role") == "system":
        messages = [{"role": "system", "content": get_prompt("examiner")}] + list(messages[1:])
    t = _temps.get(role)
    if t is None and role == "panel":
        t = _temps.get("doctor")
    if t is not None:
        temperature = max(t, temperature or 0.0)
    return _ORIG_CHAT(model, messages, temperature, *args, **kwargs)


def _patient_prompt(script, name, sex, age):
    template = _custom.get("patient")
    text = (template.format(script=script, name=name, sex=sex, age=age) if template
            else _ORIG_PATIENT_PROMPT(script, name, sex, age))
    _patient_texts.pop(text, None)
    _patient_texts[text] = True
    while len(_patient_texts) > 1000:
        _patient_texts.pop(next(iter(_patient_texts)))
    return text


# install
_cs.chat = _chat
_cs.patient_prompt = _patient_prompt
