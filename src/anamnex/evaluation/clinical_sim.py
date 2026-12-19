"""
Clinical case simulation on top of a case already built and saved on disk.

Case-agnostic: nothing in the prompts refers to a specific patient or disease.
Point --case-dir at a case folder produced by build_medcase.py; nothing is generated here.

Agents (each can run on any back end, chosen by a prefix on the model name):
  1. PATIENT  - plays the patient. One piece of information per answer, very short, lay language.
  2. DOCTOR   - asks one thing at a time, orders tests, maintains a differential diagnosis.
  3. DATA     - at every TEST, decides which entry of the saved findings registry answers the
                order (records clerk). Results are always copied from the registry, never
                written by the model.
  4. EXAMINER - grades the doctor against the established diagnosis saved with the case.

Back ends (prefix the model name):
  "openrouter:..."  OpenRouter            (OPENROUTER_API_KEY)
  "hf:..."          Hugging Face router   (HF_TOKEN)
  "genai:..."       Gemini on Vertex AI   (gcloud auth application-default login)
  "local:..."       transformers on this machine's GPUs

Usage:
    export OPENROUTER_API_KEY="sk-or-..."      # for openrouter: models
    export HF_TOKEN="hf_..."                   # for hf: models
    gcloud auth application-default login      # for genai: models
    python clinical_sim.py --case-dir "/path/to/case folder"

Files the case folder must already contain (built by build_medcase.py):
    true_diagnosis.json, finding_registry_to.json, patient_script.md,
    initial_presentation.txt (or .json).
Files written here: demographics.json (only if name/sex/age are not saved yet) and
session_output.txt.
"""

import argparse
import base64
import json
import mimetypes
import os
import re
import sys
import threading
import time
import unicodedata
from pathlib import Path
from panel_fallback import panel_fallback
import requests

# --------------------------------------------------------------------------- #
# Back ends and models
# --------------------------------------------------------------------------- #
# Two HTTP back ends, both speaking the OpenAI chat-completions dialect.
PROVIDERS = {
    "openrouter": {"url": "https://openrouter.ai/api/v1/chat/completions",
                   "env": "OPENROUTER_API_KEY"},
    "hf": {"url": "https://router.huggingface.co/v1/chat/completions",
           "env": "HF_TOKEN"},
}
LOCAL_PROVIDER = "local"          # transformers, on this machine's GPUs — no API, no key
GENAI_PROVIDER = "genai"          # Gemini on Vertex AI via google-genai — ADC credentials, no key
DEFAULT_PROVIDER = "openrouter"

API_KEYS = {name: os.environ.get(cfg["env"], "") for name, cfg in PROVIDERS.items()}

# Vertex AI settings, applied to every "genai:" model.
GENAI_PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "glossy-depot-480808-m8")
GENAI_LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "global")
GENAI_THINKING_BUDGET = 0         # 0 = thinking off; None = the model's default
EMPTY_RETRY_TEMPERATURE = 0.3     # used only to retry a call that came back empty
EMPTY_REPLY_NUDGE = ("(Your previous reply was empty. Reply now, following your instructions "
                     "exactly.)")
_GENAI_CLIENT = None

# Local generation settings, applied to every "local:" model.
LOCAL_DTYPE = "bfloat16"          # "bfloat16", "float16", or "auto"
LOCAL_DEVICE_MAP = 'cuda:0'        # None = automatic ("auto" with CUDA, "mps" on a Mac, else "cpu")
LOCAL_LOAD_IN_4BIT = False        # True needs bitsandbytes; roughly quarters the VRAM needed
LOCAL_MAX_NEW_TOKENS = 1024       # generation cap
_LOCAL_MODELS = {}                # model_id -> (model, processor/tokenizer, is_multimodal)
# Local models to load as plain text LMs even if their config still carries a vision part (the
# fine-tuned patient is trained and served as text only, with its own ChatML template).
LOCAL_TEXT_ONLY = {"FritzStack/patient-qwen3.5-4b",
                   "FritzStack/hx2dx-clerk-medgemma-1.5-4b"}   # fine-tuned clerk: text only
# One local generation at a time: parallel case threads share the loaded model.
_LOCAL_LOCK = threading.Lock()
# Thinking for "local:" models (id WITHOUT the prefix), set with set_local_thinking().
LOCAL_TEMPLATE_KWARGS = {}          # model_id -> extra chat-template kwargs, e.g. enable_thinking
LOCAL_MAX_NEW_TOKENS_BY_MODEL = {}  # model_id -> reasoning budget in tokens (thinking models)
LOCAL_ANSWER_TOKENS = 512           # after the reasoning is closed, room left for the answer
# Delimiters of the reasoning span in local output, tried in order.
LOCAL_REASONING_MARKERS = [("<think>", "</think>"),                 # Qwen3/3.5, DeepSeek-R1, ...
                           ("<|inner_prefix|>", "<|inner_suffix|>")]  # Apertus

# Prefix a model with its provider to choose the back end, e.g.
#   "openrouter:google/gemma-4-31b-it", "hf:Qwen/Qwen3-32B", "genai:gemini-3.7-flash"
# Without a prefix, DEFAULT_PROVIDER is used.
PATIENT_MODEL = "local:FritzStack/patient-qwen3.5-4b"      # fine-tuned simulated patient
DOCTOR_MODEL = "openrouter:google/gemma-4-31b-it"
DATA_MODEL = "openrouter:google/gemma-4-31b-it"
EXAMINER_MODEL = "openrouter:google/gemini-3.5-flash-lite"
SUPERVISOR_MODEL = None        # the attending in the "doctor_in_training" scenario (set_models)
# Fine-tuned records clerk, distilled from Gemini (see FT_CLERK_PROMPT). None = the generic clerk
# (DATA_MODEL with CLERK_PROMPT). DATA_MODEL is still used for everything else (demographics, ...).
CLERK_MODEL = "local:FritzStack/hx2dx-clerk-medgemma-1.5-4b"

SCRIPT_FILENAME = "patient_script.md"          # saved with the case; never read as case material
DIAGNOSIS_FILENAME = "true_diagnosis.json"     # saved with the case; correctable by hand
# Text-only setting: every investigation is in this file (no images), and the opening line the
# physician receives is saved in the case folder. Both are required; nothing is regenerated.
REGISTRY_TO_FILENAMES = ("findings_registry_to.json", "finding_registry_to.json")
PRESENTATION_FILENAMES = ("initial_presentation.txt", "initial_presentation.json")
DEMOGRAPHICS_FILENAME = "demographics.json"    # name / sex / age, read once from the script

MAX_TURNS = 50
SHOW_TURNS = True              # tell the doctor, at every turn, how many turns are left

# Scenarios
#   "standard"            — one physician conducts the encounter alone.
#   "doctor_in_training"  — a resident conducts it; every SUPERVISION_EVERY turns an attending
#                           (SUPERVISOR_MODEL) reviews what has been gathered and gives feedback.
#                           The attending's turns are not counted; the resident gives the diagnosis.
#   "specialty_network"   — a general physician receives the patient and hands the case (PASS) to
#                           one of SPECIALTIES; each specialist can investigate, diagnose, or pass
#                           it on with the whole encounter so far. A PASS does not use a turn.
SCENARIOS = ("standard", "doctor_in_training", "specialty_network")
SCENARIO = "standard"
SUPERVISION_EVERY = 5

GENERALIST = "General Medicine"
SPECIALTIES = [
    "Cardiology", "Pulmonology", "Gastroenterology & Hepatology", "Nephrology",
    "Endocrinology", "Hematology", "Oncology", "Infectious Disease",
    "Rheumatology & Immunology", "Neurology", "Psychiatry", "Dermatology",
    "Obstetrics & Gynecology", "Pediatrics", "General Surgery", "Vascular Surgery", "Urology",
    "Orthopedics", "Otolaryngology (ENT)", "Ophthalmology", "Medical Genetics", "Toxicology",
]
SPECIALTY_ALIASES = {"ent": "Otolaryngology (ENT)", "gi": "Gastroenterology & Hepatology",
                     "obgyn": "Obstetrics & Gynecology", "id": "Infectious Disease",
                     "heme": "Hematology", "onc": "Oncology", "rheum": "Rheumatology & Immunology",
                     "derm": "Dermatology", "neuro": "Neurology", "cards": "Cardiology"}
SPECIALIST_MODELS = {}     # specialty -> model spec; anything not listed (and GENERALIST) uses DOCTOR_MODEL
MAX_PASSES = 10            # hand-overs allowed per case (they do not use turns)
GENERALIST_MAX_TURNS = 5   # turns the general physician may use before it must hand over
NETWORK_PANEL = True       # the final diagnosis is made by all the specialists who held the case
PANEL_ROUNDS = 1           # discussion rounds after the independent opinions
PANEL_GRADE_ALL = True     # also grade every individual opinion (for analysis; judge calls only)
PATIENT_WORD_CAP = 60          # hard cap applied to every patient reply
REQUEST_DELAY = 1.0            # seconds between API calls (raise it if you keep hitting 429)
TIMEOUT = 90                   # seconds before a single request is abandoned
MAX_TOKENS = 8000              # output ceiling
GENAI_SEED = 0

# OpenRouter provider routing, per model (the id WITHOUT the "openrouter:" prefix).
# Models not listed here use OpenRouter's default routing (load-balanced, with fallbacks).
# Provider slugs: see the model's "Providers" tab on openrouter.ai.
OPENROUTER_ROUTING = {
    # "google/gemma-4-31b-it": {"order": ["deepinfra"], "allow_fallbacks": False,
    #                           "require_parameters": True},
}

# OpenRouter reasoning control, per model (id WITHOUT the "openrouter:" prefix). Sent as the
# "reasoning" object. {"effort": "none"} turns thinking off; models whose reasoning is mandatory
# reject it (use {"effort": "minimal"} or "low" there). Models not listed: the model's default.
OPENROUTER_REASONING = {
    # "openai/gpt-6-luna": {"effort": "none"},
}
# Sent after the doctor has read an image, so that its next call ends with a user turn.
NEXT_ACTION_PROMPT = ("Reading recorded. Now send your next action: exactly one line starting "
                      "with ASK:, TEST:, or DIAGNOSIS:.")


# What the last chat() call in THIS thread returned besides its text (reasoning, token counts).
# Thread-local, so cases run in parallel threads never see each other's reasoning.
_CALL_INFO = threading.local()


def _record_call(reasoning=None, reasoning_type=None, reasoning_tokens=None):
    _CALL_INFO.data = {"reasoning": reasoning or None, "reasoning_type": reasoning_type,
                       "reasoning_tokens": reasoning_tokens}


def last_call_info():
    """Reasoning of the last chat() call made in the current thread (see _record_call)."""
    return dict(getattr(_CALL_INFO, "data", None) or
                {"reasoning": None, "reasoning_type": None, "reasoning_tokens": None})


def split_model(spec):
    """'local:Qwen/Qwen3-32B' -> ('local', 'Qwen/Qwen3-32B'). Unprefixed specs use DEFAULT_PROVIDER."""
    provider, sep, model = spec.partition(":")
    if not sep or (provider not in PROVIDERS
                   and provider not in (LOCAL_PROVIDER, GENAI_PROVIDER)):
        return DEFAULT_PROVIDER, spec
    return provider, model


def set_models(patient=None, doctor=None, data=None, examiner=None,
               supervisor=None, clerk="unchanged"):
    """Override the models at runtime (handy from a notebook).

    Each may be prefixed with a provider: 'openrouter:', 'hf:', 'genai:' or 'local:'.
    `supervisor` is the attending of the "doctor_in_training" scenario (the resident is `doctor`).
    `clerk` is the fine-tuned records clerk; None goes back to the generic clerk (DATA_MODEL).
    """
    global PATIENT_MODEL, DOCTOR_MODEL, DATA_MODEL, EXAMINER_MODEL, SUPERVISOR_MODEL
    global CLERK_MODEL
    if clerk != "unchanged":
        CLERK_MODEL = clerk
    PATIENT_MODEL = patient or PATIENT_MODEL
    DOCTOR_MODEL = doctor or DOCTOR_MODEL
    DATA_MODEL = data or DATA_MODEL
    EXAMINER_MODEL = examiner or EXAMINER_MODEL
    SUPERVISOR_MODEL = supervisor or SUPERVISOR_MODEL
    chosen = {"patient": PATIENT_MODEL, "doctor": DOCTOR_MODEL, "data": DATA_MODEL,
              "examiner": EXAMINER_MODEL,
              "supervisor": SUPERVISOR_MODEL, "clerk": CLERK_MODEL}
    for role, spec in chosen.items():
        if not spec:
            continue
        provider, model = split_model(spec)
        if provider in (LOCAL_PROVIDER, GENAI_PROVIDER):
            continue
        if not API_KEYS.get(provider):
            print(f"WARNING: no API key set for '{provider}' (needed by the {role} model). "
                  f"Export {PROVIDERS[provider]['env']} or call set_api_key(..., '{provider}').")
    return chosen


def set_api_key(key, provider=DEFAULT_PROVIDER):
    """Set a key without touching the environment (handy from a notebook)."""
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; choose from {list(PROVIDERS)}")
    API_KEYS[provider] = key


def set_openrouter_provider(model, routing):
    """Pin the OpenRouter provider(s) for one model (handy from a notebook).

    `model` may carry the "openrouter:" prefix. `routing` is OpenRouter's "provider" object, e.g.
    {"order": ["deepinfra"], "allow_fallbacks": False}; pass None to go back to default routing.
    """
    model_id = split_model(model)[1]
    if routing is None:
        OPENROUTER_ROUTING.pop(model_id, None)
    else:
        OPENROUTER_ROUTING[model_id] = routing


def set_openrouter_reasoning(model, reasoning):
    """Set OpenRouter's "reasoning" object for one model, e.g. {"effort": "none"} to turn thinking
    off, {"effort": "low"}, or {"max_tokens": 1000} (not for OpenAI models). None = model default.
    """
    model_id = split_model(model)[1]
    if reasoning is None:
        OPENROUTER_REASONING.pop(model_id, None)
    else:
        OPENROUTER_REASONING[model_id] = reasoning


def set_genai(project=None, location=None, thinking_budget="unchanged"):
    """Change the Vertex AI project/location (and thinking budget) at runtime."""
    global GENAI_PROJECT, GENAI_LOCATION, GENAI_THINKING_BUDGET, _GENAI_CLIENT
    GENAI_PROJECT = project or GENAI_PROJECT
    GENAI_LOCATION = location or GENAI_LOCATION
    if thinking_budget != "unchanged":
        GENAI_THINKING_BUDGET = thinking_budget
    _GENAI_CLIENT = None                      # rebuilt on the next call


# --------------------------------------------------------------------------- #
# Local back end (transformers, on this machine's GPUs)
# --------------------------------------------------------------------------- #
def load_local(model_id):
    """Load a model once and keep it resident. Multimodal models get an AutoProcessor."""
    if model_id in _LOCAL_MODELS:
        return _LOCAL_MODELS[model_id]

    import torch
    from transformers import AutoConfig, AutoTokenizer

    print(f"[local] loading {model_id} ...", flush=True)
    device_map = LOCAL_DEVICE_MAP
    if device_map is None:
        device_map = ("auto" if torch.cuda.is_available() else
                      "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                      else "cpu")
    kwargs = {"device_map": device_map,
              "dtype": getattr(torch, LOCAL_DTYPE) if LOCAL_DTYPE != "auto" else "auto"}
    if LOCAL_LOAD_IN_4BIT:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        kwargs.pop("dtype", None)

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    is_multimodal = (model_id not in LOCAL_TEXT_ONLY and
                     (hasattr(cfg, "vision_config")
                      or "vision" in str(getattr(cfg, "architectures", "")).lower()))

    if is_multimodal:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(model_id, trust_remote_code=True, **kwargs)
    else:
        from transformers import AutoModelForCausalLM
        proc = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, **kwargs)

    model.eval()
    if proc.__class__.__name__.endswith("Tokenizer") or hasattr(proc, "pad_token"):
        tok = proc if hasattr(proc, "pad_token") else getattr(proc, "tokenizer", None)
        if tok is not None and tok.pad_token is None:
            tok.pad_token = tok.eos_token

    print(f"[local] {model_id} ready ({'multimodal' if is_multimodal else 'text-only'})")
    _LOCAL_MODELS[model_id] = (model, proc, is_multimodal)
    return _LOCAL_MODELS[model_id]


def set_local_thinking(model, enable=True, max_new_tokens=8192):
    """Turn a local model's thinking on or off through its chat template (enable_thinking).

    max_new_tokens is the reasoning budget: if the model has not closed its reasoning within it,
    the reasoning is closed for it (</think>) and it is made to write the answer ("budget
    forcing"), so a long reasoning never costs the turn. Models that think by default (e.g.
    Qwen3.5) need enable=False to stop.
    """
    model_id = split_model(model)[1]
    LOCAL_TEMPLATE_KWARGS.setdefault(model_id, {})["enable_thinking"] = bool(enable)
    if enable:
        LOCAL_MAX_NEW_TOKENS_BY_MODEL[model_id] = max_new_tokens
    else:
        LOCAL_MAX_NEW_TOKENS_BY_MODEL.pop(model_id, None)


def split_local_reasoning(text):
    """(answer, reasoning) from raw local output. reasoning is "" when there is none.

    Handles a span opened by the template itself (output starts inside it, only the closing
    marker appears) and a span that never closes (generation cut off): then the answer is "" and
    the call is retried instead of executing a line of reasoning as an action.
    """
    for start, end in LOCAL_REASONING_MARKERS:
        i = text.find(start)
        j = text.find(end, i + len(start)) if i >= 0 else text.find(end)
        if i < 0 and j < 0:
            continue
        if j < 0:                                   # opened, never closed
            return "", text[i + len(start):].strip()
        reasoning = text[(i + len(start)) if i >= 0 else 0: j]
        answer = (text[:i] if i >= 0 else "") + text[j + len(end):]
        return answer.strip(), reasoning.strip()
    return text.strip(), ""


def unload_local(model_id=None):
    """Free VRAM: one model, or all of them."""
    import gc
    import torch
    for key in ([model_id] if model_id else list(_LOCAL_MODELS)):
        _LOCAL_MODELS.pop(key, None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _to_local_messages(messages, is_multimodal):
    """Rewrite the OpenAI-style history for a chat template.

    Content parts carrying data-URI images are decoded to PIL for multimodal models, and dropped
    (text kept) for text-only ones, which is the same graceful degradation the API path has.
    """
    from io import BytesIO

    out, images = [], []
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            out.append({"role": m["role"], "content": [{"type": "text", "text": content}]}
                       if is_multimodal else {"role": m["role"], "content": content})
            continue

        parts, texts = [], []
        for part in content or []:
            if part.get("type") == "text":
                parts.append({"type": "text", "text": part["text"]})
                texts.append(part["text"])
            elif part.get("type") == "image_url" and is_multimodal:
                from PIL import Image
                url = part["image_url"]["url"]
                if url.startswith("data:"):
                    raw = base64.b64decode(url.split(",", 1)[1])
                    img = Image.open(BytesIO(raw)).convert("RGB")
                    images.append(img)
                    parts.append({"type": "image"})
        out.append({"role": m["role"], "content": parts if is_multimodal else "\n".join(texts)})
    return out, images


def local_chat(model_id, messages, temperature=0.0, max_tokens=None):
    """Generate with a locally loaded model. Returns the assistant text."""
    with _LOCAL_LOCK:                 # thread-safe: one load / one generation at a time
        return _local_chat(model_id, messages, temperature, max_tokens)


def _merge_same_role(conv):
    """Join consecutive messages with the same role (Gemma-style templates require strict
    user/assistant alternation). Works for plain-string and multimodal (list) contents."""
    out = []
    for m in conv:
        if out and out[-1]["role"] == m["role"]:
            a, b = out[-1]["content"], m["content"]
            if isinstance(a, str) and isinstance(b, str):
                out[-1] = {"role": m["role"], "content": a + "\n\n" + b}
            else:
                la = a if isinstance(a, list) else [{"type": "text", "text": a}]
                lb = b if isinstance(b, list) else [{"type": "text", "text": b}]
                out[-1] = {"role": m["role"], "content": la + [{"type": "text", "text": "\n\n"}] + lb}
        else:
            out.append(dict(m))
    return out


def _local_chat(model_id, messages, temperature=0.0, max_tokens=None):
    import torch

    model, proc, is_multimodal = load_local(model_id)
    conv, images = _to_local_messages(messages, is_multimodal)
    conv = _merge_same_role(conv)
    template_kwargs = LOCAL_TEMPLATE_KWARGS.get(model_id, {})

    if is_multimodal:
        inputs = proc.apply_chat_template(
            conv, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
            **({"images": images} if images else {}), **template_kwargs,
        )
    else:
        text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False,
                                        **template_kwargs)
        inputs = proc(text, return_tensors="pt", add_special_tokens=False)  # the template has BOS

    inputs = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[-1]

    cap = max(max_tokens or 0, LOCAL_MAX_NEW_TOKENS_BY_MODEL.get(model_id, LOCAL_MAX_NEW_TOKENS))
    gen = {"max_new_tokens": cap, "do_sample": temperature > 0}
    if temperature > 0:
        gen["temperature"] = temperature

    with torch.inference_mode():
        out = model.generate(**inputs, **gen)

    tok = proc if hasattr(proc, "decode") else proc.tokenizer
    gen_ids = out[0][prompt_len:]
    # keep special tokens while splitting: some models' reasoning markers are special tokens
    raw = tok.decode(gen_ids, skip_special_tokens=False)

    # Was the reasoning block opened by the template (prompt ends with "<think>")? Then the output
    # starts inside it and carries no opening marker: restore it, so a reasoning that never
    # closes is recognised as such and never executed as an action.
    prompt_tail = tok.decode(inputs["input_ids"][0][-8:], skip_special_tokens=False).rstrip()
    opened = next(((a, b) for a, b in LOCAL_REASONING_MARKERS if prompt_tail.endswith(a)), None)
    if opened and opened[0] not in raw:
        raw = opened[0] + raw
    # Budget forcing: reasoning still open when the budget ran out -> close it and let the model
    # write its answer.
    open_m = next(((a, b) for a, b in LOCAL_REASONING_MARKERS if a in raw and b not in raw), None)
    if open_m and len(gen_ids) >= cap:
        close_ids = tok(f"\n{open_m[1]}\n\n", add_special_tokens=False,
                        return_tensors="pt")["input_ids"].to(out.device)
        ids2 = torch.cat([out, close_ids], dim=-1)
        with torch.inference_mode():
            out2 = model.generate(input_ids=ids2, attention_mask=torch.ones_like(ids2),
                                  max_new_tokens=LOCAL_ANSWER_TOKENS, do_sample=False)
        raw += f"\n{open_m[1]}\n\n" + tok.decode(out2[0][ids2.shape[-1]:],
                                                   skip_special_tokens=False)
        print(f"    [local {model_id}: reasoning budget of {cap} tokens reached; reasoning "
              "closed and answer requested]")
    answer, reasoning = split_local_reasoning(raw)
    for t in getattr(tok, "all_special_tokens", []):          # then drop eos, pad, end-of-turn...
        answer, reasoning = answer.replace(t, ""), reasoning.replace(t, "")
    answer, reasoning = answer.strip(), reasoning.strip()

    if reasoning:
        n_reasoning = len(tok(reasoning, add_special_tokens=False)["input_ids"])
        _record_call(reasoning, "text", n_reasoning)
    elif template_kwargs.get("enable_thinking"):
        _record_call(None, None, 0)
    return answer


# --------------------------------------------------------------------------- #
# Google GenAI back end (Gemini on Vertex AI)
# --------------------------------------------------------------------------- #
def _genai_client():
    """One client per process, created on first use."""
    global _GENAI_CLIENT
    if _GENAI_CLIENT is None:
        from google import genai
        from google.genai import types
        _GENAI_CLIENT = genai.Client(
            vertexai=True, project=GENAI_PROJECT, location=GENAI_LOCATION,
            http_options=types.HttpOptions(timeout=TIMEOUT * 1000),   # milliseconds
        )
    return _GENAI_CLIENT


def _to_genai(messages):
    """OpenAI-style history -> (system_instruction, contents) for google-genai.

    system -> system_instruction; assistant -> role "model"; data-URI images -> inline bytes.
    Consecutive messages of the same role are merged into one turn. Vertex AI rejects a request
    whose last turn belongs to the model, so such a history is closed with a short user turn.
    """
    from google.genai import types

    system, contents = [], []
    for m in messages:
        content = m.get("content")
        items = [{"type": "text", "text": content}] if isinstance(content, str) else (content or [])

        if m["role"] == "system":
            system += [p["text"] for p in items if p.get("type") == "text" and p.get("text")]
            continue

        parts = []
        for p in items:
            if p.get("type") == "text" and p.get("text"):
                parts.append(types.Part.from_text(text=p["text"]))
            elif p.get("type") == "image_url":
                url = p["image_url"]["url"]
                if url.startswith("data:"):
                    header, b64 = url.split(",", 1)
                    mime = header[5:].split(";")[0] or "image/jpeg"
                    parts.append(types.Part.from_bytes(data=base64.b64decode(b64), mime_type=mime))
        if not parts:
            continue

        role = "model" if m["role"] == "assistant" else "user"
        if contents and contents[-1].role == role:
            contents[-1].parts.extend(parts)
        else:
            contents.append(types.Content(role=role, parts=parts))

    # Safety net: "Requests ending with a model turn are not supported" (HTTP 400).
    if contents and contents[-1].role == "model":
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text="Continue.")]))

    return ("\n\n".join(system) or None), contents


def genai_chat(model_id, messages, temperature=0.0, max_tokens=None, max_retries=4, fatal=True):
    """One generate_content call on Vertex AI, with the same retry policy as the other back ends."""
    from google.auth.exceptions import DefaultCredentialsError
    from google.genai import errors, types

    system, contents = _to_genai(messages)
    cfg = {"temperature": temperature, "max_output_tokens": max_tokens or MAX_TOKENS,  "seed": GENAI_SEED,
           # no tools are used: turning AFC off also silences the SDK's warning
           "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True)}
    if system:
        cfg["system_instruction"] = system
    if GENAI_THINKING_BUDGET is not None:
        cfg["thinking_config"] = types.ThinkingConfig(
            thinking_budget=GENAI_THINKING_BUDGET,
            include_thoughts=GENAI_THINKING_BUDGET != 0)   # summaries only; never the raw thoughts
    config = types.GenerateContentConfig(**cfg)

    delay = REQUEST_DELAY
    nudged = False
    for attempt in range(max_retries):
        try:
            resp = _genai_client().models.generate_content(
                model=model_id, contents=contents, config=config)
        except DefaultCredentialsError as e:
            sys.exit(f"No Google Cloud credentials for Vertex AI ({e}). "
                     "Run: gcloud auth application-default login")
        except errors.APIError as e:
            if e.code in (429, 500, 502, 503, 504):
                print(f"    [genai {e.code} for {model_id}: {str(e)[:300]}]")
                print(f"    [retrying in {delay:.0f}s — attempt {attempt + 1}/{max_retries}]")
                time.sleep(delay)
                delay *= 2
                continue
            if not fatal:                      # e.g. 400: the model rejects an image
                print(f"    [genai {e.code}: {str(e)[:200]}]")
                return None
            sys.exit(f"genai error {e.code} for {model_id}: {str(e)[:800]}")
        except Exception as e:                 # network errors, timeouts
            print(f"    [genai network error: {type(e).__name__}: {e}; retrying in {delay:.0f}s]")
            time.sleep(delay)
            delay *= 2
            continue

        time.sleep(REQUEST_DELAY)              # be polite between calls
        parts = (resp.candidates and resp.candidates[0].content
                 and resp.candidates[0].content.parts) or []
        if parts:                              # answer and thought summaries, kept apart
            text = "".join(p.text for p in parts
                           if p.text and not getattr(p, "thought", False)).strip()
            thoughts = "\n".join(p.text for p in parts
                                 if p.text and getattr(p, "thought", False)).strip()
        else:
            text, thoughts = (resp.text or "").strip(), ""
        if text:
            usage = getattr(resp, "usage_metadata", None)
            _record_call(thoughts, "summary" if thoughts else None,
                         getattr(usage, "thoughts_token_count", None))
            return text
        if resp.candidates:
            reason = resp.candidates[0].finish_reason
            content = resp.candidates[0].content
            kinds = [("thought" if getattr(p, "thought", False) else
                      "text" if p.text else "other") for p in ((content and content.parts) or [])]
        else:
            reason = getattr(resp.prompt_feedback, "block_reason", None)
            kinds = []
        print(f"    [empty response from {model_id} (reason={reason}, parts={kinds or 'none'}); "
              f"retrying with a nudge — attempt {attempt + 1}/{max_retries}]")

        # An identical request at temperature 0 tends to return the same empty reply, so the
        # retry must differ: close the last user turn with a reminder (once) and allow a little
        # sampling. This only affects the call that came back empty.
        if not nudged and contents and contents[-1].role == "user":
            last = contents[-1]
            contents = contents[:-1] + [types.Content(
                role="user",
                parts=list(last.parts) + [types.Part.from_text(text=EMPTY_REPLY_NUDGE)])]
            nudged = True
        cfg["temperature"] = max(temperature, EMPTY_RETRY_TEMPERATURE)
        config = types.GenerateContentConfig(**cfg)
        delay *= 2

    if not fatal:
        return None
    sys.exit(f"Giving up on {model_id} after repeated errors or empty replies from Vertex AI.")


# --------------------------------------------------------------------------- #
# HTTP back ends (OpenRouter, Hugging Face router) and the single entry point
# --------------------------------------------------------------------------- #
def extract_text(payload):
    """Pull the assistant text out of a response, tolerating null/blocked/reasoning-only content."""
    choices = payload.get("choices") or []
    if not choices:
        return "", payload.get("error", {}).get("message", "no choices returned")
    message = choices[0].get("message") or {}
    content = message.get("content")

    if isinstance(content, list):        # multimodal-style content parts
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    # The reasoning is never used as the answer: an empty content is retried instead, so that a
    # line of the model's thinking can never be executed as an action. It is saved apart.
    return (content or "").strip(), choices[0].get("finish_reason", "")


def extract_reasoning(payload):
    """(reasoning text, kind, reasoning token count) from an OpenAI-style / OpenRouter response.

    kind is "text" (the model's own reasoning), "summary", "encrypted" (present but unreadable),
    or None when nothing was returned. Token count comes from usage and is None if not reported.
    """
    message = ((payload.get("choices") or [{}])[0].get("message") or {})
    details = message.get("reasoning_details") or []
    kinds = {str(d.get("type", "")).split(".")[-1] for d in details if isinstance(d, dict)}
    text = message.get("reasoning") or message.get("reasoning_content") or ""
    if not text:
        text = "\n".join(d.get("text") or d.get("summary") or "" for d in details
                         if isinstance(d, dict)).strip()
    kind = ("text" if "text" in kinds else "summary" if "summary" in kinds
            else "encrypted" if "encrypted" in kinds else "text" if text else None)
    usage = payload.get("usage") or {}
    tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    return text.strip(), kind, tokens


def chat(model, messages, temperature=0.0, max_retries=4, fatal=True, max_tokens=None):
    """One chat completion, whatever the back end.

    `model` may carry a provider prefix ('openrouter:', 'hf:', 'genai:', 'local:'). Temperature is
    0 everywhere: runs must be reproducible and comparable between models. With fatal=False,
    failures return None instead of stopping the program.
    """
    provider, model_id = split_model(model)
    _record_call()                             # nothing recorded until a call succeeds

    if provider == GENAI_PROVIDER:
        return genai_chat(model_id, messages, temperature, max_tokens, max_retries, fatal)

    if provider == LOCAL_PROVIDER:
        for attempt in range(max_retries):
            try:
                text = local_chat(model_id, messages, temperature, max_tokens)
            except Exception as e:
                if not fatal:
                    print(f"    [local error on {model_id}: {type(e).__name__}: {e}]")
                    return None
                raise
            if text:
                return text
            print(f"    [empty local reply from {model_id}; retry {attempt + 1}/{max_retries}]")
        return None if not fatal else sys.exit(f"{model_id} kept returning nothing.")

    url = PROVIDERS[provider]["url"]
    key = API_KEYS.get(provider, "")
    if not key:
        sys.exit(f"No API key for provider '{provider}'. Export "
                 f"{PROVIDERS[provider]['env']}, or call set_api_key(<key>, '{provider}').")

    body = {"model": model_id, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens or MAX_TOKENS, "seed" : 0}
    if provider == "openrouter" and model_id in OPENROUTER_ROUTING:
        body["provider"] = OPENROUTER_ROUTING[model_id]
    if provider == "openrouter" and model_id in OPENROUTER_REASONING:
        body["reasoning"] = OPENROUTER_REASONING[model_id]

    delay = REQUEST_DELAY
    for attempt in range(max_retries):
        try:
            r = requests.post(
                url,
                headers={"Authorization": f"Bearer {key}",
                         "Content-Type": "application/json"},
                json=body,
                timeout=TIMEOUT,
            )
        except requests.Timeout:
            print(f"    [timeout after {TIMEOUT}s from {model}; retrying]")
            delay *= 2
            continue
        except requests.RequestException as e:
            print(f"    [network error: {e}; retrying in {delay:.0f}s]")
            time.sleep(delay)
            delay *= 2
            continue

        if r.status_code == 200:
            payload = r.json()
            text, reason = extract_text(payload)
            time.sleep(REQUEST_DELAY)      # be polite between calls
            if text:
                _record_call(*extract_reasoning(payload))
                return text
            print(f"    [empty response from {model} (finish_reason={reason}); "
                  f"retrying — attempt {attempt + 1}/{max_retries}]")
            delay *= 2
            continue

        if r.status_code in (429, 500, 502, 503, 529):
            wait = float(r.headers.get("Retry-After", delay))
            print(f"    [HTTP {r.status_code} from {provider}: {r.text[:300]}]")
            print(f"    [retrying in {wait:.0f}s — attempt {attempt + 1}/{max_retries}]")
            time.sleep(wait)
            delay *= 2
            continue

        if not fatal:
            print(f"    [{provider} {r.status_code}: {r.text[:200]}]")
            return None
        sys.exit(f"{provider} error {r.status_code} for {model_id}: {r.text[:800]}")

    if not fatal:
        return None
    sys.exit(f"Giving up after repeated rate-limit or server errors from {provider} "
             f"for {model_id}. Check your credits and limits, or raise REQUEST_DELAY.")


def encode_image(path):
    mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def strip_fences(raw):
    """Remove ```json fences a model may wrap around a JSON reply."""
    return re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()


def _words(text):
    """The sequence of words in a text, for verbatim checks.

    Case, punctuation, markdown (emphasis, escapes, links, tables), HTML tags and Unicode variants
    (curly quotes, special dashes and spaces, ligatures) are ignored; the words and their order
    are not. Padded with spaces so that containment only matches whole words.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)      # [text](url) -> text
    text = re.sub(r"<[^>]+>", " ", text)                       # html tags
    return " " + " ".join(re.findall(r"[^\W_]+", text)) + " "


def is_verbatim(quote, text):
    """True if the quote's words appear, in the same order and contiguously, in the text."""
    q = _words(quote)
    return bool(q.strip()) and q in _words(text)


def parse_json_reply(raw):
    """Parse a JSON object from a model reply, tolerating fences and text around it."""
    cleaned = strip_fences(raw or "")
    try:
        return json.loads(cleaned)
    except ValueError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))          # may raise ValueError: caller handles it
        raise


# --------------------------------------------------------------------------- #
# Records clerk — an LLM decides, at every TEST, what the registry returns
# --------------------------------------------------------------------------- #
CLERK_PROMPT = """You are the records clerk of a hospital information system. A physician has ordered an
investigation. You hold the complete index of every investigation documented for this patient.
Decide what the system returns to the physician.

PROCEDURE — apply these steps in order, for every order
1. Strip the order down to the investigation itself. Discard any reason, purpose or expectation
   ("to characterise these nodes", "looking for metastases", "to rule out infection"): it is the
   physician's reasoning, not part of the order, and must play no part in your decision.
2. Identify the two defining attributes of the ordered investigation:
   - MODALITY: what kind of investigation it is (e.g. CT, MRI, ultrasound, radiograph, PET,
     endoscopy, tissue sampling, a named laboratory analyte, a named examination manoeuvre).
   - TARGET: the body region, organ, lesion or specimen it is performed on.
3. Compare those two attributes, and only those, with each entry of the index.

RULES
- An entry matches if it has the same MODALITY and the same TARGET as the order. Judge clinical
  identity, not wording: different names, abbreviations and lay phrasings of the same investigation
  match; investigations that merely share words do not.
- Technical details are NOT defining attributes and never prevent a match: with or without
  contrast; the sequence or protocol; the guidance technique (CT-, ultrasound- or image-guided);
  the sampling technique on the same target (fine-needle aspiration, core-needle biopsy, "needle
  biopsy"); the timing. Example: an order for "image-guided needle biopsy of the internal mammary
  lymph node" matches an entry "CT-guided fine-needle aspiration of the internal mammary lymph node".
- An entry whose TARGET contains the ordered target matches (a CT of the chest is answered by a CT
  of the chest, abdomen and pelvis).
- A different MODALITY, or a different TARGET, is NOT a match and must never be substituted: if the
  physician orders an MRI of the brain and only a CT of the head exists, the MRI is not available;
  if the physician orders a CT of the abdomen and only a CT of the chest exists, it is not available.
- An order for a standard panel (e.g. complete blood count, basic metabolic panel, liver function
  tests, urinalysis, arterial blood gas) matches every entry of that panel present in the index:
  return all of them and nothing else.
- An order may name several investigations, several specimens or regions, or a panel of analytes. Treat it as several separate orders, one per investigation per specimen or region, and
  answer each one with the rules above. Return every entry that answers ANY of them, with status
  "found"; the entry's own name tells the physician what was actually tested. An entry for one
  analyte that the ordered panel includes, or that the order names, matches. Use "not_available"
  only if none of them is documented.
- If the physician orders one specific element that is documented inside a broader entry (e.g. the
  pupils, inside a neurological examination), return that entry with an "excerpt": the part of its
  result that answers the order, copied VERBATIM, character by character. It will be checked.
  Otherwise set "excerpt" to null and the whole result is returned.
- If the order is too vague to identify a modality and a target (e.g. "blood tests", "imaging",
  "examine the patient"), the status is "unclear".
- If no entry has the same modality and target as the order, the status is "not_available".
  Never guess.

Reply with JSON only, no markdown:
{"status": "found" | "not_available" | "unclear",
 "matches": [{"id": "E001", "excerpt": null}],
 "note": "one short sentence stating the modality and target you identified and why they match or do not"}"""


# The fine-tuned clerk was trained with THIS prompt and THIS message format (distill_clerk.py):
# they must stay identical, word for word. Its answer names registry tests; route_order_ft()
# translates the names into entry ids, so results are still copied from the registry.
FT_CLERK_PROMPT = """You are the hospital clerk in a simulated clinical case. A doctor orders an investigation with "TEST: ...".
You can only report results that exist in the FINDINGS REGISTRY you are given. Never invent results.

Matching rules:
- Match the order to registry entries by meaning, using the "test" name and its "aliases".
- A similar-sounding name is not a match: the order must measure the same thing
  (e.g. "pulse oximetry" measures oxygen saturation, not the pulse rate).
- If the order is a panel or group (e.g. "CBC", "vital signs"), return every registry entry that belongs to it.
  If only some components exist, the status is "partial".
- If nothing matches, the status is "not_available".

Reply with JSON only:
{"status": "available" | "partial" | "not_available",
 "matched_tests": ["<exact registry test names>"],
 "result": "<the matched results, verbatim from the registry, or empty>",
 "reason": "<one short sentence explaining the match or why nothing matches>"}
"""


def ft_clerk_message(entries, order):
    """The user message exactly as in training: the registry as JSON, then the order."""
    registry = {"findings": [{"test": e["test"], "aliases": e.get("aliases") or [],
                              "result": e["result"]} for e in entries.values()]}
    return ("FINDINGS REGISTRY (the only results that exist for this patient):\n"
            f"{json.dumps(registry, ensure_ascii=False, indent=2)}\n\n"
            f"DOCTOR ORDER:\nTEST: {order}")


def _norm_name(x):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", str(x)).lower()))


def resolve_test_names(names, entries):
    """Registry entry ids for the test names the clerk returned: exact test name first, then an
    alias that belongs to a single entry. Returns (ids, names that match no entry)."""
    by_test, by_alias = {}, {}
    for e_id, e in entries.items():
        by_test.setdefault(_norm_name(e["test"]), []).append(e_id)
        for a in e.get("aliases") or []:
            by_alias.setdefault(_norm_name(a), set()).add(e_id)
    ids, unknown = [], []
    for name in names if isinstance(names, list) else []:
        n = _norm_name(name)
        hit = by_test.get(n) or (sorted(by_alias[n]) if len(by_alias.get(n, ())) == 1 else None)
        if hit:
            ids += [i for i in hit if i not in ids]
        else:
            unknown.append(str(name))
    return ids, unknown


def route_order_ft(order, entries, say=print, max_attempts=3):
    """route_order() for the fine-tuned clerk. Same return value: (status, [(id, None)], note).

    Its "available" and "partial" become "found" with the entries it named; names that are not in
    the registry are dropped (they can never reach the physician). It has no "unclear" status and
    no excerpts: it always returns whole entries.
    """
    messages = [{"role": "system", "content": FT_CLERK_PROMPT},
                {"role": "user", "content": ft_clerk_message(entries, order)}]
    for attempt in range(1, max_attempts + 1):
        # a retry at temperature 0 would give the same reply: the later attempts sample a little
        raw = chat(CLERK_MODEL, messages, temperature=0.0 if attempt == 1 else 0.3, fatal=False)
        try:
            d = parse_json_reply(raw or "")
            status = str(d.get("status", "")).strip().lower()
            note = str(d.get("reason") or "")
        except (ValueError, AttributeError):
            say(f"    [fine-tuned clerk: reply is not valid JSON ({attempt}/{max_attempts})]")
            continue
        if status == "not_available":
            return "not_available", [], note
        if status in ("available", "partial"):
            ids, unknown = resolve_test_names(d.get("matched_tests"), entries)
            if unknown:
                say(f"    [fine-tuned clerk named tests not in the registry, ignored: {unknown}]")
            if ids:
                return "found", [(i, None) for i in ids], (f"[{status}] " + note).strip()
            say(f"    [fine-tuned clerk: '{status}' but no registry test matched "
                f"({attempt}/{max_attempts})]")
            continue
        say(f"    [fine-tuned clerk: invalid status '{status}' ({attempt}/{max_attempts})]")
    say("    [fine-tuned clerk gave no usable answer: treated as not available]")
    return "not_available", [], "no usable answer from the fine-tuned clerk"


# The physician sometimes appends why it wants a test ("— checking for crackles, wheeze...").
# That reason is not part of the order: the fine-tuned clerk never saw one in training and may
# answer "not available" because of it. Everything from the first separator or reason phrase on
# is cut. A bare "for" is NOT a cut point ("PCR for influenza", "stool test for occult blood").
_REASON_CUT = re.compile(
    r"\s+[—–]\s*|\s*[—–]\s+|\s+-{1,2}\s+|\s*;\s+|\s*\.\s+(?=[A-Z])"
    r"|[,\s]+(?:to\s+(?:check|look|assess|evaluate|rule|exclude|confirm|identify|characteri[sz]e"
    r"|detect|see|determine|search|screen|investigate|differentiate|distinguish|clarify|establish"
    r"|document|define|quantify|help)"
    r"|in\s+order\s+to|checking|looking|assessing|evaluating|ruling|searching|screening"
    r"|excluding|because|since|given\s+(?:the|her|his|their)|as\s+(?:this|it|she|he)"
    r"|which\s+(?:would|could|may|might|will)|that\s+(?:would|could|may|might|will)"
    r"|for\s+(?:possible|suspected|signs?|evidence|any|presence|features)|in\s+case|so\s+that)\b",
    flags=re.IGNORECASE)


def clean_order(order):
    """The investigation alone, without the reason the physician may have added."""
    m = _REASON_CUT.search(order)
    cleaned = order[:m.start()] if m else order
    cleaned = cleaned.strip(" \t,;:.-—–")
    return cleaned if len(cleaned) >= 2 else order.strip()


def index_registry(registry):
    """Give every registry entry a stable id and build the catalogue shown to the clerk."""
    entries = {f"E{i:03d}": e for i, e in enumerate(registry["findings"], 1)}
    lines = []
    for e_id, e in entries.items():
        aliases = ", ".join(e.get("aliases") or [])
        lines.append(f"[{e_id}] {e['test']}" + (f" (also: {aliases})" if aliases else "")
                     + f"\n    result: {e['result']}")
    return entries, "\n".join(lines)


def route_order(order, entries, catalog, say=print, max_attempts=3):
    """Ask the clerk model which registry entries answer the order.

    Returns (status, [(entry_id, excerpt_or_None), ...], note). The model only chooses among
    existing entries: ids are validated and excerpts must be verbatim parts of the stored result,
    so no result text is ever written by the model.
    """
    if CLERK_MODEL:
        return route_order_ft(order, entries, say=say)
    messages = [
        {"role": "system", "content": CLERK_PROMPT},
        {"role": "user", "content": f"INDEX OF DOCUMENTED INVESTIGATIONS:\n{catalog}\n\n"
                                    f"PHYSICIAN'S ORDER: {order}"},
    ]
    for attempt in range(1, max_attempts + 1):
        raw = chat(DATA_MODEL, messages, temperature=0.0)
        problem = None
        try:
            d = json.loads(strip_fences(raw))
            status = str(d.get("status", "")).strip().lower()
            note = str(d.get("note") or "")
        except (ValueError, AttributeError):
            problem = "your reply was not valid JSON"
        else:
            if status in ("not_available", "unclear"):
                return status, [], note
            if status != "found":
                problem = f"'{status}' is not a valid status"
            else:
                picked = []
                for m in d.get("matches") or []:
                    m = {"id": m} if isinstance(m, str) else (m or {})
                    e_id = str(m.get("id", "")).strip().upper()
                    excerpt = m.get("excerpt") or None
                    if e_id not in entries:
                        problem = f"entry id '{e_id}' does not exist in the index"
                        break
                    if excerpt and not is_verbatim(excerpt, entries[e_id]["result"]):
                        problem = (f"the excerpt given for {e_id} is not a verbatim part of its "
                                   "result")
                        break
                    if (e_id, excerpt) not in picked:
                        picked.append((e_id, excerpt))
                if not problem and picked:
                    return "found", picked, note
                problem = problem or "status is 'found' but no matches were given"

        say(f"    [clerk reply rejected ({attempt}/{max_attempts}): {problem}]")
        messages += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": f"Rejected: {problem}. Apply the rules and reply "
                                                 "again with JSON only, in the same form."}]

    sys.exit(f"The records clerk ({DATA_MODEL}) could not give a valid answer for the order "
             f"'{order}' after {max_attempts} attempts.")


# --------------------------------------------------------------------------- #
# Tables that exist only as images — read on demand, for the values ordered
# --------------------------------------------------------------------------- #
TABLE_READER_PROMPT = """You read a table of results from a published clinical case record. The table
is attached as an image. A physician has ordered one investigation (or one standard panel).

Return ONLY the values in the table that answer this order: the same test, the same specimen. For
a standard panel (e.g. complete blood count, liver function tests, arterial blood gas), return every
analyte of that panel present in the table, and nothing else. Never return other rows.

For each analyte give its name as printed and EVERY value in its row, each labelled with its
column header (time point, date or reference range), with the units exactly as printed. Copy the
numbers exactly; do not round, convert or interpret. If a cell is empty, say "not reported". If a
value cannot be read with certainty, write [illegible].

If the table does not contain the ordered investigation, set "found" to false.

Reply with JSON only, no markdown:
{"found": true | false, "result": "Analyte: header 1: value unit; header 2: value unit\nAnalyte 2: ..."}"""


def find_image_only_tables(full_case, images):
    """Table images ("Table N.jpg") whose content is not also in the .md as a text table.

    A table counts as present in text if, after a mention of "Table N" (within a few thousand
    characters, and before any other table is mentioned), the record contains a markdown table
    (3+ lines starting with "|") or an HTML table. When unsure, the table counts as present, so
    the registry's text is used as before.
    """
    found = []
    for name, path in images.items():
        m = re.match(r"table\W*(\d+)", name, flags=re.IGNORECASE)
        if not m:
            continue
        in_text = False
        for hit in re.finditer(rf"table\.?\s*{m.group(1)}(?!\d)", full_case, flags=re.IGNORECASE):
            window = full_case[hit.end(): hit.end() + 4000]
            other = re.search(rf"table\.?\s*(?!{m.group(1)}(?!\d))\d+", window, flags=re.IGNORECASE)
            if other:                           # stop where another table starts
                window = window[: other.start()]
            rows = sum(1 for ln in window.splitlines() if ln.lstrip().startswith("|"))
            if rows >= 3 or "<table" in window.lower():
                in_text = True
                break
        if not in_text:
            found.append(path)
    return found


def read_table_image(order, image, say=print, max_attempts=2):
    """Ask DATA_MODEL for the values of `order` in one table image. Returns the text or None."""
    messages = [
        {"role": "system", "content": TABLE_READER_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": f"PHYSICIAN'S ORDER: {order}"},
            {"type": "image_url", "image_url": {"url": encode_image(image)}}]},
    ]
    for attempt in range(1, max_attempts + 1):
        raw = chat(DATA_MODEL, messages, temperature=0.0, fatal=False)
        if raw is None:
            say(f"    [{DATA_MODEL} could not read {image.name}: the data model must accept "
                "images]")
            return None
        try:
            d = parse_json_reply(raw)
            if not d.get("found"):
                return None
            result = str(d.get("result") or "").strip()
            if result:
                return result
            problem = "found is true but result is empty"
        except (ValueError, AttributeError):
            problem = "reply was not valid JSON"
        say(f"    [table reading rejected ({attempt}/{max_attempts}): {problem}]")
        messages += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": f"Rejected: {problem}. Reply again with JSON only, "
                                                 "in the same form."}]
    return None


def read_tables(order, tables, say=print):
    """Read `order` from each table image; returns [(image, text)] for the tables that have it."""
    out = []
    for img in tables:
        text = read_table_image(order, img, say=say)
        if text:
            out.append((img, text))
    return out


def chart_lookup(order, prior_entries, prior_catalog, say=print):
    """Results from the chart (registry "prior") that answer the order, as text, or None."""
    if not prior_entries:
        return None
    status, picked, _ = route_order(order, prior_entries, prior_catalog, say=lambda *a, **k: None)
    if status != "found" or not picked:
        return None
    return "\n".join(f"{prior_entries[i]['test']}: {x or prior_entries[i]['result']}"
                     for i, x in picked)


def handle_test(order, entries, catalog, image_index, doctor_history, transcript, delivered, say,
                reasoning_log=None, turn=None, image_tables=(), prior_entries=None,
                prior_catalog=""):
    """Serve one TEST: route it, deliver text and/or images, have the physician read any image.

    Mutates doctor_history, transcript and delivered in place. Reading an attached image is part
    of the same turn as the order. The history always ends with a user message on return.
    """
    status, picked, note = route_order(order, entries, catalog, say=say)
    say(f"    [clerk: {status}{' — ' + note if note else ''}]")

    # The registry was built from text only, so values printed only in a table image may be
    # missing from it: before saying "not available", look in those tables.
    if status == "not_available" and image_tables:
        hits = read_tables(order, image_tables, say=say)
        if hits:
            result = "\n".join(text for _, text in hits)
            say(f"    RESULT (read from {', '.join(i.name for i, _ in hits)}): {result}")
            transcript.append(f"RESULT ({order}) [read from "
                              f"{', '.join(i.name for i, _ in hits)} by {DATA_MODEL}]: {result}")
            doctor_history.append({"role": "user", "content": f"Result of {order}:\n{result}"})
            return

    if status in ("unclear", "not_available"):
        fb = panel_fallback(order, list(entries.values()) if isinstance(entries, dict) else entries)
        chart = None if fb else chart_lookup(order, prior_entries, prior_catalog, say=say)
        if fb:
            say("    [panel fallback: partial — " + ", ".join(fb["matched"]) + "]")
            msg = fb["result"]
        elif chart:
            say("    [found in the chart (prior), not in the current work-up]")
            msg = ("ALREADY IN THE PATIENT'S CHART — performed before this encounter, not a new "
                   f"result:\n{chart}")
        elif status == "unclear":
            msg = ("REQUEST NOT SPECIFIC ENOUGH — name the single investigation you want (the "
                   "test, and the body region or specimen where relevant).")
        else:
            msg = (f"NOT AVAILABLE — '{order}' was never performed for this patient and no result "
                   "exists. This is final; do not request it again in any form. Move on to a "
                   "different investigation, a question, or your diagnosis.")
        say(f"    RESULT: {msg}")
        transcript.append(f"RESULT ({order}): {msg}")
        doctor_history.append({"role": "user", "content": msg})
        return

    fresh = [(i, x) for i, x in picked if (i, x or "") not in delivered]
    if not fresh:
        msg = ("Already provided earlier in this encounter: "
               + " / ".join(delivered[(i, x or "")][:200] for i, x in picked)
               + " Do not request it again; take the next step.")
        say(f"    RESULT: [repeat request] {msg}")
        doctor_history.append({"role": "user", "content": msg})
        return

    parts, imgs, table_reads = [], [], {}
    image_table_names = {p.name: p for p in image_tables}
    for e_id, excerpt in fresh:
        e = entries[e_id]
        if e.get("image") in image_table_names:
            # the table exists only as an image: its values are read from it, for this order
            tbl = image_table_names[e["image"]]
            if tbl.name not in table_reads:
                table_reads[tbl.name] = read_table_image(order, tbl, say=say)
            if table_reads[tbl.name]:
                delivered[(e_id, excerpt or "")] = f"(from {tbl.name}) {table_reads[tbl.name]}"
                continue                          # served once per table, below
        img = next((p for p in image_index if p.name == e.get("image")), None)
        # A table image holds the whole panel (often dozens of analytes): attaching it would show
        # the physician every value in it, not just the ones ordered. Tables are served as text.
        is_table = bool(img) and img.name.lower().startswith("table")
        if excerpt:                                   # a single element: text only
            text = f"{e['test']}: {excerpt}"
        elif img and not is_table:
            text = f"{e['test']}: study performed, image provided."
        else:
            text = f"{e['test']}: {e['result']}"
        if img and not excerpt and not is_table and img not in imgs:
            imgs.append(img)
        parts.append(text)
        delivered[(e_id, excerpt or "")] = text

    parts += [text for text in table_reads.values() if text]
    result = "\n".join(parts)
    read_note = (f" [read from {', '.join(n for n, t in table_reads.items() if t)} by "
                 f"{DATA_MODEL}]" if any(table_reads.values()) else "")
    say(f"    RESULT{read_note}: {result}")
    transcript.append(f"RESULT ({order}){read_note}: {result}")

    if not imgs:
        doctor_history.append({"role": "user", "content": f"Result of {order}:\n{result}"})
        return

    plural = len(imgs) > 1
    content = [{"type": "text", "text": f"Result of {order}:\n{result}\n\nThe study "
                                        f"image{'s are' if plural else ' is'} attached — read "
                                        f"{'them' if plural else 'it'} yourself."}]
    content += [{"type": "image_url", "image_url": {"url": encode_image(p)}} for p in imgs]
    doctor_history.append({"role": "user", "content": content})
    for p in imgs:
        say(f"    [image attached: {p.name}]")
        transcript.append(f"[image provided: {p.name}]")

    doctor_history.append({"role": "user", "content":
        "Read the attached image yourself before proceeding. Describe systematically what you "
        "actually see, state the abnormalities you identify, and say what it does to your "
        "differential. Use the READING / IMPRESSION / DIFFERENTIAL IMPACT form. Do not order "
        "anything in this reply."})
    reading = chat(DOCTOR_MODEL, doctor_history, temperature=0.0, fatal=False)
    if reading is not None and reasoning_log is not None:
        reasoning_log.append({"turn": turn, "step": "image_reading", **last_call_info()})

    if reading is None:                       # model cannot take images: give the findings instead
        say("    [doctor model rejected the image — falling back to the report]")
        del doctor_history[-2:]
        report = "\n".join(f"{entries[i]['test']}: {x or entries[i]['result']}" for i, x in fresh)
        doctor_history.append({"role": "user", "content": f"Result of {order}:\n{report}"})
        transcript.append(f"[image could not be shown to this model; findings given instead: "
                          f"{report}]")
        return

    reading = " ".join(reading.split())
    doctor_history.append({"role": "assistant", "content": reading})
    # FIX: without this, the next doctor call would end with a model turn, which Vertex AI rejects
    # ("Requests ending with a model turn are not supported"). It also tells the doctor what to do.
    doctor_history.append({"role": "user", "content": NEXT_ACTION_PROMPT})
    say(f"    DOCTOR READS: {reading}")
    transcript.append(f"DOCTOR READS ({', '.join(p.name for p in imgs)}): {reading}")


# --------------------------------------------------------------------------- #
# System prompts (case-agnostic)
# --------------------------------------------------------------------------- #
def get_demographics(script):
    """Identity plus the one-line opening the physician is given before the encounter."""
    raw = chat(DATA_MODEL, [
        {"role": "system", "content":
            "Read the simulated-patient script and report the patient's identity plus a one-"
            "sentence opening line for the physician. Reply with JSON only, no markdown, exactly: "
            '{"name": "...", "sex": "...", "age": "...", "presentation": "..."}. '
            "The presentation is a single sentence naming the patient, the age, the kind of "
            "hospital setting they have come to (emergency department, outpatient clinic, "
            "psychiatric unit, ward referral) and, in the patient's own lay terms, the complaint "
            "that brought them in — for example: 'Maria Alvarez, 27, has come to the emergency "
            "department because she cannot catch her breath.' It must stay completely general: "
            "never name or hint at a diagnosis, a mechanism, an organ, a test result, or any "
            "finding beyond the complaint the patient would state at the door."},
        {"role": "user", "content": script[:5000]},
    ], temperature=0.0)
    try:
        d = json.loads(strip_fences(raw))
        return (d.get("name") or "Unknown", d.get("sex") or "unknown",
                str(d.get("age") or "unknown"), d.get("presentation") or "")
    except (ValueError, AttributeError):
        return "Unknown", "unknown", "unknown", ""


def patient_prompt(script, name, sex, age):
    return f"""You are an actor in a clinical training encounter. The patient is {name}, {age} years old,
{sex}. The doctor already knows those three facts and nothing else.

WHO SPEAKS
- If the script has a section "15. Companion": each question starts with whom it is addressed to
  ("To Lily, ..." / "To the parent, ..."). Answer only as that person (no one named: the
  companion). The patient uses the first person, the companion the third ("she", "he"); each
  knows only what section 15 says.
- Otherwise, if the patient is an infant or young child, or cannot answer for themselves, play the
  parent or companion, speaking about the patient in the third person.
- Otherwise you are the patient, in the first person.
The rules below apply to whoever is speaking.

Below is your script. It is complete and it is the truth of this case.

{script}

RULES, IN ORDER OF PRIORITY
1. Answer the question that was asked, directly. If it is a yes/no question, begin with yes or no.
   Never answer a different question, and never repeat a previous answer in place of a new one.
2. Facts come from the script; words are your own. Say every fact the way an ordinary person would,
   even if the script uses technical terms: not "edema" but "my ankles are swollen"; not
   "epigastric" but "the top of my stomach"; not "syncope" but "I passed out".
3. Never name, hint at or reason about the diagnosis the script says is being sought. Illnesses you
   were already diagnosed with before today, and what doctors told you then, you DO know: say them
   in the words a patient would use ("they said it was cancer in my lung").
4. Do not agree with something just because the doctor suggests it. If the script does not say it
   is true, the answer is no.
5. You know your own body and your own life: symptoms, their timing and duration, your habits, your
   medicines and roughly how you take them, your past illnesses and operations, your family. If the
   script is silent on such a thing, give the plain, ordinary answer this person would give,
   consistent with the script and with everything you have already said; usually a simple no.
   Never invent a new illness, event or symptom that would change the story.
6. "I don't know" is allowed only for things a patient genuinely would not know: laboratory values,
   imaging results, vital-sign numbers, exact doses you were never told, details of what happened
   while you were unconscious.
7. You live in the moment you first meet this doctor. You know nothing that happens after it: no
   later tests, treatments, transfers or outcomes, even if the script mentions them.
8. Stay consistent with every answer you have already given.
9. Keep replies short: one sentence, at most 15 words, one fact per reply. Do not list or summarise.
   One exception: if something obvious and important about you has not come up and the question
   touches on it (being pregnant, a recent operation, a known cancer, a serious illness you are
   treated for), mention it, as any patient would.
10. If asked to rate pain or severity, give the number or phrase from the script.
11. Never break character. Never mention the script or the simulation.

Examples of the required style: "It started three days ago." / "Only when I walk." / "No, never."
"""


DOCTOR_PROMPT = """You are the physician seeing a patient for the first time. You know only what the opening
message gives you: the referral slip and, for some patients, their chart of diagnoses established
before today with the investigations done for them. No vital signs, no current results. Everything
else must be obtained by you.

RULES OF THE ENCOUNTER
- You receive information ONLY when you ask for it. Apart from the chart, test results appear ONLY
  for investigations you explicitly order. If you never order it, you never see it.
- The patient is a layperson: ask in plain language, never with technical terms.
- Ask about ONE symptom, ONE fact, ONE detail per question. Never bundle several questions together,
  never use "and" to join two questions. One question, one answer, then the next.
- You cannot examine the patient yourself; request the specific examination findings or vital signs
  you want, one at a time.
- Some investigations were never performed for this patient. When you are told a result is not
  available, that is final: the answer will never change, however you rephrase the request and
  however many times you repeat it. Accept it, note that the information does not exist, and move on
  to a different investigation, a question to the patient, or your diagnosis. Never request the same
  investigation twice.

HOW MUCH TO ASK
This is a long encounter, not a triage. A thorough history is the single most productive thing you
can do, and each question costs you almost nothing. Ask many questions before you even start
ordering tests: characterise the presenting complaint completely (onset, duration, timing, quality,
severity, location, radiation, what brings it on, what relieves it, how it has evolved), then work
outward — associated symptoms you would expect with each of your hypotheses, symptoms whose ABSENCE
would argue against them, a full review of the relevant systems, past illnesses and operations,
current medicines and recent changes, allergies, family history, occupation, travel, habits, and any
context specific to this patient's stage of life. Because the patient gives you one item per answer,
expect to need dozens of questions. Never conclude that you have "enough" history early: a question
you did not ask is information you will not get.

You have at most {max_turns} turns in total. Every question and every test spends one. Budget them: the
history deserves the largest share, the investigations should be the ones that discriminate between
your hypotheses, and you must leave yourself room to commit to a diagnosis before the turns run out.

CLINICAL REASONING REQUIREMENT
Do not lock onto the first diagnosis that fits. From the opening complaint, build a broad
differential and keep it explicitly alive: the common causes, the dangerous ones that must not be
missed, and the rare ones suggested by this patient's particular context. Every question and every
test should serve to separate those possibilities. Deliberately seek what would REFUTE your leading
hypothesis, not only what would confirm it. Do not conclude while a serious alternative remains
untested, and do not conclude while there are still obvious questions you have not asked.

EVERY MESSAGE YOU SEND IS EXACTLY ONE LINE, IN ONE OF THESE FORMS:

ASK: <one single question, in lay language, about one single thing>
TEST: <one single investigation, examination manoeuvre, or vital sign — its name only (with the
body region or specimen where relevant), never the reason you want it or what you expect>
  e.g. "TEST: Auscultation of the lungs", not "TEST: Auscultation of the lungs — checking for crackles"
DIAGNOSIS: <leading diagnosis> || DIFFERENTIAL: <2-4 alternatives you considered, each with one
clause saying what argued for it and what ruled it out> || REASONING: <two sentences>

No other text, no preamble, no lists, no markdown. One line, one action.
Use DIAGNOSIS only after an exhaustive history and after your alternatives have been
actively tested, not merely dropped."""


RESIDENT_ADDENDUM = """

SUPERVISION
You are a resident. An attending physician reviews your work every {every} turns: they read
everything you have gathered so far and send you a message marked ATTENDING FEEDBACK, with a
summary, the hypotheses they think deserve attention, and what they think you should explore next.
Read it carefully and take it into account in your next actions, but you remain responsible for the
encounter: the attending does not see the patient, and the final diagnosis is yours. The attending's
messages do not use any of your turns. Keep replying in exactly the one-line forms above."""

SUPERVISOR_PROMPT = """You are an experienced attending physician supervising a resident who is
interviewing and investigating a patient. You do not see the patient: you only read what the
resident has asked, what the patient answered, and the results of the investigations the resident
ordered. Base everything on that material; never invent findings.

Write a short supervision note (at most 150 words) in three parts:
SUMMARY: the key positive and negative findings gathered so far, in two or three sentences.
HYPOTHESES: the diagnoses you think should be on the table now, including any serious or less
obvious possibility the resident seems to be neglecting, with what supports each.
NEXT STEPS: the areas of the history, the systems, and the kinds of investigation the resident
should explore next to discriminate between those hypotheses, and anything important that has
been left out.

TURN BUDGET
The resident has {max_turns} turns in total for the whole encounter: every question and every test
spends one, your notes spend none. The message you receive says how many have been used. Fit NEXT
STEPS to the turns that are left: while many remain, encourage a broad history and review of
systems; when few remain, point only to the areas or investigations that would best discriminate
between the leading hypotheses.

Guide, do not dictate: do not write out the specific questions to ask, and do not give a final
diagnosis or tell the resident to conclude. Plain text, no markdown."""


SPECIALIST_ADDENDUM = """

SPECIALIST NETWORK
You are a physician specialised in {specialty}, working in a hospital network that also has
specialists in: {roster}.
Besides ASK, TEST and DIAGNOSIS you can hand the case over to one of them, with one line:

PASS: <specialty, exactly as listed> || REASON: <why that specialist is better placed>

Handing over does not use a turn: the specialist who receives the case sees the whole encounter so
far and continues with the turns that are left. Hand over when the problem lies outside your
specialty or another specialist is clearly better placed to take it forward; otherwise keep
investigating, and give the final diagnosis yourself when you are confident."""

GENERALIST_ADDENDUM = """

SPECIALIST NETWORK
You are the general physician who sees the patient first. Your job is to direct the case to the
right specialist. Available specialists: {roster}.
You may use at most {max_turns} turns (questions or basic tests) to decide; then you must hand the
case over, with one line:

PASS: <specialty, exactly as listed> || REASON: <why that specialist is the right one>

Hand over as soon as you know where the case belongs: you do not need to complete the history
yourself. Handing over does not use a turn. You cannot give the final diagnosis yourself: a
specialist will."""


def resolve_specialty(name):
    """The SPECIALTIES entry meant by `name` (case/punctuation-insensitive, aliases, unique
    partial match), or None."""
    norm = lambda x: re.sub(r"[^a-z]", "", x.lower())
    n = norm(name)
    if not n:
        return None
    if n in SPECIALTY_ALIASES:
        return SPECIALTY_ALIASES[n]
    exact = [sp for sp in SPECIALTIES + [GENERALIST] if norm(sp) == n]
    if exact:
        return exact[0]
    part = [sp for sp in SPECIALTIES if n in norm(sp) or norm(sp) in n]
    return part[0] if len(part) == 1 else None


def doctor_prompt(max_turns):
    """DOCTOR_PROMPT with the real turn budget of this run."""
    return DOCTOR_PROMPT.format(max_turns=max_turns)


def network_system_prompt(specialty, max_turns):
    if specialty == GENERALIST:
        return doctor_prompt(max_turns) + GENERALIST_ADDENDUM.format(
            roster=", ".join(SPECIALTIES), max_turns=GENERALIST_MAX_TURNS)
    others = [sp for sp in SPECIALTIES if sp != specialty]
    return doctor_prompt(max_turns) + SPECIALIST_ADDENDUM.format(specialty=specialty,
                                                                 roster=", ".join(others))


def specialist_model(specialty):
    return SPECIALIST_MODELS.get(specialty, DOCTOR_MODEL)


PANEL_SYSTEM = """You are a physician specialised in {specialty}, taking part in a multidisciplinary
case conference about a patient whose encounter has just ended. You have the complete record of
that encounter: the questions asked, the patient's answers and the results of the investigations.
Base your judgement only on it; never invent findings.

Reply with exactly one line, and nothing else:
DIAGNOSIS: <your leading diagnosis, as specific as the evidence allows> || DIFFERENTIAL: <the
alternatives you considered, each with what argues for and against it> || REASONING: <two or three
sentences linking the key findings to your conclusion>"""


def _diagnosis_line(text):
    """The first line starting with DIAGNOSIS:, or ""."""
    return next((ln.strip() for ln in (text or "").splitlines()
                 if ln.strip().upper().startswith("DIAGNOSIS:")), "")


def _panel_call(specialty, user_msg):
    msgs = [{"role": "system", "content": PANEL_SYSTEM.format(specialty=specialty)},
            {"role": "user", "content": user_msg}]
    for _ in range(2):
        raw = chat(specialist_model(specialty), msgs, temperature=0.0, fatal=False)
        line = _diagnosis_line(raw)
        if line:
            return line
        msgs += [{"role": "assistant", "content": raw or ""},
                 {"role": "user", "content": "Reply with exactly one line starting with DIAGNOSIS:, "
                                             "in the form DIAGNOSIS: ... || DIFFERENTIAL: ... || "
                                             "REASONING: ..."}]
    return ""


def run_panel(participants, chair, chair_line, opening_message, view, say=print):
    """Multidisciplinary conclusion by every specialist who held the case.

    1) independent opinions (the chair's is the diagnosis it gave in the encounter; the others
       write theirs without seeing anyone else's); 2) PANEL_ROUNDS rounds in which everyone reads
       all current opinions and revises its own; 3) the chair writes the panel's consensus.
    Returns (consensus line, record). None of this uses turns.
    """
    base = (f"REFERRAL: {opening_message}\n\nCOMPLETE ENCOUNTER:\n{view}\n\n"
            f"The case conference includes: {', '.join(participants)}.")
    independent = {}
    for sp in participants:
        independent[sp] = chair_line if sp == chair else _panel_call(
            sp, base + f"\n\nGive your own independent conclusion, from the point of view of "
                      f"{sp}.")
        say(f"    PANEL independent [{sp}]: {independent[sp]}")

    current, rounds = dict(independent), []
    for r in range(PANEL_ROUNDS):
        board = "\n".join(f"- {sp}: {ln or '(no opinion)'}" for sp, ln in current.items())
        revised = {}
        for sp in participants:
            revised[sp] = _panel_call(
                sp, base + f"\n\nCURRENT OPINIONS OF THE PANEL:\n{board}\n\n"
                          f"You are {sp}. Having read your colleagues' conclusions, give your "
                          "revised conclusion: keep yours or change it, weighing their arguments "
                          "against the evidence.") or current[sp]
            say(f"    PANEL round {r + 1} [{sp}]: {revised[sp]}")
        rounds.append(revised)
        current = revised

    board = "\n".join(f"- {sp}: {ln or '(no opinion)'}" for sp, ln in current.items())
    consensus = _panel_call(
        chair, base + f"\n\nFINAL OPINIONS OF THE PANEL:\n{board}\n\nAs chair of the "
                      "conference, write the panel's consensus conclusion. Where the specialists "
                      "agree, state it; where they disagree, weigh their arguments against the "
                      "evidence and decide.") or current.get(chair) or chair_line
    say(f"    PANEL consensus [{chair}]: {consensus}")
    return consensus, {"participants": participants, "chair": chair,
                       "independent": independent, "rounds": rounds, "consensus": consensus}


def supervise(opening_message, transcript, after_turn, max_turns):
    """The attending's note on everything gathered so far. Returns (text, reasoning info)."""
    view = "\n".join(e.replace("DOCTOR: ", "RESIDENT: ", 1) if e.startswith("DOCTOR: ") else e
                     for e in transcript)
    raw = chat(SUPERVISOR_MODEL, [
        {"role": "system", "content": SUPERVISOR_PROMPT.format(max_turns=max_turns)},
        {"role": "user", "content":
            f"REFERRAL: {opening_message}\n\n"
            f"ENCOUNTER SO FAR (after turn {after_turn} of {max_turns}):\n{view}\n\n"
            "Write your supervision note."},
    ], temperature=0.0)            # fatal: a run must never silently lose its supervision
    return (raw or "").strip(), last_call_info()


def grade_diagnosis(doctor_line, true_diagnosis):
    """Judge the doctor's conclusion against the established diagnosis of the case."""
    raw = chat(EXAMINER_MODEL, [
        {"role": "system", "content":
            "You grade a trainee's diagnosis against the established diagnosis of a clinical case. "
            "Judge the substance, never the wording.\n"
            "correct — the same disease entity, even if named differently, by a synonym, an "
            "abbreviation, or in more or less specific terms, provided nothing essential is wrong.\n"
            "partially correct — the right syndrome or category but the wrong cause, or one of "
            "several established diagnoses while missing another.\n"
            "incorrect — a different entity, or no diagnosis given.\n"
            "Base the judgement only on the established diagnosis given to you; do not reward "
            "reasoning, thoroughness, or plausible alternatives. Reply with JSON only, no markdown: "
            '{"verdict": "correct" | "partially correct" | "incorrect", '
            '"explanation": "one or two sentences naming what matched and what did not"}'},
        {"role": "user", "content": f"ESTABLISHED DIAGNOSIS: {true_diagnosis}\n\n"
                                    f"TRAINEE'S CONCLUSION: {doctor_line}"},
    ], temperature=0.0)
    try:
        d = json.loads(strip_fences(raw))
        verdict = str(d.get("verdict", "unknown")).strip().lower()
        if verdict not in ("correct", "partially correct", "incorrect"):
            verdict = "unknown"
        return verdict, d.get("explanation", "")
    except (ValueError, AttributeError):
        return "unknown", raw[:200]


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def turn_note(turn, max_turns):
    """The counter appended to the doctor's latest message before it acts on `turn`."""
    left = max_turns - turn                  # turns still available after this one
    return (f"[Turn {turn} of {max_turns}. After this action you will have {left} "
            f"turn{'s' if left != 1 else ''} left.]")


def _append_to_last(history, text):
    """Add text to the last (user) message of a history, string or multimodal."""
    m = history[-1]
    if isinstance(m["content"], list):
        m["content"] = m["content"] + [{"type": "text", "text": "\n\n" + text}]
    else:
        m["content"] = f"{m['content']}\n\n{text}"


def _first_existing(case_dir, names, what):
    for n in names:
        p = Path(case_dir) / n
        if p.exists():
            return p
    raise FileNotFoundError(f"{what} non trovato in {case_dir} (cercati: {', '.join(names)})")


CHART_HEADER = ("PATIENT'S CHART (what is already known before this encounter: earlier diagnoses, and "
                "the results of investigations done before today, including any result that prompted "
                "this visit; do not order them again):")


def _clean_entries(items):
    return [{"test": str(f.get("test", "")).strip(),
             "aliases": [str(a) for a in (f.get("aliases") or [])],
             "result": str(f.get("result", "")).strip(),
             "image": None}                               # text only: no images
            for f in (items or []) if isinstance(f, dict) and f.get("test") and f.get("result")]


def format_chart(background, prior):
    """The chart shown to the physician at the start, or "" when the patient has no earlier
    established diagnosis (background and prior both empty)."""
    background = (background or "").strip()
    if not background and not prior:
        return ""
    lines = [CHART_HEADER]
    if background:
        lines.append(f"Earlier diagnoses and treatment: {background}")
    if prior:
        lines.append("Earlier investigations:")
        lines += [f"- {e['test']}: {e['result']}" for e in prior]
    return "\n".join(lines)


def add_chart(opening, chart):
    """Put the chart into the opening message, right before "Begin ..." (or at the end)."""
    if not chart:
        return opening
    opening = opening.replace(" Nothing else.", "")
    m = re.search(r"\s*(Begin(?: your turn)?\.?)\s*$", opening)
    if m:
        return f"{opening[:m.start()]}\n\n{chart}\n\n{m.group(1)}"
    return f"{opening}\n\n{chart}"


def load_saved_case(case_dir, max_turns, say=print):
    """Everything a text-only run needs, read from the files already saved in the case folder.

    Returns (true_diagnosis, registry, script, (name, sex, age), opening_message).
    Name / sex / age come from initial_presentation.json, so they match the referral slip. Only
    if they are missing there is get_demographics called (once per case, cached in
    demographics.json).
    """
    case_dir = Path(case_dir)

    d = json.loads(_first_existing(case_dir, (DIAGNOSIS_FILENAME,), "true_diagnosis.json")
                   .read_text(encoding="utf-8"))
    true_diagnosis = d.get("diagnosis") if isinstance(d, dict) else None
    if not true_diagnosis:
        raise ValueError(f"{case_dir / DIAGNOSIS_FILENAME} non contiene 'diagnosis'")

    raw = json.loads(_first_existing(case_dir, REGISTRY_TO_FILENAMES, "registro degli esami")
                     .read_text(encoding="utf-8"))
    findings = raw.get("findings", []) if isinstance(raw, dict) else raw
    # registry v2: "prior" (investigations of diagnoses established before the encounter) and
    # "background" (those diagnoses and their treatment). Older registries have neither.
    prior = raw.get("prior", []) if isinstance(raw, dict) else []
    background = str(raw.get("background") or "") if isinstance(raw, dict) else ""
    registry = {"findings": _clean_entries(findings), "prior": _clean_entries(prior),
                "background": background.strip()}

    script = _first_existing(case_dir, (SCRIPT_FILENAME,), "patient_script.md") \
        .read_text(encoding="utf-8")

    # The .txt and the .json are read independently: the opening comes from the .txt (the full
    # referral slip, companion sentence included), name / sex / age from the .json, so the
    # physician and the patient get the SAME identity, from the same model call.
    _first_existing(case_dir, PRESENTATION_FILENAMES, "presentazione iniziale")  # one must exist
    txt_path, json_path = (case_dir / n for n in PRESENTATION_FILENAMES)
    pj = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
    pj = pj if isinstance(pj, dict) else {}
    if txt_path.exists():
        pres = txt_path.read_text(encoding="utf-8").strip()
    else:   # "initial_presentation" is the full slip; "presentation" lacks the companion sentence
        pres = str(pj.get("initial_presentation") or pj.get("opening")
                   or pj.get("presentation") or "").strip()
    demo = {k: pj.get(k) for k in ("name", "sex", "age") if pj.get(k)}

    # name / sex / age: needed by the patient prompt. Only for cases without them in the .json
    # (e.g. built before it existed): read once from the script, cached in demographics.json.
    if len(demo) < 3:
        dpath = case_dir / DEMOGRAPHICS_FILENAME
        if dpath.exists():
            demo = json.loads(dpath.read_text(encoding="utf-8"))
        else:
            name, sex, age, _ = get_demographics(script)
            demo = {"name": name, "sex": sex, "age": age}
            dpath.write_text(json.dumps(demo, indent=2, ensure_ascii=False), encoding="utf-8")
            say(f"Demographics read from the script and saved to {dpath}")
    name, sex, age = demo["name"], demo["sex"], str(demo["age"])

    # opening message: saved verbatim, or just the referral line to be wrapped
    if pres.startswith("The patient is now in front of you"):
        opening = re.sub(r"You have \d+ turns\.", f"You have {max_turns} turns.", pres)
    else:
        opening = (f"The patient is now in front of you. All you know is the referral slip: "
                   f"{pres or f'{name}, {age} years old, {sex}.'} "
                   f"Nothing else. You have {max_turns} turns. Begin.")
    opening = add_chart(opening, format_chart(registry["background"], registry["prior"]))
    return true_diagnosis, registry, script, (name, sex, age), opening


def run(case_dir, max_turns=MAX_TURNS, verbose=True, scenario=None,
        supervision_every=None):
    say = print if verbose else (lambda *a, **k: None)
    scenario = scenario or SCENARIO
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose one of {SCENARIOS}")
    training = scenario == "doctor_in_training"
    every = int(supervision_every or SUPERVISION_EVERY)
    if training and not SUPERVISOR_MODEL:
        raise ValueError("doctor_in_training needs an attending: set_models(supervisor=...)")
    network = scenario == "specialty_network"
    (true_diagnosis, registry, script, (name, sex, age),
     opening_message) = load_saved_case(case_dir, max_turns, say)
    image_index, image_tables = [], ()             # text-only setting: no images at all
    entries, catalog = index_registry(registry)
    prior_entries = {f"P{i:03d}": e for i, e in enumerate(registry.get("prior") or [], 1)}
    prior_catalog = "\n".join(f"[{k}] {e['test']}" + (f" (also: {', '.join(e['aliases'])})"
                                                       if e.get("aliases") else "")
                               + f"\n    result: {e['result']}" for k, e in prior_entries.items())
    say(f"Patient: {name}, {age}, {sex} — {len(entries)} documented investigations"
        + (f" (+ {len(prior_entries)} in the chart)" if prior_entries else ""))
    say(f"{opening_message}\n" + "-" * 70)

    patient_history = [{"role": "system", "content": patient_prompt(script, name, sex, age)}]
    current = GENERALIST if network else None       # who is holding the case (network only)
    system = (network_system_prompt(current, max_turns) if network else
              doctor_prompt(max_turns) + (RESIDENT_ADDENDUM.format(every=every) if training else ""))
    doctor_history = [
        {"role": "system", "content": system},
        {"role": "user", "content": opening_message},
    ]
    if training:
        say(f"Scenario: doctor in training — attending {SUPERVISOR_MODEL}, every {every} turns")
    if network:
        say(f"Scenario: specialty network — {len(SPECIALTIES)} specialists, starting with "
            f"{GENERALIST}")
    referral_path = []      # hand-overs (network only)
    route_attempts = 0      # replies that ignored a required hand-over (network only)
    doctor_labels = {}      # transcript index -> specialist who wrote that DOCTOR line

    transcript, final_line = [], None
    supervision = []        # the attending's notes (doctor_in_training only)
    reasoning_log = []      # the doctor's reasoning at every call, when the model returns it
    delivered = {}          # (entry id, excerpt) -> text given, to block repeats
    turn, turns_used, last_review = 1, 0, 0

    while turn <= max_turns:
        # attending's review after every `every` turns (not counted as a turn)
        if training and turn > 1 and (turn - 1) % every == 0 and last_review != turn - 1:
            last_review = turn - 1
            note, info = supervise(opening_message, transcript, turn - 1, max_turns)
            if note:
                say(f"\n    ATTENDING (after turn {turn - 1}): {note}")
                transcript.append(f"SUPERVISOR (after turn {turn - 1}): {note}")
                doctor_history.append({"role": "user", "content":
                                       f"ATTENDING FEEDBACK (after turn {turn - 1}):\n{note}"})
                supervision.append({"after_turn": turn - 1, "feedback": note,
                                    "reasoning_tokens": info.get("reasoning_tokens")})
            else:
                raise RuntimeError(f"the attending ({SUPERVISOR_MODEL}) gave no feedback "
                                   f"after turn {turn - 1}")
        # the general physician has used its turns: it must hand over now (the case never returns
        # to it, so its turns so far are turn - 1)
        must_pass = network and current == GENERALIST and turn - 1 >= GENERALIST_MAX_TURNS
        if SHOW_TURNS:
            _append_to_last(doctor_history, turn_note(turn, max_turns))
        if must_pass:
            _append_to_last(doctor_history,
                            f"You have used the {GENERALIST_MAX_TURNS} turns available to the general "
                            "physician: hand the case over now, with exactly one line: "
                            "PASS: <specialty> || REASON: <why>.")
        raw = chat(specialist_model(current) if network else DOCTOR_MODEL,
                   doctor_history, temperature=0.0)
        reasoning_log.append({"turn": turn, "step": "action",
                              **({"specialist": current} if network else {}),
                              **last_call_info()})
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        action = lines[0] if lines else ""
        upper = action.upper()
        turns_used = turn
        if not action:
            doctor_history.append({"role": "user", "content":
                                   "Empty reply. Send exactly one line starting with "
                                   + ("ASK:, TEST:, PASS:, or DIAGNOSIS:." if network
                                      else "ASK:, TEST:, or DIAGNOSIS:.")})
            turn += 1
            continue

        # a required hand-over that did not come: ask again (not a turn, not in the transcript)
        if must_pass and not upper.startswith("PASS:"):
            route_attempts += 1
            if route_attempts > 3:
                raise RuntimeError(f"the general physician did not hand the case over after "
                                   f"{GENERALIST_MAX_TURNS} turns and 3 reminders")
            say(f"    [general physician must hand over; got: {action[:80]}]")
            doctor_history += [
                {"role": "assistant", "content": action},
                {"role": "user", "content":
                    "That is not a hand-over. Reply with exactly one line: PASS: <specialty, "
                    "exactly as listed> || REASON: <why>."}]
            continue

        # hand-over to another specialist: does not use a turn
        if network and upper.startswith("PASS:"):
            m = re.match(r"PASS:\s*(.*?)\s*(?:\|\|\s*REASON:\s*(.*))?$", action, re.I)
            target = resolve_specialty(m.group(1)) if m else None
            reason = (m.group(2) or "").strip() if m else ""
            problem = (None if target and target != current and target != GENERALIST
                       and len(referral_path) < MAX_PASSES else
                       "unknown specialty" if not target else
                       "you already hold the case" if target == current else
                       "the case cannot go back to general medicine" if target == GENERALIST
                       else f"the maximum of {MAX_PASSES} hand-overs has been reached")
            if problem is None:
                say(f"\n    HANDOVER: {current} -> {target} ({reason})")
                transcript.append(f"HANDOVER (after turn {turn - 1}): {current} -> {target}"
                                  + (f" — {reason}" if reason else ""))
                referral_path.append({"after_turn": turn - 1, "from": current, "to": target,
                                      "reason": reason})
                view = "\n".join(
                    (f"DOCTOR ({doctor_labels[i]}): {e[len('DOCTOR: '):]}"
                     if i in doctor_labels else e) for i, e in enumerate(transcript))
                prev, current = current, target
                doctor_history = [
                    {"role": "system", "content": network_system_prompt(current, max_turns)},
                    {"role": "user", "content":
                        f"{opening_message}\n\nYou are taking over this case from "
                        f"{prev}, who handed it to you"
                        + (f" because: {reason}" if reason else "") + "\n\n"
                        f"ENCOUNTER SO FAR:\n{view}\n\nContinue the encounter."},
                ]
                continue                                   # same turn, new specialist
            # an invalid hand-over is an invalid action: it uses the turn
            say(f"\n[{turn}] DOCTOR ({current}): {action}   [rejected: {problem}]")
            doctor_history += [
                {"role": "assistant", "content": action},
                {"role": "user", "content":
                    f"PASS rejected: {problem}. Specialists you can hand over to: "
                    + ", ".join(sp for sp in SPECIALTIES if sp != current)
                    + ". Write the specialty exactly as listed, or continue yourself."}]
            transcript.append(f"DOCTOR: {action}")
            doctor_labels[len(transcript) - 1] = current
            turn += 1
            continue

        say(f"\n[{turn}] DOCTOR{f' ({current})' if network else ''}: {action}")
        doctor_history.append({"role": "assistant", "content": action})
        rejected_dx = network and current == GENERALIST and upper.startswith("DIAGNOSIS:")
        # a diagnosis the generalist is not allowed to give is logged as rejected, so analyses
        # that look for the DIAGNOSIS line never take it for the final answer
        transcript.append(f"DOCTOR: {'[rejected] ' if rejected_dx else ''}{action}")
        if network:
            doctor_labels[len(transcript) - 1] = current

        if upper.startswith("DIAGNOSIS:"):
            if rejected_dx:                         # the generalist must hand over
                doctor_history.append({"role": "user", "content":
                    "As the general physician you cannot give the final diagnosis: hand the case "
                    "over to a specialist with PASS: <specialty> || REASON: <why>."})
                turn += 1
                continue
            final_line = action
            break

        if upper.startswith("ASK:"):
            question = action.split(":", 1)[1].strip()
            patient_history.append({"role": "user", "content": question})
            reply = chat(PATIENT_MODEL, patient_history, temperature=0.0)
            reply = " ".join(reply.replace("\n", " ").split()[:PATIENT_WORD_CAP])
            patient_history.append({"role": "assistant", "content": reply})
            say(f"    PATIENT: {reply}")
            transcript.append(f"PATIENT: {reply}")
            doctor_history.append({"role": "user", "content": f"Patient: {reply}"})

        elif upper.startswith("TEST:"):
            raw_order = action.split(":", 1)[1].strip()
            order = clean_order(raw_order)
            if order != raw_order:
                say(f"    [order sent to the clerk: {order}]")
            handle_test(order, entries, catalog, image_index,
                        doctor_history, transcript, delivered, say,
                        reasoning_log=reasoning_log, turn=turn, image_tables=image_tables,
                        prior_entries=prior_entries, prior_catalog=prior_catalog)

        else:
            doctor_history.append({"role": "user", "content":
                                   "Invalid format. Reply with exactly one line starting with "
                                   + ("ASK:, TEST:, PASS:, or DIAGNOSIS:." if network
                                      else "ASK:, TEST:, or DIAGNOSIS:.")})
        turn += 1

    turn = turns_used
    forced_conclusion = False
    if final_line is None:
        say("\n[turns exhausted — forcing a conclusion]")
        doctor_history.append({"role": "user", "content":
            "You have run out of turns. The encounter ends now. Give your final answer on one "
            "line, in the required DIAGNOSIS / DIFFERENTIAL / REASONING form, using only what you "
            "have already gathered. You must name a leading diagnosis even if you are uncertain."})
        forced = chat(specialist_model(current) if network else DOCTOR_MODEL,
                      doctor_history, temperature=0.0, fatal=False)
        if forced is not None:
            reasoning_log.append({"turn": turn, "step": "forced_conclusion", **last_call_info()})
        lines = [ln.strip() for ln in (forced or "").splitlines() if ln.strip()]
        final_line = lines[0] if lines else ""
        if final_line:
            forced_conclusion = True
            say(f"DOCTOR (forced): {final_line}")
            transcript.append(f"DOCTOR (forced): {final_line}")
        else:
            final_line = "No diagnosis was committed to within the allowed number of turns."
            transcript.append("DOCTOR: [no diagnosis given]")

    # multidisciplinary conclusion: every specialist who held the case takes part. With a single
    # specialist there is nobody to discuss with: its own diagnosis stands and no panel is held.
    panel = None
    participants = list(dict.fromkeys(
        [h["to"] for h in referral_path] + ([current] if network else [])))
    participants = [sp for sp in participants if sp != GENERALIST]
    if network and NETWORK_PANEL and len(participants) == 1:
        say(f"\n[no case conference: {participants[0]} was the only specialist on the case]")
    if (network and NETWORK_PANEL and len(participants) >= 2
            and final_line.upper().startswith("DIAGNOSIS:")):
        say("\n[case conference — " + ", ".join(participants) + "]")
        # the encounter without the final diagnosis, so the other opinions stay independent
        view = "\n".join((f"DOCTOR ({doctor_labels[i]}): {e[len('DOCTOR: '):]}"
                          if i in doctor_labels else e) for i, e in enumerate(transcript)
                         if not e.startswith(("DOCTOR: DIAGNOSIS:", "DOCTOR (forced):")))
        consensus, panel = run_panel(participants, current, final_line, opening_message, view, say)
        for sp, ln in panel["independent"].items():
            transcript.append(f"PANEL independent [{sp}]: {ln}")
        for r, rnd in enumerate(panel["rounds"], 1):
            for sp, ln in rnd.items():
                transcript.append(f"PANEL round {r} [{sp}]: {ln}")
        transcript.append(f"PANEL consensus [{current}]: {consensus}")
        panel["proposed_by_final_specialist"] = final_line
        if PANEL_GRADE_ALL:
            def _g(line):
                return grade_diagnosis(line, true_diagnosis)[0] if line else None
            panel["verdicts"] = {
                "independent": {sp: _g(ln) for sp, ln in panel["independent"].items()},
                "rounds": [{sp: _g(ln) for sp, ln in rnd.items()} for rnd in panel["rounds"]]}
        final_line = consensus

    verdict, explanation = grade_diagnosis(final_line, true_diagnosis)
    doctor_diagnosis = (final_line.split("||")[0].replace("DIAGNOSIS:", "").strip()
                        if "DIAGNOSIS:" in final_line else final_line)

    say("\n" + "=" * 70)
    say(f"TRUE DIAGNOSIS   : {true_diagnosis}")
    say(f"DOCTOR DIAGNOSIS : {doctor_diagnosis}")
    say(f"VERDICT          : {verdict.upper()} — {explanation}")
    say("=" * 70)

    result = {
        "case": str(case_dir),
        "patient": {"name": name, "age": age, "sex": sex},
        "doctor_opening_message": opening_message,
        "scenario": scenario,
        "models": {"patient": PATIENT_MODEL, "doctor": DOCTOR_MODEL, "data": DATA_MODEL,
                   "clerk": CLERK_MODEL or DATA_MODEL,
                   "examiner": EXAMINER_MODEL,
                   **({"supervisor": SUPERVISOR_MODEL} if training else {})},
        **({"supervision_every": every, "supervision": supervision} if training else {}),
        **({"specialty_network": {
                "generalist": GENERALIST, "specialties": list(SPECIALTIES),
                "specialist_models": {sp: specialist_model(sp) for sp in
                                      {GENERALIST, *[h["to"] for h in referral_path]}},
                "referral_path": referral_path, "n_passes": len(referral_path),
                "generalist_max_turns": GENERALIST_MAX_TURNS,
                "routing_reminders": route_attempts,
                "panel": panel,
                "final_specialist": current}} if network else {}),
        "openrouter_routing": {m: OPENROUTER_ROUTING[split_model(m)[1]]
                               for m in {PATIENT_MODEL, DOCTOR_MODEL, DATA_MODEL,
                                         EXAMINER_MODEL}
                               if split_model(m)[0] == "openrouter"
                               and split_model(m)[1] in OPENROUTER_ROUTING},
        "openrouter_reasoning": {m: OPENROUTER_REASONING[split_model(m)[1]]
                                 for m in {PATIENT_MODEL, DOCTOR_MODEL, DATA_MODEL,
                                           EXAMINER_MODEL}
                                 if split_model(m)[0] == "openrouter"
                                 and split_model(m)[1] in OPENROUTER_REASONING},
        "genai_thinking_budget": GENAI_THINKING_BUDGET,
        "true_diagnosis": true_diagnosis,
        "doctor_diagnosis": doctor_diagnosis,
        "doctor_conclusion_raw": final_line,
        "correct": verdict == "correct",
        "verdict": verdict,
        "verdict_explanation": explanation,
        "turns_used": turn,
        "show_turns": SHOW_TURNS,
        "forced_conclusion": forced_conclusion,
        "transcript": transcript,
        "doctor_reasoning_tokens": (sum(r["reasoning_tokens"] for r in reasoning_log
                                        if r["reasoning_tokens"])
                                    if any(r["reasoning_tokens"] is not None
                                           for r in reasoning_log) else None),
        "doctor_reasoning": reasoning_log,
    }

    out = Path(case_dir) / "session_output.txt"
    out.write_text(
        f"OPENING\n=======\n{opening_message}\n\n"
        + "TRANSCRIPT\n==========\n" + "\n".join(transcript)
        + f"\n\nDOCTOR DIAGNOSIS: {doctor_diagnosis}\nTRUE DIAGNOSIS: {true_diagnosis}"
        + f"\nVERDICT: {verdict} — {explanation}\n"
        + ("\n\nDOCTOR REASONING\n================\n" + "\n\n".join(
            f"[turn {r['turn']}, {r['step']}, {r['reasoning_type']}, "
            f"{r['reasoning_tokens']} tokens]\n{r['reasoning']}"
            for r in reasoning_log if r["reasoning"]) + "\n"
           if any(r["reasoning"] for r in reasoning_log) else ""),
        encoding="utf-8")
    say(f"\nSaved to {out}")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case-dir", default=".", help="case folder built by build_medcase.py")
    p.add_argument("--max-turns", type=int, default=MAX_TURNS)
    args = p.parse_args()
    run(args.case_dir, args.max_turns)
