# Anamnex

A diagnostic benchmark for large language models. A doctor model meets a simulated patient at the
first presentation of an illness, asks questions one at a time, orders investigations, and must name
the diagnosis. Results of investigations come only from a registry extracted from the published case
report, so they cannot be invented. An examiner model grades the diagnosis against the established one.

## Modules

| Module | What it does |
|---|---|
| `anamnex.generation` | Builds arena cases from a clinical case report: patient script, findings registry (chart / orderable investigations), referral slip, ground-truth diagnosis |
| `anamnex.evaluation` | Runs doctor models against saved cases and grades them; three scenarios (`standard`, `doctor_in_training`, `specialty_network`) |
| `anamnex.finetuning` | Fine-tunes a small doctor (default Gemma 4 E2B, LoRA) on the successful encounters of a stronger model |

## Install

```bash
pip install -e .                 # core (OpenRouter / Hugging Face back ends)
pip install -e ".[generation]"   # + MedCaseReasoning dataset loading
pip install -e ".[local]"        # + local models on GPU (fine-tuned patient and clerk)
pip install -e ".[genai]"        # + Gemini on Vertex AI
pip install -e ".[live]"         # + the live interface (Gradio)
pip install -e ".[finetuning]"   # + torch, transformers, peft, huggingface_hub
```

Credentials: `OPENROUTER_API_KEY`, `HF_TOKEN`, or `gcloud auth application-default login`,
depending on the back ends you use.

## Benchmark a model

Models are named with their back end: `openrouter:`, `hf:`, `genai:`, `local:`.

```python
from anamnex.evaluation import run_benchmark

results, summary = run_benchmark(
    cases="medcase",
    doctor="openrouter:google/gemma-4-31b-it",
    scenario="standard",
    max_turns=50,
)
```

```bash
anamnex evaluate --cases medcase --doctor openrouter:google/gemma-4-31b-it
anamnex simulate --case-dir medcase/PMC1910601 --doctor openrouter:google/gemma-4-31b-it
```

Results go to `results_<scenario>_<doctor>.json`, one entry per case (transcript, diagnosis,
verdict, turns, reasoning). Interrupted runs resume where they stopped.

Defaults (`anamnex/evaluation/defaults.py`): doctor `openrouter:google/gemma-4-31b-it`,
patient `local:FritzStack/anamnex_patient`, clerk `local:FritzStack/anamnex_clerk`, examiner
`openrouter:google/gemini-3.1-flash-lite`, data (generic clerk, demographics)
`openrouter:google/gemini-3.8-flash`. Temperature 0.7 for the doctor, the patient and the
supervisor, 0 for the clerk and the examiner. The examiner grades each diagnosis as `correct` or
`incorrect`. Override with `patient=`, `clerk=` (`clerk=None` for the generic LLM clerk),
`examiner=`, `supervisor=`, `temperature=`.

## Live mode: you are the doctor

The same patient, clerk and examiner as in the benchmark; you ask the questions and order the
investigations in a browser window, then submit your diagnosis and see the verdict.

```python
from anamnex.evaluation import launch_live
launch_live(cases="medcase", patient="openrouter:google/gemma-4-31b-it", clerk=None)
```

```bash
anamnex live --cases medcase
anamnex live --case-dir medcase/PMC1910601 --share     # public link, e.g. from a cluster
```

Each session is saved to `live_sessions/<case>_<time>.json` (never into the case folder).
`LiveSession` runs the same encounter without the interface (`ask`, `test`, `diagnose`, `save`).

## Custom prompts and temperatures

The defaults are unchanged; anything you set is saved in each result under `"settings"`.

```python
from anamnex.evaluation import get_prompt, set_prompts, reset_prompts, set_temperature

text = get_prompt("doctor")                       # start from the default
set_prompts(doctor=text + "\nAlways ask about travel.")
set_temperature(doctor=0.3, patient=0.2)          # or set_temperature(0) for every role
reset_prompts(); set_temperature(None)            # back to the package defaults

run_case("medcase/PMC1910601", doctor="...", prompts={"examiner": "..."}, temperature=0.5)
```

Prompt roles: `doctor`, `patient`, `clerk` (generic clerk only), `examiner`, `supervisor`,
`resident`, `generalist`, `specialist`, `panel`. Custom prompts are filled with `str.format`:
keep their placeholders (`{max_turns}` for the doctor; `{script}`, `{name}`, `{sex}`, `{age}` for
the patient, ...) and double any literal brace. The fine-tuned clerk always keeps the prompt it
was trained with. Temperature roles: `doctor`, `patient`, `clerk`, `examiner`, `supervisor`,
`panel`, `data`.

Generation prompts (`script`, `registry`, `presentation`, `trigger`) are replaced per call:

```python
from anamnex.generation import generate_case, get_prompt
generate_case(..., temperature=0.3, prompts={"script": get_prompt("script") + "..."})
```

From the command line: `--prompt ROLE=FILE` (repeatable) and `--temperature 0.3` or
`--temperature doctor=0.7 patient=0.2`.

## Fine-tune a small doctor

```python
from anamnex.finetuning import collect, build_dataset, train, use_in_arena

# 1. a strong model plays the cases; every result records the doctor's exact history
collect(cases="medcase", doctor="openrouter:<strong model>")

# 2. successful encounters -> multi-turn SFT dataset (loss only on valid actions)
build_dataset("results_standard_*.json", out="doctor_sft", exclude_cases="test_cases.json")

# 3. LoRA fine-tuning; checkpoints and the merged model go to Hugging Face (hf auth login)
train(data="doctor_sft", hub_repo="anamnex-doctor-gemma-4-e2b", evals_per_epoch=8)

# 4. the fine-tuned model as the doctor
use_in_arena("<user>/anamnex-doctor-gemma-4-e2b")
```

```bash
anamnex evaluate --cases medcase --doctor openrouter:<strong model> --capture
anamnex build-doctor-dataset "results_standard_*.json" --out doctor_sft
anamnex train-doctor --nproc 4 --data doctor_sft --hub-repo anamnex-doctor-gemma-4-e2b
```

Details, options and how to follow a run: [docs/finetuning-doctor.md](docs/finetuning-doctor.md).
Keep the arena's test cases out of the training data (`exclude_cases`, listed as the `case`
field of the results, e.g. `medcase/PMC1910601`).

## Generate new cases

From any case report:

```python
from anamnex.generation import generate_case

generate_case(
    case_id="my_case_001",
    report=open("report.md").read(),
    diagnosis="Pulmonary sarcoidosis",
    presentation="A 45-year-old woman ...",   # optional
    out="medcase",
)
```

```bash
anamnex generate --id my_case_001 --report report.md --diagnosis "Pulmonary sarcoidosis"
```

From the MedCaseReasoning dataset:

```bash
anamnex generate-dataset --n 200 --workers 8
anamnex build-medcase --estimate --n 200      # cost estimate, no model calls
```

Each case folder contains `patient_script.md`, `finding_registry_to.json`,
`initial_presentation.txt/.json`, `true_diagnosis.json`, `case_report.md` and
`generation_cost.json`.

## Package layout

```
src/anamnex/
  generation/   prompts.py, build_medcase.py, move_trigger.py   (original scripts)
                pipeline.py                                    (generate_case, generate_from_dataset)
  evaluation/   clinical_sim.py, panel_fallback.py             (original scripts)
                benchmark.py                                   (run_benchmark, run_case)
                customize.py                                   (prompts, temperatures)
                live.py                                        (live mode)
  finetuning/   capture_doctor.py, build_doctor_dataset.py, train_doctor.py  (original scripts)
                pipeline.py              (collect, build_dataset, train, use_in_arena)
  cli.py
```

The original scripts are included unchanged and import each other by their plain names
(`import prompts`); each subpackage registers those names when it is imported. Avoid having other
top-level modules called `prompts`, `build_medcase`, `move_trigger`, `clinical_sim` or
`panel_fallback`, `capture_doctor` or `build_doctor_dataset` in the same Python session.
