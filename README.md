# Anamnex

A diagnostic benchmark for large language models. A doctor model meets a simulated patient,
asks questions one at a time, orders investigations, and must name the diagnosis. Results come
only from a registry extracted from the published case report, so they cannot be invented. An
examiner grades the diagnosis as correct or incorrect.

## Install

```bash
pip install "anamnex @ https://github.com/Fede-stack/ANAMNEX/archive/refs/heads/main.zip"
```

In a notebook, use `%pip install ...` and restart the kernel. Extras: `anamnex[live,local] @ ...`

| Extra | For |
|---|---|
| `local` | fine-tuned patient and clerk on a GPU |
| `live` | the live interface |
| `generation` | building cases from MedCaseReasoning |
| `finetuning` | fine-tuning a doctor |
| `genai` | Gemini on Vertex AI |
| `all` | everything |

Set `OPENROUTER_API_KEY` (or `HF_TOKEN`, or `gcloud auth application-default login`) before
importing the package.

## Cases

Download [`medcase.zip`](https://github.com/Fede-stack/ANAMNEX/raw/main/data/medcase.zip) and unzip it
in your working folder (`./medcase/<case>/`).

## Benchmark

```python
from anamnex.evaluation import run_case, run_benchmark

run_case("medcase/PMC1910601", doctor="openrouter:google/gemma-4-31b-it")
results, summary = run_benchmark(cases="medcase", doctor="openrouter:google/gemma-4-31b-it")
```

Models are prefixed with their back end: `openrouter:`, `hf:`, `genai:`, `local:`. Scenarios:
`standard`, `doctor_in_training` (needs `supervisor=`), `specialty_network`. Results go to
`results_<scenario>_<doctor>.json`; interrupted runs resume.

| Role | Default | Temperature |
|---|---|---|
| doctor | `openrouter:google/gemma-4-31b-it` | 0.7 |
| patient | `local:FritzStack/anamnex_patient` | 0.7 |
| clerk | `local:FritzStack/anamnex_clerk` | 0 |
| examiner | `openrouter:google/gemini-3.5-flash-lite` | 0 |
| data (generic clerk) | `openrouter:google/gemini-3.8-flash` | 0 |

Override with `patient=`, `clerk=` (`None` for the generic clerk), `examiner=`, `temperature=`.

## Live mode

You play the doctor in a browser window; the patient, clerk and examiner are the benchmark's.

```python
from anamnex.evaluation import launch_live
launch_live(cases="medcase")            # share=True for a public link
```

Sessions are saved to `live_sessions/`.

## Generate cases

```python
from anamnex.generation import generate_case

generate_case(case_id="my_case", report=open("report.md").read(),
              diagnosis="Pulmonary sarcoidosis", out="medcase")
```

From MedCaseReasoning: `generate_from_dataset(n=200, workers=8)`.

## Fine-tune a doctor

```python
from anamnex.finetuning import build_dataset, train, use_in_arena

build_dataset("results_standard_*.json", out="doctor_sft", exclude_cases="test_cases.json")
train(data="doctor_sft", hub_repo="anamnex-doctor-gemma-4-e2b")
use_in_arena("<user>/anamnex-doctor-gemma-4-e2b")
```

The results must be recorded with `run_benchmark` after `enable_capture()` (or
`anamnex evaluate --capture`). Details: [docs/finetuning-doctor.md](docs/finetuning-doctor.md).

## Prompts and temperatures

```python
from anamnex.evaluation import get_prompt, set_prompts, set_temperature, reset_prompts

set_prompts(doctor=get_prompt("doctor") + "\nAlways ask about travel.")
set_temperature(doctor=0.3)
reset_prompts(); set_temperature(None)  # back to defaults
```

Custom prompts keep their placeholders (e.g. `{max_turns}`) and are saved with each result.

## Command line

```bash
anamnex simulate --case-dir medcase/PMC1910601 --doctor openrouter:google/gemma-4-31b-it
anamnex evaluate --cases medcase --doctor openrouter:google/gemma-4-31b-it
anamnex live --cases medcase
anamnex generate --id my_case --report report.md --diagnosis "Pulmonary sarcoidosis"
```

`anamnex <command> --help` lists the options.
