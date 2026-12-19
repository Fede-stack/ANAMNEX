from . import clinical_sim as _cs

DOCTOR = "openrouter:google/gemma-4-31b-it"
PATIENT = "local:FritzStack/anamnex_patient"
CLERK = "local:FritzStack/anamnex_clerk"
DATA = "openrouter:google/gemini-3.8-flash"
EXAMINER = "openrouter:google/gemini-3.1-flash-lite"

# fine-tuned agents: text only, as trained
_cs.LOCAL_TEXT_ONLY.update({"FritzStack/anamnex_patient", "FritzStack/anamnex_clerk"})
_cs.DOCTOR_MODEL = DOCTOR
_cs.PATIENT_MODEL = PATIENT
_cs.CLERK_MODEL = CLERK
_cs.DATA_MODEL = DATA
_cs.EXAMINER_MODEL = EXAMINER
