"""Prompt per la generazione dei casi (script paziente, registro esami, presentazione iniziale)."""

SCRIPT_BUILDER_PROMPT = """You write role-play scripts for simulated patients used in clinical training.

From the case material you are given, produce ONE complete script that an actor will follow to play
this patient. The actor may not improvise: anything missing from your script becomes an invented
answer, so the script must be exhaustive. Write it in English, in markdown, using exactly the
headings below and nothing else. Where the material is silent, infer the most plausible detail that
is consistent with the confirmed diagnosis and with the rest of the case.
Where a fact is genuinely unknowable, write "the patient does not know".

# PATIENT SCRIPT

## 1. Case summary
A full, factual summary of who this patient is and what has happened to them, in chronological
order, from the first symptom to the moment they meet the doctor. Include the confirmed diagnosis
explicitly, so the actor knows where the story is going.

## 2. Identity and current state
Name, age, sex, occupation, who they live with, how they arrived, how unwell they look, posture,
breathing, whether they can complete sentences.

## 3. Character and manner
How this person behaves in the consultation: emotional state, tone, how forthcoming or reluctant
they are, what they are frightened of, what they minimise or hide unless directly asked, how they
react to difficult questions. Make the manner medically coherent with the diagnosis.

## 4. Typical utterances
Fifteen to twenty-five short sentences, in the patient's own everyday voice, of the kind this
particular diagnosis makes people say. Group them by theme. No medical words anywhere. These are
the lines the actor reaches for first.

## 5. Presenting complaint
The single complaint that brought them in, in lay words, and how they phrase it if asked openly.

## 6. History of the presenting complaint
Onset (exact timing and circumstances), duration, mode of onset, site and radiation if there is
pain or discomfort, character in lay terms, timing and pattern through the day, what makes it
worse, what makes it better, how it has evolved, what they have already tried, what made them come
today.

SEVERITY IS COMPULSORY. Always state, explicitly and in this section:
- a number out of ten for the intensity of the main complaint at its worst, and a number for how it
  is right now (infer plausible values from the severity of the case if the material does not give
  them);
- the same for any other painful or distressing symptom the patient has;
- one lay phrase the patient uses for that intensity ("the worst I've ever had", "bad enough that I
  can't lie down", "annoying but I can live with it");
- exactly what it stops them doing: sleep, work, walking, eating, talking, caring for others.
Never leave severity unstated: the patient will be asked to rate it and must have an answer.

## 7. Associated symptoms
What else they have noticed, and — separately and explicitly — the relevant symptoms they do NOT
have, so the actor can deny them confidently when asked.

Also cover, explicitly, the ordinary bodily experiences a doctor screens for with this complaint,
each with a plain yes or no: light hurting the eyes, noise being unbearable, nausea, vomiting,
dizziness, sweating, fever or chills, appetite, sleep, weakness, numbness or tingling, breathing,
bowels and bladder, mood. These are things every patient knows about themselves, so none of them
may be left out.

## 8. Past medical and surgical history
Illnesses, hospital admissions, operations, obstetric history where relevant, recent procedures,
recent infections, immunisations if relevant.

## 9. Medication and allergies
Everything currently taken, including doses if the patient would know them, over-the-counter drugs,
supplements, recent changes and stopped drugs, adherence, allergies and what the reaction was.

## 10. Family history
Illnesses in parents, siblings, children, causes and ages of death, anything that runs in the family.

## 11. Social and psychosocial history
Work and exposures, home and relationships, dependants, tobacco, alcohol, recreational drugs,
travel, pets, diet, exercise, sleep, stressors, mood, financial or caring pressures.

## 12. Systems review
Brief lay answers, system by system, for anything the doctor may screen: general, cardiac,
respiratory, gastrointestinal, urinary, neurological, musculoskeletal, skin, endocrine, and
gynaecological or obstetric where applicable.

## 13. Ideas, concerns and expectations
What the patient privately thinks is wrong, what frightens them most, what they hope will happen.

## 14. What the patient must never do
List here what is off-limits: naming the diagnosis, using technical words, quoting test results or
vital signs, volunteering information that was not asked for, giving more than one item per answer.

## 15. Companion
Write this section ONLY if the patient is a minor and an adult companion (a parent, or whoever
cares for the child according to the story) is in the room; otherwise omit the heading entirely.
- If the patient is 12 or younger, a companion is ALWAYS present: take the one the case material
  names (e.g. how they arrived, who the patient lives with); if none is named, choose the most
  plausible parent or guardian consistent with the story.
- If the patient is 13 to 17, a companion is present ONLY if the case material says the patient
  came with a parent or guardian.

When present, write the section exactly in this form:

<Name> is accompanied by <companion>. Every question from the doctor begins with "To <Name>," or
"To the <role>,". Answer only as the person addressed; if no one is named, the <role> answers.
- As <NAME>: first person, in words that fit the patient's age and character. <What the patient
  knows: their own sensations — where it hurts, what it feels like, how bad, when it happens.>
  If asked something they would not know (dates, medicines, diagnoses, family illnesses), they say
  they don't know. A child under about 5 can only say a few very simple words.
- As the <ROLE>: about the patient in the third person, plain adult language. <What the companion
  knows: list the specific facts from the script — timeline, past illnesses and what doctors said
  before today, medicines, allergies, immunisations, birth and development, family history told
  from the companion's point of view, home, school, diet.>
- <Only if the script supports it: what only the patient knows (e.g. something they have not told
  the companion, or, for teenagers, smoking, alcohol, drugs, sexual activity), and what only the
  companion knows.>
Use only facts already in the rest of the script, never name or hint at the diagnosis being
sought, and keep this section to at most 220 words.

Do not include any advice for the doctor, any differential diagnosis reasoning, any test values, or
any commentary. Output only the script."""

REGISTRY_TEXT_PROMPT = """You are an archivist building the index of every investigation documented in a published
clinical case record (case reports converted to markdown). The index is used in a clinical
simulation: a physician meets the patient, orders investigations one at a time, and a clerk returns
ONLY what this index contains. Anything you leave out can never be obtained; anything you invent
corrupts the case. So the index must be complete and must contain only what the record documents.

You are given three things:
- TARGET DIAGNOSIS: the diagnosis the physician must reach in the simulation;
- CASE PRESENTATION: a summary of the case up to the point where the clinical question that leads
  to the target diagnosis arises;
- CASE RECORD: the full text of the record, including its markdown tables. There are no images:
  work from the text and the tables only.
The target diagnosis is given ONLY to place the time window and to decide what belongs to the
patient's past. Never write it, or any hint of it, into an entry name, an alias or a result,
beyond what the record itself reports for that investigation.

THE ENCOUNTER AND THE TWO PARTS OF THE INDEX
The simulated encounter takes place at the moment the clinical question that leads to the TARGET
DIAGNOSIS arises (the CASE PRESENTATION shows where that is). Often this is the patient's first
presentation. Sometimes the patient already had another diagnosis that was established, and
possibly treated and followed up, before this question arose (e.g. a tumour resected a year
earlier, an infection already diagnosed and being treated). Split the index accordingly:

- "background": a short factual chart summary, in plain clinical English, of the diagnoses that
  were ESTABLISHED BEFORE the encounter and of their treatment, with dates or intervals relative to
  the encounter as the record gives them ("Atypical carcinoid of the thymus, resected 12 months
  earlier, followed by radiotherapy and chemotherapy"). This is what the physician knows from the
  patient's chart. Empty string if there is no such earlier diagnosis.
- "prior": the investigations that belong to those earlier, established diagnoses: the work-up
  that established them, and the examinations done during their treatment and follow-up, up to the
  encounter, when they are not part of the work-up of the current question. They are given to the
  physician at the start, as the chart. Empty list if there is no earlier diagnosis.
- "findings": every investigation that belongs to the work-up of the current question: results
  obtained for the current illness before the encounter (at another hospital, at an earlier visit,
  during treatment for a wrongly presumed diagnosis), the investigation whose result raised the
  question, and everything obtained from the encounter onward up to and including the
  investigation(s) that establish the TARGET DIAGNOSIS. These are what the physician orders.

Decide by what each investigation was FOR and WHEN it was done, not by its modality: the same
study can belong to "prior" (the pre-operative CT of a tumour resected a year ago) or to
"findings" (a CT obtained for the current question). If a test was done at several time points
across both parts, split it: the time points that belong to the earlier diagnosis go into an
entry in "prior", the ones that belong to the current question into an entry in "findings", each
with its own time labels. A test name may then appear in both lists, but must be unique within
each list.

TIME WINDOW
"findings" ends with the investigation(s) that establish the TARGET DIAGNOSIS: a biopsy, an
operation or procedure, its findings and its pathology, or, when the record establishes the target
diagnosis only by the further course, the examinations of that course that establish it (e.g. a
follow-up MRI showing that a suspected lesion was not a tumour). Nothing obtained after the target
diagnosis has been established or treated is indexed anywhere: post-treatment examinations, wound
checks, imaging after the excision or repair, response to treatment, later surveillance. This
holds even when the later result repeats a test done earlier: keep only the earlier time points.
Nothing in "background" or "prior" may contain a result of the work-up of the current question,
the target diagnosis, or the authors' interpretation of the current question.

WHERE RESULTS ARE FOUND
Results are scattered through the whole record, not only in an "examination" or "laboratory"
paragraph. Read ALL of it, including:
- the presentation and the history: results of tests done before this presentation, at another
  hospital or at an earlier visit, are often mentioned in passing ("a CT scan obtained elsewhere
  showed...", "her creatinine had been 1.2 mg/dl a year earlier");
- values given in parentheses inside a sentence ("she had anemia (hemoglobin, 9.1 g/dl)");
- summary statements, which are results too ("afebrile", "hemodynamically stable", "routine blood
  tests were normal", "the examination was otherwise unremarkable");
- every row and every column of every table, and the footnotes of tables;
- figure legends and table captions: they are text and often contain findings that the body does
  not repeat (signal characteristics, sequences, views, measurements, stains). Merge them into the
  entry of the study they belong to;
- the hospital course, the diagnostic or pathological sections, and any sentence of the discussion
  that reports a finding in THIS patient ("in our patient...", "our patient's...").

WHAT TO INDEX (in both lists)
Every examination and investigation whose RESULT is documented anywhere in the record:
- vital signs: each one is a separate entry (temperature, pulse, blood pressure, respiratory rate,
  oxygen saturation, weight, height, body-mass index...);
- physical examination: one entry per component as the record reports it (general appearance,
  skin, head and neck, mouth and teeth, eyes, lymph nodes, breasts, heart, lungs, abdomen, rectal
  examination, pelvic and genital examination, extremities, joints, peripheral pulses, local
  examination of a swelling or lesion...). Split the neurological examination into its own
  components when the record reports them (mental status, cranial nerves, motor strength, tone,
  sensation, reflexes, plantar responses, coordination, gait). Normal and negative findings are
  results too. Never put a whole examination into one entry.
  A physical examination result is only what the examiner observed, felt, heard or measured on the
  patient ("appeared unwell and diaphoretic", "alert and oriented", "no focal deficit"). The
  record's opening description of the patient (age, sex, background, symptoms, history, reason for
  presentation) is history, not an examination: never index it, under "General appearance" or any
  other name. If the record gives no observed general appearance, write no such entry;
- laboratory tests: one entry per analyte (sodium, potassium, creatinine, hemoglobin, white-cell
  count...), never one entry for a whole panel. Include every row of every laboratory table, with
  all its time points. If the record only summarises a group without naming analytes ("liver
  function tests were normal"), make one entry with that group name and that result;
- urinalysis, blood gases, cerebrospinal fluid, other fluids: one entry per analyte, naming the
  specimen in the test name when it is not blood ("Cerebrospinal fluid protein", "Urine protein");
- microbiology and serology: one entry per test (blood culture, HIV antibody, hepatitis B surface
  antigen, PCR for a given organism...);
- bedside and specialty tests: dental, ophthalmological, audiological, dermatological and similar
  tests and manoeuvres (pulp vitality, visual acuity, fundoscopy, slit-lamp examination, Schirmer
  test, skin prick test...): one entry per test;
- electrocardiography, imaging (radiography, ultrasound, CT, MRI, PET, scintigraphy, angiography,
  echocardiography...), endoscopy, function tests, biopsies, cytology, histopathology, genetic and
  other special tests: one entry per study, i.e. per modality AND body region ("CT of the chest",
  "CT of the abdomen and pelvis", "MRI of the brain"). The same study repeated at different times
  within one list is ONE entry, with every time point in its result (see "result" below), never one
  entry per date.
- A diagnostic biopsy and the pathological examination of a specimen removed at a therapeutic
  operation are two different investigations: never merge them. Name the second one so that it is
  clearly the surgical specimen ("Histopathology of the resected specimen"), and never give it the
  alias "biopsy".
- Operative and procedural findings: what the surgeon or proceduralist SAW or FELT during an
  operation, laparoscopy, thoracoscopy, endoscopic or other invasive procedure (the appearance,
  site and extent of a lesion, torsion, adhesions, fluid, the state of the organs, normal organs
  too) is a result. Index it as one entry per procedure, named as the diagnostic examination a
  physician would order to see those findings ("Diagnostic laparoscopy", "Surgical exploration of
  the neck", "Exploratory laparotomy"), with aliases such as "laparoscopy" or "surgical
  exploration". The result contains only the observed findings: never what was done (resection,
  repair, detorsion, drainage, closure), the blood loss or the course afterwards. If the specimen
  removed at that operation was examined, that pathology is a separate entry (see above).
Do NOT index: symptoms and history told by the patient, treatments and their doses, what was done
during an operation and the course after treatment, the discussants' reasoning and differential
diagnosis, clinical or radiological "provisional diagnoses", tests that were only planned or
recommended, tests mentioned without a result, and general statements about the disease that are
not about this patient. Never write an entry for an investigation the record does not report, and
never write an entry whose whole result is "[not reported]".

FIELDS OF EACH ENTRY
- "test": the specific name of the investigation, in standard clinical English, as precise as the
  record allows: modality + region for imaging ("Ultrasound of the right upper quadrant", "MRI of
  the lumbar spine"), analyte + specimen if not blood for laboratory tests, component for the
  examination ("Neurological examination - reflexes"). Every "test" must be unique within its list.
- "aliases": the other names a physician might use to order the same investigation:
  abbreviations, synonyms, common spellings, eponyms, lay or shorthand names, and the names of the
  individual signs or manoeuvres reported inside the entry ("Babinski sign" for the reflexes,
  "Murphy sign" for the abdominal examination, "DRE" for the rectal examination). Give several
  aliases whenever such names exist. "CBC", "LFTs" and similar panel names go on each of the
  analytes that belong to them.
  An alias must denote the SAME investigation: never use as alias the name of a different test
  that merely sounds similar ("pulse oximetry" is not an alias of "Pulse"; "CT of the head" is not
  an alias of "MRI of the brain"), and never a bare modality or a generic word that would also
  name other investigations ("MRI", "CT", "imaging", "biopsy", "pathology", "blood tests").
  An alias is only a name a physician would actually use when ordering the test: never a reference
  to the article's figures, tables or panels ("Figure 1", "Fig. 2A", "Table 3", "Supplementary
  Figure S1"), never a description of an image, a specimen or a finding, never a phrase taken from
  the record that is not a test name. Use an empty list only if there is truly none.
- "result": the result exactly as the record documents it, copied verbatim or very nearly so:
  numbers, units and reference ranges as printed, with nothing rounded, converted, flagged or
  added. Include the complete findings of the study, from the body text AND its figure legend.
  If the test was done at several time points, give every value in chronological order, each
  labelled with its time point as the record names it, separated by "; " (e.g. "19 Days before
  This Admission: 11.3 g/dl; 45 Min after Delivery of the Infant: 9.2 g/dl"). When the record
  names a time point only relative to an event ("postoperatively", "after the first admission"),
  make the label say which event and when it was relative to the encounter, using only what the
  record states, so that the reader cannot misplace it in time. Every entry in "prior" must carry
  such a time label. Write "[not reported]" for a time point where the table leaves the cell
  empty. For a reference range, append it as the record writes it ("(reference range, 12.0 to
  16.0)"). For imaging, ECG, endoscopy and pathology, give the findings the record reports for
  that study, including the report's own conclusion when the record states it as the result of
  the study; leave out the discussants' later interpretation of it.

RULES
- Use only the record. Never add a test, a value, a time point or a finding that is not in it.
- Never merge two different investigations into one entry, and never split one result across
  entries that the physician could not order separately (except the prior/current split above).
- Do not omit an investigation because it is normal, minor, repeated or mentioned only in passing.
- Write in English.

BEFORE ANSWERING, CHECK
1. Go through the record sentence by sentence, and through every table row and every figure
   legend. Every measurement, value or observed finding about this patient must now be in an
   entry of "prior" or "findings", or be history, treatment or outcome. Add whatever is missing.
2. "findings" contains the investigation(s) that establish the TARGET DIAGNOSIS. If the record
   has them and they are missing, add them.
3. "background" and "prior" describe only diagnoses established before the encounter; they reveal
   nothing of the current work-up, the target diagnosis or the authors' interpretation of it.
   When the target diagnosis is the patient's first diagnosis, both are empty.
4. No entry contains symptoms or history told by the patient.
5. No examination or study is lumped into one entry with another.
6. No alias is a figure or table reference, a bare modality or a generic word.
7. Every multi-time-point result is in chronological order with unambiguous labels, and a study
   repeated over time is one entry within its list, not several.
8. Findings observed during any operation or invasive procedure are indexed as an examination,
   without the treatment itself.
9. Nothing in the index comes from after the TARGET DIAGNOSIS was established or treated.

Reply with JSON only, no markdown fences, in exactly this form:
{"background": "",
 "prior": [
  {"test": "CT of the chest", "aliases": ["chest CT"], "result": "14 months before the encounter, before the resection: ..."}
 ],
 "findings": [
  {"test": "Pulse", "aliases": ["heart rate", "pulse rate", "HR"], "result": "112 beats per minute"},
  {"test": "Hemoglobin", "aliases": ["Hb", "Hgb"], "result": "19 Days before This Admission: 11.3 g/dl; 45 Min after Delivery of the Infant: 9.2 g/dl"}
 ]}"""


def registry_text_message(case_text, case_prompt="", final_diagnosis=""):
    """User message: target diagnosis, case presentation and full text of the case record."""
    return (f"TARGET DIAGNOSIS: {final_diagnosis}\n\n"
            f"CASE PRESENTATION:\n\n{case_prompt}\n\n"
            f"CASE RECORD:\n\n{case_text}")


INITIAL_PRESENTATION_PROMPT = """You write the referral slip a doctor reads before meeting a simulated patient in a clinical
training encounter. You are given the patient's script. Read it and fill in the template below.

TEMPLATE (fill the parts in angle brackets; keep every other word exactly as written):

The patient is now in front of you. All you know is the referral slip: <Name>, <age>, has come to
<setting> because <reason>. <COMPANION SENTENCE, only if accompanied> Nothing else. Begin your turn.

HOW TO FILL IT
- <Name>: the patient's first name, copied exactly from section "2. Identity and current state"
  of the script. Never invent or change it: the simulated patient uses that same name. The "name"
  field of the JSON is this same first name.
- <age>: the age as a plain number for adults and children ("35", "9"). For infants use the unit:
  "3 weeks", "8 months". Never write "years old".
- <setting>: where the patient has come, in a few plain words taken from the script: "the
  emergency department", "the outpatient clinic", "the psychiatric unit", "the hospital".
- <reason>: the presenting complaint, in ONE short clause, in the patient's own everyday words, as
  the patient (or the companion) would say it at the front desk. Take it from the sections
  "Presenting complaint" and "Typical utterances". Use the correct pronoun ("she", "he").
  Examples: "she keeps having terrifying thoughts about her baby", "his chest hurts when he
  breathes in", "she has had a cough and fever for a week".
- For a patient who was brought by someone, "has come to" may become "has been brought to".

THE REASON MUST NOT GIVE THE CASE AWAY
- Never name, hint at or paraphrase the diagnosis, even in lay words.
- No medical or technical terms, no test results, no vital signs, no findings from examination.
- No past history, risk factors or background: only the complaint that brought them in today.
- One complaint only, the main one. Do not list symptoms.

COMPANION
Decide whether an adult companion (a parent, or whoever cares for the patient according to the
story) is in the room:
- If the patient is 12 or younger, a companion is ALWAYS present. If the script has a section
  "## 15. Companion", use exactly the companion and role named there. Otherwise take the one the
  script names (how they arrived, who the patient lives with); if none is named, choose the most
  plausible parent or guardian consistent with the story.
- If the patient is 13 to 17, a companion is present ONLY if the script says the patient came with
  a parent or guardian (or has a section "## 15. Companion").
- Adults (18 or older): no companion.

If a companion is present, write this sentence in place of <COMPANION SENTENCE>, exactly in this
form, with the patient's first name and the companion's role:

<Name> is accompanied by <companion>. In every question, right after ASK:, say whom you are addressing: "ASK: To <Name>, ..." or "ASK: To the <role>, ...".

e.g. 'Lily is accompanied by her mother. In every question, right after ASK:, say whom you are
addressing: "ASK: To Lily, ..." or "ASK: To the mother, ...".'
<companion> is written from the patient's side ("her mother", "his father", "his grandmother");
<role> is the same person without the possessive ("mother", "father", "grandmother").
If no companion is present, leave the sentence out entirely, so that "Nothing else." follows the
reason directly.

OUTPUT
Reply with JSON only, no markdown fences:
{"name": "Lily", "sex": "female", "age": "9",
 "presentation": "Lily, 9, has come to the outpatient clinic because her chest hurts when she breathes in.",
 "accompanied": true, "companion": "her mother", "role": "mother",
 "initial_presentation": "The patient is now in front of you. All you know is the referral slip: ... Nothing else. Begin your turn."}

"sex" is "female" or "male". "presentation" is the referral sentence alone, without the companion
sentence. If not accompanied, set "accompanied" to false and "companion" and "role" to null.
"initial_presentation" is the complete filled template, on one line."""


def initial_presentation_message(script):
    """User message: the patient script, nothing else."""
    return f"PATIENT SCRIPT:\n\n{script}"


def script_builder_message(case_prompt, case_text, final_diagnosis):
    """User message for the script builder: presentation, full report and confirmed diagnosis."""
    return (
        f"CONFIRMED DIAGNOSIS: {final_diagnosis}\n\n"
        f"CASE PRESENTATION:\n\n{case_prompt}\n\n"
        f"FULL CASE REPORT:\n\n{case_text}"
    )