"""Panel fallback for the arena clerk.

When the doctor orders a whole panel ("Full blood count", "Basic metabolic panel", ...)
and the clerk answers not_available, look in the registry for the single analytes
of that panel and return the ones that exist, flagged as partial.

Deterministic: no LLM call, so it cannot invent results. Only entries already in the
registry can come back, and the result text is copied verbatim.
"""

import re

# Specimens other than blood: an entry naming one of these is never a blood-panel component
# (e.g. "Urine protein", "Cerebrospinal fluid glucose").
NON_BLOOD = re.compile(
    r"\b(urine|urinary|csf|cerebrospinal|pleural|ascitic|peritoneal|synovial|"
    r"pericardial|stool|fecal|faecal|sputum|bone marrow|vitreous|aqueous)\b", re.I)

# panel -> (regex recognising the ORDER, list of regexes recognising COMPONENT entries)
PANELS = {
    "full blood count": (
        r"\b(full|complete) blood (count|picture)\b|\bcbc\b|\bfbc\b|\bblood count\b|\bhaemogram\b|\bhemogram\b",
        [r"\bh(a)?emoglobin\b(?!.*a1c)", r"\bhgb\b|\bhb\b", r"\bh(a)?ematocrit\b|\bhct\b|\bpacked cell volume\b",
         r"\bwhite[- ]?(blood[- ])?cell\b|\bwbc\b|\bleu[ck]ocyte", r"\bplatelet", r"\bred[- ]?(blood[- ])?cell count\b|\brbc\b|\berythrocyte count\b",
         r"\bmcv\b|\bmean corpuscular volume\b", r"\bmch\b|\bmchc\b|\bmean corpuscular h(a)?emoglobin",
         r"\brdw\b|\bred[- ]cell distribution", r"\bneutrophil", r"\blymphocyte", r"\bmonocyte",
         r"\beosinophil", r"\bbasophil", r"\bband\b|\bbands\b", r"\breticulocyte", r"\bdifferential\b"],
    ),
    "metabolic panel / electrolytes / renal function": (
        r"\b(basic|comprehensive) metabolic panel\b|\bbmp\b|\bcmp\b|\belectrolytes?\b|\bu ?& ?e\b|"
        r"\burea and electrolytes\b|\brenal (function|panel)\b|\bkidney function\b|\bchem(-| )?7\b",
        [r"\bsodium\b", r"\bpotassium\b", r"\bchloride\b", r"\bbicarbonate\b|\bco2\b|\btotal carbon dioxide\b",
         r"\burea\b|\bbun\b", r"\bcreatinine\b(?!.*clearance)", r"\bglucose\b", r"\bcalcium\b",
         r"\bmagnesium\b", r"\bphosph", r"\banion gap\b", r"\begfr\b|\bglomerular filtration", r"\brenal function\b"],
    ),
    "liver function tests": (
        r"\bliver (function|panel|enzymes|tests?)\b|\blfts?\b|\bhepatic (function|panel)\b",
        [r"\balanine aminotransferase\b|\balt\b|\bsgpt\b", r"\baspartate aminotransferase\b|\bast\b|\bsgot\b",
         r"\balkaline phosphatase\b|\balp\b", r"\bgamma[- ]?glutamyl|\bggt\b", r"\bbilirubin\b",
         r"\balbumin\b", r"\btotal protein\b", r"\bliver function\b"],
    ),
    "coagulation": (
        r"\bcoagulation\b|\bcoag\b|\bclotting (screen|profile|studies)\b",
        [r"\bprothrombin time\b|\bpt\b", r"\binr\b|\binternational normali[sz]ed ratio\b",
         r"\b(activated )?partial thromboplastin\b|\baptt\b|\bptt\b", r"\bfibrinogen\b", r"\bd-?dimer\b"],
    ),
    "arterial blood gas": (
        r"\b(arterial |venous )?blood gas(es)?\b|\babg\b|\bvbg\b",
        [r"\bph\b", r"\bpco2\b|\bpaco2\b|\bpartial pressure of carbon dioxide\b",
         r"\bpo2\b|\bpao2\b|\bpartial pressure of oxygen\b", r"\bbase (excess|deficit)\b", r"\blactate\b"],
    ),
}


def _names(entry):
    return [entry["test"], *entry.get("aliases", [])]


def detect_panel(order_text):
    """Return the panel name if the order asks for a whole panel, else None."""
    for panel, (order_re, _) in PANELS.items():
        if re.search(order_re, order_text, re.I):
            return panel
    return None


def panel_components(panel, registry):
    """Registry entries that are components of `panel`, in registry order."""
    _, comp_res = PANELS[panel]
    hits = []
    for entry in registry:
        names = _names(entry)
        if any(NON_BLOOD.search(n) for n in names):
            continue
        if any(re.search(rx, n, re.I) for rx in comp_res for n in names):
            hits.append(entry)
    return hits


def panel_fallback(order_text, registry):
    """Call this when the clerk returned not_available.

    Returns None if the order is not a panel or no component exists in the registry;
    otherwise a dict the caller can show to the doctor.
    """
    panel = detect_panel(order_text)
    if not panel:
        return None
    hits = panel_components(panel, registry)
    if not hits:
        return None
    lines = [f"{e['test']}: {e['result']}" for e in hits]
    return {
        "status": "partial",
        "matched": [e["test"] for e in hits],
        "result": (f"Of the requested '{order_text}', only the following components are reported; "
                   f"no other component is available for this patient.\n    " + "\n    ".join(lines)),
    }


if __name__ == "__main__":
    # The PMC1910601 case: FBC was answered not_available although WBC is in the registry.
    registry = [
        {"test": "White-cell count", "aliases": ["WBC", "white blood cell count", "leukocyte count"], "result": "9130/μL"},
        {"test": "Liver function tests", "aliases": ["LFTs"], "result": "Normal"},
        {"test": "Renal function tests", "aliases": ["RFTs", "BUN and creatinine"], "result": "Normal"},
        {"test": "Serum protein electrophoresis", "aliases": ["SPEP"], "result": "No monoclonal bands"},
        {"test": "Bone marrow flow cytometry", "aliases": [], "result": "No monoclonal B-cells"},
    ]
    for order in ["Full blood count", "Serum calcium", "Electrolytes", "Mammography"]:
        print(order, "->", panel_fallback(order, registry))