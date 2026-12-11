"""Coverage criteria checklists per service.

SIMPLIFIED encodings of public policies, used to make evaluation tractable.
Always verify wording/thresholds against the actual policy PDFs in data/policies/.
"""

CRITERIA = {
    "cpap": {
        "face_to_face_eval": "Face-to-face clinical evaluation documented before the sleep test",
        "ahi_threshold": "Sleep test shows AHI >= 15, or AHI 5-14 with documented symptoms "
                         "(e.g. excessive daytime sleepiness) or comorbidity (e.g. hypertension)",
    },
    "home_oxygen": {
        "qualifying_diagnosis": "Severe lung disease or hypoxia-related condition documented",
        "qualifying_test": "At rest on room air: arterial PaO2 <= 55 mm Hg or SpO2 <= 88%",
    },
    "mri_lumbar": {
        "clinical_exam": "History and neurologic exam documented",
        "conservative_therapy_or_red_flag": ">= 6 weeks of failed conservative therapy, OR a red flag "
                                            "(cauda equina signs, cancer history, infection, progressive deficit)",
    },
    "glp1_weight": {
        "bmi_threshold": "BMI >= 30, or BMI >= 27 with a weight-related comorbidity",
        "lifestyle_program": "Participation in a reduced-calorie diet and exercise program",
        "no_contraindication": "No personal/family history of medullary thyroid carcinoma or MEN2",
    },
}

SERVICES = list(CRITERIA)


def decide(statuses: dict[str, str]) -> str:
    """Gold decision rule: any not_met -> refer to human, any missing -> pend, else approve."""
    vals = statuses.values()
    if "not_met" in vals:
        return "refer"
    if "missing" in vals:
        return "pend"
    return "approve"
