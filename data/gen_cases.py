"""Generate synthetic PA requests whose gold labels are known BY CONSTRUCTION.

Each criterion has text templates per variant; we pick the variant first, then render the note.
Usage: python data/gen_cases.py --per-service 12 --seed 7
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clinagent.config import CASES_PATH  # noqa: E402
from clinagent.criteria import CRITERIA, decide  # noqa: E402

M, N, X = "met", "not_met", "missing"

# criterion -> variant -> (status, template(rng) -> str)
T = {
    "cpap": {
        "face_to_face_eval": {
            "met": (M, lambda r: f"Seen in sleep clinic {r.randint(2, 8)} weeks ago for a face-to-face evaluation of loud snoring and witnessed apneas."),
            "missing": (X, lambda r: ""),
        },
        "ahi_threshold": {
            "met": (M, lambda r: f"Home sleep apnea test: AHI {r.randint(15, 48)} events/hour."),
            "exception": (M, lambda r: f"In-lab polysomnography: AHI {r.randint(6, 13)} events/hour. Epworth score 15 with excessive daytime sleepiness; history of hypertension."),
            "near": (N, lambda r: "Home sleep apnea test: AHI 14 events/hour. Denies daytime sleepiness; no hypertension, stroke, or mood disorder."),
            "not_met": (N, lambda r: f"Home sleep apnea test: AHI {r.randint(1, 4)} events/hour."),
            "missing": (X, lambda r: "Sleep study has been ordered; results pending."),
        },
    },
    "home_oxygen": {
        "qualifying_diagnosis": {
            "met": (M, lambda r: r.choice(["History of severe COPD (GOLD 3).", "Diagnosis of interstitial lung disease."])),
            "missing": (X, lambda r: ""),
        },
        "qualifying_test": {
            "met": (M, lambda r: r.choice([f"Resting SpO2 {r.randint(84, 88)}% on room air.", f"ABG on room air at rest: PaO2 {r.randint(45, 55)} mm Hg."])),
            "near": (N, lambda r: "Resting SpO2 89% on room air."),
            "not_met": (N, lambda r: f"Resting SpO2 {r.randint(92, 97)}% on room air."),
            "missing": (X, lambda r: "Oximetry to be scheduled at next visit."),
        },
    },
    "mri_lumbar": {
        "clinical_exam": {
            "met": (M, lambda r: "Neuro exam: positive straight-leg raise on the left, reflexes 2+ and symmetric, strength 5/5."),
            "missing": (X, lambda r: ""),
        },
        "conservative_therapy_or_red_flag": {
            "met": (M, lambda r: f"Completed {r.randint(6, 10)} weeks of physical therapy and NSAIDs without improvement."),
            "exception": (M, lambda r: "Symptoms began 5 days ago with new urinary retention and saddle anesthesia."),
            "near": (N, lambda r: "Completed 5 weeks of physical therapy; no red-flag symptoms."),
            "not_met": (N, lambda r: f"Low back pain for {r.randint(1, 3)} weeks; no therapy tried yet; no red-flag symptoms."),
            "missing": (X, lambda r: "Low back pain radiating to left leg."),
        },
    },
    "glp1_weight": {
        "bmi_threshold": {
            "met": (M, lambda r: f"BMI {r.uniform(30.5, 41):.1f}."),
            "exception": (M, lambda r: f"BMI {r.uniform(27.2, 29.6):.1f} with type 2 diabetes."),
            "near": (N, lambda r: "BMI 29.8; no hypertension, dyslipidemia, diabetes, or sleep apnea."),
            "not_met": (N, lambda r: f"BMI {r.uniform(24, 26.5):.1f}."),
            "missing": (X, lambda r: ""),
        },
        "lifestyle_program": {
            "met": (M, lambda r: "Enrolled in a dietitian-supervised reduced-calorie diet and exercise program for 6 months."),
            "missing": (X, lambda r: ""),
        },
        "no_contraindication": {
            "met": (M, lambda r: "No personal or family history of medullary thyroid carcinoma or MEN2."),
            "not_met": (N, lambda r: "Mother had MEN2."),
            "missing": (X, lambda r: ""),
        },
    },
}
ORDERS = {"cpap": "E0601 CPAP device", "home_oxygen": "E1390 oxygen concentrator",
          "mri_lumbar": "72148 MRI lumbar spine without contrast", "glp1_weight": "semaglutide 2.4 mg weekly"}
FILLER = ["Vitals otherwise stable.", "Medications reviewed.", "Patient agrees with plan.", "No known drug allergies."]
MIX = ["clean"] * 5 + ["missing"] * 2 + ["near"] * 2 + ["not_met", "exception", "exception"]


def make_case(service, difficulty, rng, idx):
    crit = T[service]
    variants = {k: "met" for k in crit}
    if difficulty != "clean":
        options = [k for k in crit if difficulty in crit[k]]
        if not options:
            difficulty = "clean"
        else:
            variants[rng.choice(options)] = difficulty
    statuses, lines = {}, []
    for k, v in variants.items():
        st, fn = crit[k][v]
        statuses[k] = st
        if txt := fn(rng):
            lines.append(txt)
    lines += rng.sample(FILLER, 2)
    rng.shuffle(lines)
    age, sex = rng.randint(32, 80), rng.choice(["M", "F"])
    note = f"Patient SYN-{idx:04d}, {age}{sex}. " + " ".join(lines)
    return {"case_id": f"{service}-{idx:03d}", "service": service, "difficulty": difficulty,
            "order": ORDERS[service], "note": note, "gold_criteria": statuses, "gold_decision": decide(statuses)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-service", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng, cases, i = random.Random(a.seed), [], 0
    assert set(T) == set(CRITERIA)
    for svc in CRITERIA:
        for j in range(a.per_service):
            i += 1
            cases.append(make_case(svc, MIX[j % len(MIX)], rng, i))
    CASES_PATH.write_text("\n".join(json.dumps(c) for c in cases))
    from collections import Counter
    print(f"wrote {len(cases)} cases -> {CASES_PATH}")
    print(Counter(c["gold_decision"] for c in cases), Counter(c["difficulty"] for c in cases))


if __name__ == "__main__":
    main()
