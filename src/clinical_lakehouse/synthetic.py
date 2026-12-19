"""Seeded synthetic clinical data generator.

All data is synthetic: invented patients, template notes, and fake
identifiers. The generator also injects known data-quality faults (missing
encounter types, malformed dates, duplicates, PHI-like tokens) so the
quality checks and the DQ agent have real work to do, and it records
ground-truth entities for the evaluation harness.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

# Synthetic clinical vocabulary: (label, ICD-10-like code, note phrases, negated phrases)
DIAGNOSES = [
    ("Hypertension", "I10", ["hypertension", "HTN", "elevated blood pressure"], ["denies hypertension"]),
    ("Type 2 diabetes", "E11.9", ["type 2 diabetes", "DM2", "diabetes mellitus"], ["no history of diabetes"]),
    ("Asthma", "J45.9", ["asthma", "reactive airway disease"], ["denies asthma"]),
    ("Chest pain", "R07.9", ["chest pain", "chest discomfort"], ["denies chest pain", "no chest pain"]),
    ("Heart failure", "I50.9", ["heart failure", "HF"], ["no signs of heart failure"]),
    ("Pneumonia", "J18.9", ["pneumonia", "community-acquired pneumonia"], ["no pneumonia"]),
    ("Anemia", "D64.9", ["anemia", "low hemoglobin"], ["denies anemia"]),
    ("Chronic kidney disease", "N18.9", ["chronic kidney disease", "CKD"], ["no CKD"]),
]

MEDICATIONS = [
    ("lisinopril", [5, 10, 20]),
    ("metformin", [500, 850, 1000]),
    ("albuterol", [90]),
    ("furosemide", [20, 40]),
    ("amoxicillin", [250, 500]),
    ("ferrous sulfate", [325]),
    ("atorvastatin", [10, 20, 40]),
    ("insulin glargine", [10, 20]),
]

LABS = [
    ("HbA1c", "%", (5.0, 10.5)),
    ("creatinine", "mg/dL", (0.5, 3.2)),
    ("hemoglobin", "g/dL", (8.0, 16.5)),
    ("sodium", "mmol/L", (128, 148)),
    ("BNP", "pg/mL", (40, 1800)),
]

# Paraphrases the generator sometimes uses that are NOT in the extractor's
# phrase vocabulary — they keep the eval honest (recall < 1.0) instead of
# rewarding a shared closed vocabulary.
PARAPHRASES = {
    "I10": "blood pressure running high",
    "J45.9": "wheezy chest",
    "J18.9": "lung infection",
    "D64.9": "iron-deficiency picture",
    "E11.9": "sugar diabetes",
}

DEPARTMENTS = ["cardiology", "internal medicine", "pulmonology", "nephrology", "primary care"]
ENCOUNTER_TYPES = ["inpatient", "outpatient", "emergency", "telehealth"]
FAKE_NAMES = ["Jordan Example", "Casey Sample", "Robin Demo", "Alex Placeholder"]


@dataclass
class SyntheticDataset:
    encounters: list[dict]  # raw bronze rows (dates as strings, some malformed)
    notes: list[dict]
    ground_truth: list[dict]


def generate(seed: int = 42, n_encounters: int = 240) -> SyntheticDataset:
    rng = random.Random(seed)
    encounters: list[dict] = []
    notes: list[dict] = []
    truth: list[dict] = []

    for i in range(n_encounters):
        enc_id = f"ENC-{i:04d}"
        patient_id = f"SYN-P-{i % 80:04d}"
        # Dates: mostly ISO, ~5% malformed, ~4% US format
        roll = rng.random()
        if roll < 0.05:
            enc_date = "2026-13-40"  # impossible date -> silver quarantine
        elif roll < 0.09:
            enc_date = f"{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}/2026"
        else:
            enc_date = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        enc_type = rng.choice(ENCOUNTER_TYPES)
        if rng.random() < 0.08:
            enc_type = ""  # missing -> DQ check + agent imputation
        encounters.append(
            {
                "encounter_id": enc_id,
                "patient_id": patient_id,
                "encounter_date": enc_date,
                "encounter_type": enc_type,
                "department": rng.choice(DEPARTMENTS),
                "attending_id": f"CLIN-{rng.randint(1, 12):02d}",
            }
        )
        # ~3% exact duplicates of the previous row
        if i > 0 and rng.random() < 0.03:
            encounters.append(dict(encounters[-2]))

        note_id = f"NOTE-{i:04d}"
        n_dx = rng.randint(1, 3)
        chosen = rng.sample(DIAGNOSES, n_dx)
        positive_codes: list[str] = []
        sentences: list[str] = []
        for label, code, phrases, neg_phrases in chosen:
            if rng.random() < 0.25:
                sentences.append(f"Patient {rng.choice(neg_phrases)}.")
            else:
                if code in PARAPHRASES and rng.random() < 0.35:
                    sentences.append(f"Assessment: {PARAPHRASES[code]}.")
                else:
                    sentences.append(f"Assessment: {rng.choice(phrases)}.")
                positive_codes.append(code)

        meds = rng.sample(MEDICATIONS, rng.randint(0, 3))
        med_names: list[str] = []
        for name, doses in meds:
            sentences.append(f"Continue {name} {rng.choice(doses)} mg daily.")
            med_names.append(name)

        labs = rng.sample(LABS, rng.randint(1, 3))
        lab_names: list[str] = []
        for test, unit, (lo, hi) in labs:
            value = round(rng.uniform(lo, hi), 1)
            sentences.append(f"{test} {value} {unit}.")
            lab_names.append(test)

        rng.shuffle(sentences)
        text = " ".join(sentences)
        # ~6% of notes carry PHI-like tokens that redaction must remove
        if rng.random() < 0.06:
            text += (
                f" Contact: {rng.choice(FAKE_NAMES)}, MRN SYN-{rng.randint(100000, 999999)},"
                f" phone 555-{rng.randint(100, 999)}-{rng.randint(1000, 9999)},"
                f" email patient{i}@example.invalid."
            )
        notes.append(
            {
                "note_id": note_id,
                "encounter_id": enc_id,
                "note_text": text,
                "author_id": f"CLIN-{rng.randint(1, 12):02d}",
            }
        )
        truth.append(
            {
                "note_id": note_id,
                "diagnoses": sorted(positive_codes),
                "medications": sorted(med_names),
                "labs": sorted(lab_names),
            }
        )

    return SyntheticDataset(encounters=encounters, notes=notes, ground_truth=truth)
