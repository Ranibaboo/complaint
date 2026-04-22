"""
src/data_generator.py - Generates realistic synthetic complaint & officer data for training.
"""

import random
import uuid
from datetime import datetime, timedelta
from typing import List, Tuple
import pandas as pd
import numpy as np
from src.schemas import (
    ComplaintRecord, Officer, Department, Priority,
    OfficerAvailability, Location
)

random.seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# Complaint templates (multilingual)
# ─────────────────────────────────────────────

COMPLAINT_TEMPLATES = {
    "Water & Sanitation": {
        "texts": [
            "The water supply has been cut off in our area for three days. Residents are suffering.",
            "There is a major pipe burst on Main Street flooding the road.",
            "Drinking water supplied to our colony is brown and smells foul.",
            "ଆମାରେ ପାନୀ ନାଇ, ଦୟା 3 ଦିନ ରୁ ପାନୀ ଆସୁ ନାହି।",  # Odia: No water in our area, no water for 3 days
            "हमारे इलाके में पिछले दो दिनों से पानी नहीं आ रहा है।",  # Hindi
            "Sewage is overflowing onto the street near the market area.",
            "Water meter readings are incorrect, bills are extremely high.",
            "پانی کی سپلائی ہمارے علاقے میں بند ہے۔",  # Urdu
        ],
        "priority_weights": [0.2, 0.5, 0.3],   # Low, Med, High
        "eta_range": (1, 14),
    },
    "Electricity": {
        "texts": [
            "Power outage in sector 7 for past 6 hours with no restoration ETA.",
            "Street lights are not working on the highway, causing accidents.",
            "We are receiving extremely high voltage which damaged our appliances.",
            "Il n'y a pas d'électricité dans notre immeuble depuis hier soir.",  # French
            "हमारी कॉलोनी में बिजली नहीं है, लोगों को बहुत परेशानी हो रही है।",  # Hindi
            "Transformer caught fire near residential area, immediate attention needed.",
            "Electricity bill is doubled this month without any prior notice.",
            "Wirings exposed near the school playground posing safety risk.",
        ],
        "priority_weights": [0.15, 0.45, 0.4],
        "eta_range": (1, 10),
    },
    "Roads & Infrastructure": {
        "texts": [
            "Large pothole on the main road causing accidents and traffic jams.",
            "Bridge on river road is damaged and unsafe for heavy vehicles.",
            "Footpath near school is completely broken, children are at risk.",
            "La route principale est pleine de nids-de-poule dangereux.",  # French
            "मुख्य सड़क पर बड़े-बड़े गड्ढे हैं, कई दुर्घटनाएं हो चुकी हैं।",  # Hindi
            "Construction debris blocking road for over two weeks.",
            "Road signs are missing near the highway intersection.",
            "Flood water still on road after 5 days of rain.",
        ],
        "priority_weights": [0.25, 0.45, 0.3],
        "eta_range": (3, 30),
    },
    "Health Services": {
        "texts": [
            "The community health center has been closed for a week with no notice.",
            "No doctors available at government hospital for emergency cases.",
            "Dengue outbreak suspected in our locality, need fumigation immediately.",
            "Le dispensaire local est fermé depuis une semaine.",  # French
            "सरकारी अस्पताल में डॉक्टर नहीं हैं, मरीज परेशान हैं।",  # Hindi
            "Expired medicines being distributed at government dispensary.",
            "Ambulance service is not responding in our area.",
            "ہمارے علاقے میں ہیضے کی وبا پھیل رہی ہے۔",  # Urdu
        ],
        "priority_weights": [0.1, 0.4, 0.5],
        "eta_range": (1, 7),
    },
    "Environment": {
        "texts": [
            "Illegal garbage dumping near the river is causing serious pollution.",
            "Factory is releasing black smoke causing air pollution.",
            "Chemical waste being dumped into the lake by a factory.",
            "Des déchets industriels polluent la rivière locale.",  # French
            "कारखाने से निकलने वाला धुआं हमारे स्वास्थ्य को नुकसान पहुंचा रहा है।",  # Hindi
            "Tree cutting in protected forest area spotted.",
            "Noise pollution from construction site exceeds limits.",
        ],
        "priority_weights": [0.2, 0.5, 0.3],
        "eta_range": (2, 21),
    },
    "Taxation": {
        "texts": [
            "Property tax assessment is wrong, my house is classified incorrectly.",
            "Tax payment receipt not received after two months.",
            "Double taxation notice received for same property.",
            "La taxe foncière a été calculée incorrectement pour ma maison.",  # French
            "मेरी संपत्ति पर गलत कर लगाया गया है।",  # Hindi
            "GST refund not processed for past 6 months.",
        ],
        "priority_weights": [0.4, 0.45, 0.15],
        "eta_range": (5, 45),
    },
    "Public Safety": {
        "texts": [
            "Stray dogs attack children near the school every morning.",
            "Illegal liquor shop operating near residential area.",
            "Street crime increased significantly in our neighborhood.",
            "Des chiens errants attaquent les passants dans notre quartier.",  # French
            "हमारे मोहल्ले में अवैध शराब की दुकान चल रही है।",  # Hindi
            "Suspicious activity reported near the abandoned warehouse.",
            "CCTV cameras in public park not working for months.",
        ],
        "priority_weights": [0.15, 0.4, 0.45],
        "eta_range": (1, 14),
    },
    "Housing": {
        "texts": [
            "Landlord has illegally occupied common area of the building.",
            "Government housing allotment was fraudulently transferred.",
            "Construction of building violating safety norms.",
            "Le propriétaire refuse de nous remettre les clés du logement.",  # French
            "सरकारी मकान का आवंटन गलत तरीके से किया गया।",  # Hindi
            "Encroachment on public land near our society.",
        ],
        "priority_weights": [0.3, 0.5, 0.2],
        "eta_range": (7, 60),
    },
}

OFFICER_NAMES = [
    "Rajesh Kumar", "Priya Sharma", "Amit Singh", "Sunita Verma", "Vikram Patel",
    "Anita Nair", "Suresh Gupta", "Meena Joshi", "Arjun Reddy", "Kavitha Rao",
    "Pierre Dupont", "Marie Leclerc", "Jean-Paul Martin", "Sophie Bernard",
    "Mohammed Al-Farsi", "Fatima Hassan", "Omar Abdullah",
    "Carlos Mendez", "Ana Lopez", "Roberto Silva",
]

DISTRICTS = ["North", "South", "East", "West", "Central", "Suburban"]


def generate_officers(n: int = 30) -> List[Officer]:
    """Generate synthetic officers with realistic profiles."""
    officers = []
    departments = list(COMPLAINT_TEMPLATES.keys())

    for i in range(n):
        dept_name = random.choice(departments)
        dept = Department(dept_name)
        name = random.choice(OFFICER_NAMES) + f" ({i+1})"
        district = random.choice(DISTRICTS)

        skill_map = {
            "Water & Sanitation": ["pipe repair", "water quality", "sewage management", "infrastructure"],
            "Electricity": ["power systems", "transformer repair", "electrical safety", "grid management"],
            "Roads & Infrastructure": ["road construction", "bridge inspection", "traffic management"],
            "Health Services": ["public health", "epidemic control", "medical administration"],
            "Environment": ["pollution control", "waste management", "environmental law"],
            "Taxation": ["tax assessment", "property valuation", "financial compliance"],
            "Public Safety": ["law enforcement", "crowd control", "security management"],
            "Housing": ["building inspection", "land records", "housing policy"],
        }

        officer = Officer(
            officer_id=f"OFF-{i+1:03d}",
            name=name,
            department=dept,
            skills=skill_map.get(dept_name, ["administration"])[:random.randint(2, 4)],
            expertise_keywords=skill_map.get(dept_name, ["general"])[:random.randint(2, 3)],
            location=Location(district=district, city="Metro City", state="State"),
            availability=random.choices(
                list(OfficerAvailability),
                weights=[0.6, 0.25, 0.1, 0.05]
            )[0],
            active_complaints=random.randint(0, 8),
            max_complaints=random.randint(8, 15),
            avg_resolution_days=round(random.uniform(2.0, 20.0), 1),
            success_rate=round(random.uniform(0.7, 0.98), 2),
            languages=random.sample(["en", "hi", "fr", "ur", "te", "ta"], k=random.randint(1, 3)),
        )
        officers.append(officer)
    return officers


def generate_complaints(n: int = 500) -> List[ComplaintRecord]:
    """Generate synthetic complaint records with labels."""
    records = []
    departments = list(COMPLAINT_TEMPLATES.keys())
    base_time = datetime.utcnow() - timedelta(days=365)

    priority_map = {"Low": 0, "Medium": 1, "High": 2}

    for i in range(n):
        dept = random.choice(departments)
        tmpl = COMPLAINT_TEMPLATES[dept]
        text = random.choice(tmpl["texts"])
        priority = random.choices(
            ["Low", "Medium", "High"],
            weights=tmpl["priority_weights"]
        )[0]

        # ETA correlates with priority (High → shorter resolution expected)
        eta_min, eta_max = tmpl["eta_range"]
        p_factor = {"Low": 1.2, "Medium": 1.0, "High": 0.6}[priority]
        eta = round(random.uniform(eta_min * p_factor, eta_max * p_factor), 1)
        eta = max(1.0, min(90.0, eta))

        timestamp = base_time + timedelta(
            days=random.randint(0, 365),
            hours=random.randint(0, 23),
        )

        record = ComplaintRecord(
            complaint_id=f"CMP-{i+1:05d}",
            text=text,
            timestamp=timestamp,
            category=dept,
            location=Location(
                district=random.choice(DISTRICTS),
                city="Metro City",
                state="State"
            ),
            status=random.choice(["Resolved", "Closed"]),
            true_priority=Priority(priority),
            true_eta_days=eta,
            actual_resolution_days=round(eta * random.uniform(0.8, 1.3), 1),
            feedback_score=random.randint(2, 5),
        )
        records.append(record)
    return records


def records_to_dataframe(records: List[ComplaintRecord]) -> pd.DataFrame:
    """Convert complaint records to a flat DataFrame for ML training."""
    rows = []
    for r in records:
        rows.append({
            "complaint_id": r.complaint_id,
            "text": r.text,
            "category": r.category,
            "language": r.language or "en",
            "timestamp": r.timestamp,
            "district": r.location.district if r.location else None,
            "true_priority": r.true_priority.value if r.true_priority else None,
            "true_eta_days": r.true_eta_days,
            "actual_resolution_days": r.actual_resolution_days,
            "feedback_score": r.feedback_score,
        })
    return pd.DataFrame(rows)