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
# Complaint templates with variations (multilingual, synonyms)
# ─────────────────────────────────────────────

COMPLAINT_TEMPLATES = {
    "Water & Sanitation": {
        "texts": [
            # Original variations
            "The water supply has been cut off in our area for three days. Residents are suffering.",
            "There is a major pipe burst on Main Street flooding the road.",
            "Drinking water supplied to our colony is brown and smells foul.",
            # Synonyms/variations - Same meaning, different words
            "No water supply in our locality for the past 72 hours.",
            "Water pipeline burst on main road causing severe flooding.",
            "Tap water is discolored and has foul odor in our apartment complex.",
            # More variations
            "Water main rupture in our neighborhood, road is waterlogged.",
            "Our area has no running water since yesterday.",
            "Tap water color is brown and smells bad since last week.",
            "Low water pressure in our taps for past few days.",
            "Water meter faulty resulting in huge bills.",
            # Multilingual
            "ଆମାରେ ପାନୀ ନାଇ, ଦୟା 3 ଦିନ ରୁ ପାନୀ ଆସୁ ନାହି।",  # Odia
            "हमारे इलाके में पिछले दिनों से पानी नहीं आ रहा है।",  # Hindi
            "Sewage is overflowing onto the street near the market area.",
            "Garbage pileup causing smell in residential area.",
            "Drainage blocked near our house, water stagnates.",
            # Formal variations
            "We request immediate attention to water supply disruption in Sector 15.",
            "URGENT: Water pipeline leakage reported on Street 5.",
        ],
        "priority_weights": [0.2, 0.5, 0.3],
        "eta_range": (1, 14),
    },
    "Electricity": {
        "texts": [
            "Power outage in sector 7 for past 6 hours with no restoration ETA.",
            "Street lights are not working on the highway, causing accidents.",
            "We are receiving extremely high voltage which damaged our appliances.",
            # Synonyms
            "No electricity in our colony since morning.",
            "Road lights not functional on Highway 1, accidents reported.",
            "Voltage fluctuation destroyed home appliances.",
            # More variations
            "Frequent power cuts daily in our area.",
            "Streetlight out of order at main intersection.",
            "Earthing issue at electric pole near park.",
            "Transformer overheating sparks at night.",
            "Wiring exposed near school, safety hazard.",
            "Load shedding affecting daily life.",
            # Multilingual
            "हमारी कॉलोनी में बिजली नहीं है।",  # Hindi
            "Il n'y a pas d'électricité dans notre immeuble.",  # French
            "Electricity bill double this month without notice.",
            "No generator backup in our area during outage.",
            # Formal
            "URGENT: Transformer fire reported near residential zone.",
        ],
        "priority_weights": [0.15, 0.45, 0.4],
        "eta_range": (1, 10),
    },
    "Roads & Infrastructure": {
        "texts": [
            "Large pothole on the main road causing accidents and traffic jams.",
            "Bridge on river road is damaged and unsafe for heavy vehicles.",
            "Footpath near school is completely broken, children are at risk.",
            # Synonyms
            "Deep crater on highway causing vehicle damage.",
            "Flyover structure cracked, unsafe for vehicles.",
            "Pedestrian walkway damaged near educational institution.",
            # More variations
            "Road surface deteriorated after monsoon.",
            "Culvert collapsed near market area.",
            "Traffic signal not working at busy junction.",
            "Road markings completely faded.",
            "Speed breaker needed near hospital.",
            "Construction material blocking lane.",
            "Road dug up, no warning sign.",
            # Multilingual
            "मुख्य सड़क पर गड्ढे हैं।",  # Hindi
            "La route a des nids-de-poule.",  # French
            "Bridge railings missing, safety risk.",
            "Footpath tiles broken near metro station.",
            # Formal
            "URGENT: Road collapse reported on NH-48.",
        ],
        "priority_weights": [0.25, 0.45, 0.3],
        "eta_range": (3, 30),
    },
    "Health Services": {
        "texts": [
            "The community health center has been closed for a week with no notice.",
            "No doctors available at government hospital for emergency cases.",
            "Dengue outbreak suspected in our locality, need fumigation immediately.",
            # Synonyms
            "Primary health center non-functional for past days.",
            "Medical staff absent from govt hospital emergency.",
            "Mosquito-borne disease spread feared in area.",
            # More variations
            "Government clinic shut without information.",
            "No physician available at primary health center.",
            "Stagnant water breeding mosquitoes.",
            "Expired medicines at government dispensary.",
            "Ambulance not reachable in our locality.",
            "Medical camp needed in our area.",
            # Multilingual
            "सरकारी अस्पताल में डॉक्टर नहीं हैं।",  # Hindi
            "Le dispensaire est fermé.",  # French
            "Hospital waste dumped illegally nearby.",
            "Health report pending for review.",
            # Formal
            "URGENT: Epidemic control needed immediately.",
        ],
        "priority_weights": [0.1, 0.4, 0.5],
        "eta_range": (1, 7),
    },
    "Environment": {
        "texts": [
            "Illegal garbage dumping near the river is causing serious pollution.",
            "Factory is releasing black smoke causing air pollution.",
            "Chemical waste being dumped into the lake by a factory.",
            # Synonyms
            "Waste dumped in riverbed polluting water.",
            "Factory smokestack emitting dark plumes.",
            "Toxic industrial waste in water body.",
            # More variations
            "Garbage collection not done for days.",
            "Air quality poor due to industrial smoke.",
            "Dead fish in polluted lake.",
            "Tree cutting in protected zone.",
            "Noise from construction exceeding limits.",
            "Illegal encroachment in public park.",
            # Multilingual
            "कारखाने का धुआं हमारे इलाके में।",  # Hindi
            "Des déchets polluent la rivière.",  # French
            "Hawker blocking road, causing nuisance.",
            "Park invaded by illegal vendors.",
            # Formal
            "URGENT: Pollution control needed.",
        ],
        "priority_weights": [0.2, 0.5, 0.3],
        "eta_range": (2, 21),
    },
    "Municipal Administration": {
        "texts": [
            "Property tax assessment is wrong, my house is classified incorrectly.",
            "Tax payment receipt not received after two months.",
            "Building name board faded, address not visible.",
            # Synonyms
            "Property tax calculation seems erroneous.",
            "Tax receipt not received despite payment.",
            "Street signboard worn out, difficult to locate address.",
            # More variations
            "Tax notice discrepancy needs resolution.",
            "GST refund pending for months.",
            "Nameplate of building barely visible.",
            "Park bench broken, needs replacement.",
            "Dustbin capacity insufficient in area.",
            "Need more public benches in park.",
            # Multilingual
            "मेरी संपत्ति पर गलत कर लगाया गया।",  # Hindi
            "La taxe foncière est incorrecte.",  # French
            "Certificate application pending since weeks.",
            "RTI query not responded.",
        ],
        "priority_weights": [0.4, 0.45, 0.15],
        "eta_range": (5, 45),
    },
    "Public Safety": {
        "texts": [
            "Stray dogs attack children near the school every morning.",
            "Illegal liquor shop operating near residential area.",
            "Street crime increased significantly in our neighborhood.",
            # Synonyms
            "Dogs roaming attack kids walking to school.",
            "Unauthorized alcohol shop near residential zone.",
            "Theft incidents rose in our area.",
            # More variations
            "Stray animal menace near playground.",
            "Vending without permit causing obstruction.",
            "Vandalism reported in public park.",
            "Suspicious individuals near school.",
            "CCTV in area non-functional.",
            "Street light out, feel unsafe.",
            # Multilingual
            "हमारे मोहल्ले में अवैध शराब।",  # Hindi
            "Des chiens errants attaquent.",  # French
            "Accident at intersection needs traffic cop.",
            "Crowd gathering causing noise.",
        ],
        "priority_weights": [0.15, 0.4, 0.45],
        "eta_range": (1, 14),
    },
    "Fire Services": {
        "texts": [
            "Fire broke out in local market, shops are burning.",
            "Building fire alarm triggered, no response yet.",
            "Kitchen gas leak in residential building.",
            # Synonyms
            "Fire incident reported in marketplace.",
            "Smoke detected in apartment building.",
            "Gas cylinder leak in residential area.",
            # More variations
            "Electrical fire in commercial complex.",
            "Fire extinguisher expired in building.",
            "Burnt food causing smoke alarm.",
            "Fire escape route blocked.",
            "No fire drill conducted in years.",
            # Multilingual
            "बिल्डिंग में आग लग गई।",  # Hindi
            "Un incendie s'est déclaré.",  # French
            "Fire safety audit needed for building.",
            "Smoke from nearby factory.",
        ],
        "priority_weights": [0.05, 0.25, 0.7],
        "eta_range": (1, 5),
    },
    "Emergency Services": {
        "texts": [
            "Serious road accident on highway, people injured.",
            "Ambulance stuck in traffic, patient critical.",
            "Collapse of old building, people trapped.",
            # Synonyms
            "Major traffic collision reported on highway.",
            "Medical van delayed in traffic jam.",
            "Structural collapse, casualties feared.",
            # More variations
            "Multi-vehicle accident on expressway.",
            "Paramedics unreachable due to congestion.",
            "Wall collapse incident reported.",
            "Rescue operation needed immediately.",
            "Casualties reported from incident.",
            # Multilingual
            "सड़क दुर्घटना में कई घायल।",  # Hindi
            "Un accident de la route s'est produite.",  # French
            "Medical emergency needs rapid response.",
            "Victim needs immediate evacuation.",
        ],
        "priority_weights": [0.05, 0.2, 0.75],
        "eta_range": (1, 3),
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

        # Detailed skill maps with expertise keywords
        skill_map = {
            "Water & Sanitation": {
                "skills": [
                    "pipeline repair and maintenance",
                    "water quality testing and treatment",
                    "sewage system management",
                    "infrastructure inspection",
                    "meter reading and billing",
                    "drainage maintenance",
                    "water supply restoration",
                ],
                "expertise": [
                    "pipe burst emergency",
                    "low pressure issues",
                    "water contamination",
                    "sewage overflow",
                    "leak detection",
                    "tanker water supply",
                ]
            },
            "Electricity": {
                "skills": [
                    "power system repair",
                    "transformer maintenance",
                    "electrical safety inspection",
                    "grid management",
                    "meter installation",
                    "wire repair",
                    "street light maintenance",
                ],
                "expertise": [
                    "power outage restoration",
                    "voltage fluctuation",
                    "transformer failure",
                    "electrical fire",
                    "wire short circuit",
                    "load shedding",
                ]
            },
            "Roads & Infrastructure": {
                "skills": [
                    "road construction and repair",
                    "bridge inspection",
                    "traffic management",
                    "pothole repair",
                    "signage maintenance",
                    "drainage installation",
                    "footpath repair",
                ],
                "expertise": [
                    "pothole maintenance",
                    "road collapse",
                    "traffic signal repair",
                    "bridge inspection",
                    "road flooding",
                    "speed breaker installation",
                ]
            },
            "Health Services": {
                "skills": [
                    "public health administration",
                    "epidemic control",
                    "medical facility management",
                    "vaccination drives",
                    "sanitation inspection",
                    "hospital coordination",
                    "disease surveillance",
                ],
                "expertise": [
                    "disease outbreak",
                    "mosquito control",
                    "hospital availability",
                    "medicine supply",
                    "ambulance service",
                    "health camp organization",
                ]
            },
            "Environment": {
                "skills": [
                    "pollution control",
                    "waste management",
                    "environmental law enforcement",
                    "tree preservation",
                    "noise pollution monitoring",
                    "illegal dumping inspection",
                    "park maintenance",
                ],
                "expertise": [
                    "air pollution",
                    "water pollution",
                    "illegal construction",
                    "noise complaint",
                    "tree cutting",
                    "waste management",
                ]
            },
            "Municipal Administration": {
                "skills": [
                    "tax assessment",
                    "property valuation",
                    "certificate issuance",
                    "document verification",
                    "RTI response",
                    "grievance handling",
                    "public inquiry",
                ],
                "expertise": [
                    "property tax",
                    "certificate verification",
                    "application status",
                    "document registration",
                    "GST issues",
                    "RTI queries",
                ]
            },
            "Public Safety": {
                "skills": [
                    "law enforcement",
                    "crowd control",
                    "security management",
                    "crime prevention",
                    "accident response",
                    "traffic control",
                    "emergency response",
                ],
                "expertise": [
                    "stray animal control",
                    "theft prevention",
                    "accident management",
                    "illegal activities",
                    "security audit",
                    "crowd management",
                ]
            },
            "Fire Services": {
                "skills": [
                    "fire fighting",
                    "fire safety inspection",
                    "evacuation management",
                    "hazard assessment",
                    "fire alarm maintenance",
                    "gas leak control",
                    "rescue operations",
                ],
                "expertise": [
                    "building fire",
                    "gas leak emergency",
                    "electrical fire",
                    "fire alarm trigger",
                    "smoke emergency",
                    "evacuation planning",
                ]
            },
            "Emergency Services": {
                "skills": [
                    "emergency response",
                    "rescue operations",
                    "medical evacuation",
                    "accident management",
                    "disaster response",
                    "first aid",
                    "ambulance coordination",
                ],
                "expertise": [
                    "road accident",
                    "building collapse",
                    "medical emergency",
                    "mass casualty",
                    "rescue operation",
                    "emergency evacuation",
                ]
            },
        }

        dept_skills = skill_map.get(dept_name, {"skills": ["general admin"], "expertise": ["general"]})

        officer = Officer(
            officer_id=f"OFF-{i+1:03d}",
            name=name,
            department=dept,
            skills=random.sample(dept_skills["skills"], k=min(3, len(dept_skills["skills"]))),
            expertise_keywords=random.sample(dept_skills["expertise"], k=min(2, len(dept_skills["expertise"]))),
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