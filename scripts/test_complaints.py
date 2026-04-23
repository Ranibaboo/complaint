"""
Batch Test Script - Test 100 different complaints
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd


TEST_COMPLAINTS = [
    # Water Issues
    {"text": "Water supply cut off for 3 days in our area", "category": "Water", "expected": "Medium"},
    {"text": "No water in entire colony for past one week", "category": "Water", "expected": "High"},
    {"text": "Water pipe burst on main road causing flooding", "category": "Water", "expected": "High"},
    {"text": "Drinking water is brown and smells foul", "category": "Water", "expected": "Medium"},
    {"text": "Sewage water overflowing onto the street", "category": "Water", "expected": "High"},
    {"text": "Water leakage from main pipe for 5 days", "category": "Water", "expected": "Medium"},
    {"text": "Low water pressure in our area", "category": "Water", "expected": "Low"},
    {"text": "Request for water meter replacement", "category": "Water", "expected": "Low"},
    
    # Electricity Issues
    {"text": "Power outage in sector 7 for 8 hours", "category": "Electricity", "expected": "Medium"},
    {"text": "No electricity in residential area since yesterday", "category": "Electricity", "expected": "High"},
    {"text": "Electric pole tilted and dangerous", "category": "Electricity", "expected": "High"},
    {"text": "High voltage damaged all appliances", "category": "Electricity", "expected": "High"},
    {"text": "Street lights not working on main road", "category": "Electricity", "expected": "Medium"},
    {"text": "Transformer caught fire near residential area", "category": "Electricity", "expected": "High"},
    {"text": "Frequent power cuts every day", "category": "Electricity", "expected": "Medium"},
    {"text": "Electric bill is unusually high this month", "category": "Electricity", "expected": "Low"},
    
    # Road Issues
    {"text": "Large pothole on main road causing accidents", "category": "Roads", "expected": "High"},
    {"text": "Bridge damaged and unsafe for vehicles", "category": "Roads", "expected": "High"},
    {"text": "Road caved in after heavy rain", "category": "Roads", "expected": "High"},
    {"text": "Footpath broken near school", "category": "Roads", "expected": "Medium"},
    {"text": "Road signs missing at intersection", "category": "Roads", "expected": "Low"},
    {"text": "Construction debris blocking road for weeks", "category": "Roads", "expected": "Medium"},
    {"text": "Speed breaker needed near school", "category": "Roads", "expected": "Low"},
    {"text": "Street lights not working on highway", "category": "Roads", "expected": "Medium"},
    
    # Health Issues
    {"text": "Dengue outbreak suspected in our locality", "category": "Health", "expected": "High"},
    {"text": "Health center closed with no notice", "category": "Health", "expected": "Medium"},
    {"text": "No doctor available at government hospital", "category": "Health", "expected": "High"},
    {"text": "Expired medicines at dispensary", "category": "Health", "expected": "High"},
    {"text": "Ambulance not responding in emergency", "category": "Health", "expected": "High"},
    {"text": "Need fogging for mosquito control", "category": "Health", "expected": "Medium"},
    {"text": "Hospital waste being dumped illegally", "category": "Health", "expected": "High"},
    {"text": "Request for health camp in our area", "category": "Health", "expected": "Low"},
    
    # Environment Issues
    {"text": "Factory dumping chemical waste in river", "category": "Environment", "expected": "High"},
    {"text": "Black smoke from factory causing pollution", "category": "Environment", "expected": "High"},
    {"text": "Garbage dumped near river bank", "category": "Environment", "expected": "Medium"},
    {"text": "Noise pollution from construction site", "category": "Environment", "expected": "Medium"},
    {"text": "Dead fish in polluted river", "category": "Environment", "expected": "High"},
    {"text": "Tree cutting in protected area", "category": "Environment", "expected": "High"},
    {"text": "Air quality very poor due to pollution", "category": "Environment", "expected": "Medium"},
    {"text": "Request for more trees in park", "category": "Environment", "expected": "Low"},
    
    # Taxation Issues
    {"text": "Property tax assessment is incorrect", "category": "Taxation", "expected": "Medium"},
    {"text": "Tax payment receipt not received", "category": "Taxation", "expected": "Medium"},
    {"text": "Double taxation notice for same property", "category": "Taxation", "expected": "High"},
    {"text": "GST refund pending for 6 months", "category": "Taxation", "expected": "Medium"},
    {"text": "Request for tax exemption certificate", "category": "Taxation", "expected": "Low"},
    {"text": "Property tax calculation error", "category": "Taxation", "expected": "Medium"},
    {"text": "Need tax clearance certificate", "category": "Taxation", "expected": "Low"},
    {"text": "Query about property tax calculation", "category": "Taxation", "expected": "Low"},
    
    # Public Safety
    {"text": "Stray dogs attacking children near school", "category": "Public Safety", "expected": "High"},
    {"text": "Illegal liquor shop near residential area", "category": "Public Safety", "expected": "High"},
    {"text": "Street crime increased in neighborhood", "category": "Public Safety", "expected": "High"},
    {"text": "Suspicious activity near abandoned building", "category": "Public Safety", "expected": "Medium"},
    {"text": "CCTV cameras not working for months", "category": "Public Safety", "expected": "Medium"},
    {"text": "Need more police patrol in area", "category": "Public Safety", "expected": "Medium"},
    {"text": "Street light out - safety concern", "category": "Public Safety", "expected": "Medium"},
    {"text": "Request for safety audit in area", "category": "Public Safety", "expected": "Low"},
    
    # Housing Issues
    {"text": "Landlord occupying common area illegally", "category": "Housing", "expected": "Medium"},
    {"text": "Building construction violating safety norms", "category": "Housing", "expected": "High"},
    {"text": "Government housing allotment transferred illegally", "category": "Housing", "expected": "High"},
    {"text": "Encroachment on public land", "category": "Housing", "expected": "Medium"},
    {"text": "Owner refusing to give flat keys", "category": "Housing", "expected": "Medium"},
    {"text": "Building foundation cracked", "category": "Housing", "expected": "High"},
    {"text": "Request for rent certificate", "category": "Housing", "expected": "Low"},
    {"text": "Need occupancy certificate", "category": "Housing", "expected": "Low"},
    
    # Emergency Cases
    {"text": "Building on fire - people trapped inside!", "category": "Emergency", "expected": "High"},
    {"text": "Gas leak near school - immediate danger!", "category": "Emergency", "expected": "High"},
    {"text": "Bridge collapsed - cars fell into river!", "category": "Emergency", "expected": "High"},
    {"text": "Explosion at factory - multiple injured!", "category": "Emergency", "expected": "High"},
    {"text": "Flood water entering houses!", "category": "Emergency", "expected": "High"},
    {"text": "Wall collapse - child trapped!", "category": "Emergency", "expected": "High"},
    {"text": "Toxic gas leak in residential area!", "category": "Emergency", "expected": "High"},
    {"text": "URGENT medical emergency need ambulance!", "category": "Emergency", "expected": "High"},
    
    # Hindi
    {"text": "हमारे इलाके में पानी नहीं है। तुरंत मदद चाहिए।", "category": "Hindi", "expected": "High"},
    {"text": "पावर कट हो गया है।", "category": "Hindi", "expected": "Medium"},
    {"text": "सड़क पर बड़ा गड्ढा है।", "category": "Hindi", "expected": "Medium"},
    {"text": "डेंगू का प्रकोप है।", "category": "Hindi", "expected": "High"},
    
    # Odia
    {"text": "ଆମାରେ ପାନୀ ନାଇ", "category": "Odia", "expected": "Medium"},
    {"text": "ରାସ୍ତାରେ ଗୁଡ଼ତ", "category": "Odia", "expected": "Medium"},
    
    # Urdu
    {"text": "پانی کی سپلائی بند ہے", "category": "Urdu", "expected": "Medium"},
    {"text": "سرک پر بڑا سوراخ", "category": "Urdu", "expected": "Medium"},
    
    # Edge Cases
    {"text": "", "category": "Empty", "expected": "Low"},
    {"text": "Water", "category": "Short", "expected": "Low"},
    {"text": "Water water water water", "category": "Repetitive", "expected": "Low"},
    {"text": "12345 water issue", "category": "Numeric", "expected": "Low"},
    {"text": "!@#$ water problem", "category": "Special", "expected": "Low"},
    
# Emergency / Critical Cases
{"text": "There is a major fire in the market area, shops are burning and no fire brigade has arrived yet.", "expected": "High"},
{"text": "Electric pole has fallen on the road and wires are sparking, very dangerous for pedestrians.", "expected": "High"},
{"text": "Water pipeline burst and the entire street is flooded since morning.", "expected": "High"},
{"text": "Sewage water overflowing into homes, strong smell and health risk.", "expected": "High"},
{"text": "Road accident happened near highway, injured people need immediate help.", "expected": "High"},

# Medium Priority
{"text": "Street lights are not working in our colony for the past 3 days.", "expected": "Medium"},
{"text": "Garbage has not been collected in our area for a week.", "expected": "Medium"},
{"text": "There is a pothole on the main road causing traffic issues.", "expected": "Medium"},
{"text": "Water supply is irregular, only coming for 10 minutes daily.", "expected": "Medium"},
{"text": "Public park lights are broken and area feels unsafe at night.", "expected": "Medium"},

# Low Priority / Requests
{"text": "Need repainting of park benches, they look worn out.", "expected": "Low"},
{"text": "Request to install more dustbins in the area.", "expected": "Low"},
{"text": "Street name board is faded and hard to read.", "expected": "Low"},
{"text": "Footpath tiles are slightly damaged but still usable.", "expected": "Low"},
{"text": "Suggestion to plant more trees along the road.", "expected": "Low"},

# Hinglish / Informal
{"text": "Paani supply bilkul nahi aa raha 2 din se, please check.", "expected": "Medium"},
{"text": "Street light kaam nahi kar raha hai raat ko andhera rehta hai.", "expected": "Medium"},
{"text": "Kachra bahut jama ho gaya hai colony mein, safai nahi ho rahi.", "expected": "Medium"},
{"text": "Bijli ka wire loose hai, kabhi bhi gir sakta hai.", "expected": "High"},
{"text": "Road pe bada gadda hai, gaadi chalana mushkil hai.", "expected": "Medium"},

# Audio-like / Spoken Style
{"text": "Hello sir, I want to report that there is water leakage near my house since yesterday.", "expected": "Medium"},
{"text": "Yeah so basically the garbage truck has not come for like five days now.", "expected": "Medium"},
{"text": "There is a broken street light right outside my building, it is completely dark.", "expected": "Medium"},
{"text": "I think there is some issue with drainage, water is stuck and smells bad.", "expected": "Medium"},

# Tricky / Ambiguous
{"text": "Area feels unsafe at night due to lack of lighting and stray dogs.", "expected": "Medium"},
{"text": "Water is coming but looks dirty and smells weird.", "expected": "Medium"},
{"text": "Sometimes electricity goes off randomly during the day.", "expected": "Medium"},
{"text": "There is noise and disturbance near construction site late at night.", "expected": "Medium"},
{"text": "Drainage issue causing mosquitoes and illness in the area.", "expected": "High"},

# Multi-Issue
{"text": "Street lights not working and garbage piling up, making area unsafe.", "expected": "Medium"},
{"text": "Water supply is low and roads are damaged due to leakage.", "expected": "Medium"},
{"text": "Electricity cuts and poor road conditions causing problems daily.", "expected": "Medium"},
{"text": "Sewage overflow and bad smell and mosquitoes increasing rapidly.", "expected": "High"},
]


def run_tests():
    from src.pipeline.inference import ComplaintRoutingPipeline
    
    pipe = ComplaintRoutingPipeline()
    pipe.load()
    
    results = []
    for i, test in enumerate(TEST_COMPLAINTS):
        text = test["text"]
        if not text.strip():
            result = {"error": "Empty"}
            continue
        
        result = pipe.process(text=text)
        priority = result.get("priority", "?")
        expected = test["expected"]
        
        match = "PASS" if priority == expected else "FAIL"
        
        results.append({
            "ID": i + 1,
            "Text": text[:40] if len(text) > 40 else text,
            "Expected": expected,
            "Got": priority,
            "Match": match,
            "ETA": result.get("eta_days", 0),
        })
    
    df = pd.DataFrame(results)
    df.to_csv("data/models/test_results.csv", index=False)
    
    matches = sum(1 for r in results if r["Match"] == "PASS")
    total = len(results)
    acc = matches / total * 100
    
    print(f"=== BATCH TEST: {total} Complaints ===")
    print(f"Correct: {matches}/{total} = {acc:.1f}%")
    print(f"Results saved to data/models/test_results.csv")
    
    # Show failed cases
    failed = [r for r in results if r["Match"] == "FAIL"]
    if failed:
        print(f"\nFailed ({len(failed)}):")
        for f in failed[:10]:
            print(f"  {f['Text'][:40]}... Expected: {f['Expected']} Got: {f['Got']}")
    
    return results


if __name__ == "__main__":
    run_tests()