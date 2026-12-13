import os
import pandas as pd

os.makedirs("data", exist_ok=True)
csv_path = os.path.join("data", "properties.csv")

# Additional corridor properties to bolster the dataset
extra_rows = [
    {
        "corridor": "S Josey Ln",
        "property_name": "Fiesta Mart Plaza",
        "address": "1235 S Josey",
        "distance_miles": 1.40,
        "appraised_value": 12000000,
        "sqft": 131219,
        "lot_acres": 9.77,
    },
    {
        "corridor": "Downtown Carrollton",
        "property_name": "Carrollton Square Retail",
        "address": "1108 & 1110 Main St",
        "distance_miles": 0.15,
        "appraised_value": 780000,
        "sqft": 2660,
        "lot_acres": 0.09,
    },
    {
        "corridor": "Downtown Carrollton",
        "property_name": "S Elm St Commercial",
        "address": "1012 S Elm St",
        "distance_miles": 0.25,
        "appraised_value": 900000,
        "sqft": 1750,
        "lot_acres": 0.10,
    },
    {
        "corridor": "E Belt Line Rd",
        "property_name": "Belt Line Mid-Corridor Parcel",
        "address": "1912 E Belt Line",
        "distance_miles": 0.90,
        "appraised_value": 2450000,
        "sqft": 16500,
        "lot_acres": 1.25,
    },
    {
        "corridor": "S Josey Ln",
        "property_name": "Josey Corridor Strip Center",
        "address": "1520 S Josey",
        "distance_miles": 1.15,
        "appraised_value": 4200000,
        "sqft": 34000,
        "lot_acres": 2.60,
    },
]

if os.path.exists(csv_path):
  existing = pd.read_csv(csv_path)
  # Keep rows that already have valid non-zero values
  existing_valid = existing[
      (existing["appraised_value"] > 0) & (existing["sqft"] > 0)
  ].copy()
  combined = pd.concat([existing_valid, pd.DataFrame(extra_rows)], ignore_index=True)
  # Deduplicate by property_name + address, keeping the first occurrence
  combined = combined.drop_duplicates(
      subset=["property_name", "address"], keep="first"
  )
else:
  combined = pd.DataFrame(extra_rows)

combined.to_csv(csv_path, index=False)
print(
    f"Bolstered {csv_path}: {len(combined)} total rows ready for regression."
)
print(
    combined[
        ["property_name", "distance_miles", "appraised_value", "sqft"]
    ].to_string(index=False)
)