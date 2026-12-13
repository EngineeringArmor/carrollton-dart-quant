import os
import pandas as pd

# 1. Ensure the 'data' subfolder exists
os.makedirs("data", exist_ok=True)

# 2. Define your dataset rows (Row 1 is your verified Fiesta Mart real estate data)
properties = [
    {
        "corridor": "S Josey Ln",
        "property_name": "Fiesta Mart Plaza",
        "address": "1235 S Josey",
        "distance_miles": 1.4,
        "appraised_value": 12000000,
        "sqft": 131219,
        "lot_acres": 9.77,
    },
    {
        "corridor": "E Belt Line Rd",
        "property_name": "Belt Line & Josey Retail",
        "address": "1912 E Belt Line",
        "distance_miles": 0.9,
        "appraised_value": 0,  # Replace with DCAD Total Market Value (Real Estate parcel)
        "sqft": 0,  # Replace with DCAD Gross Building Area
        "lot_acres": 0.0,
    },
    {
        "corridor": "W Belt Line Rd",
        "property_name": "Downtown Carrollton Retail",
        "address": "1100 W Belt Line",
        "distance_miles": 0.1,
        "appraised_value": 0,  # Replace with DCAD Total Market Value (Real Estate parcel)
        "sqft": 0,  # Replace with DCAD Gross Building Area
        "lot_acres": 0.0,
    },
]

# 3. Save to data/properties.csv
df = pd.DataFrame(properties)
output_path = os.path.join("data", "properties.csv")
df.to_csv(output_path, index=False)

print(f"Created {output_path} successfully with {len(df)} rows!")
print(df)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. Load dataset created by setup_data.py
df = pd.read_csv("data/properties.csv")

# 2. Keep only rows where appraised_value and sqft have been entered
filled = df[(df["appraised_value"] > 0) & (df["sqft"] > 0)].copy()

if filled.empty:
  print(
      "No filled property rows yet. Add real DCAD numbers to data/properties.csv"
      " and run again."
  )
  raise SystemExit

# 3. Calculate unit value ($/sq ft)
filled["value_per_sqft"] = filled["appraised_value"] / filled["sqft"]

# 4. Flag possible BPP traps (< $15/sq ft for commercial real estate)
bpp_suspects = filled[filled["value_per_sqft"] < 15]
if not bpp_suspects.empty:
  print(
      "WARNING: Possible BPP account (< $15/sq ft) detected. Double-check DCAD"
      " real estate parcel:"
  )
  print(
      bpp_suspects[[
          "property_name",
          "address",
          "appraised_value",
          "sqft",
          "value_per_sqft",
      ]].round(2)
  )
  print()

print("--- FILLED PARCELS ---")
print(
    filled[[
        "property_name",
        "address",
        "distance_miles",
        "appraised_value",
        "sqft",
        "value_per_sqft",
    ]].round(2)
)

# 5. Fit y = mx + b if at least 2 points exist
if len(filled) >= 2:
  x = filled["distance_miles"].to_numpy()
  y = filled["value_per_sqft"].to_numpy()

  x_bar = np.mean(x)
  y_bar = np.mean(y)
  m, b = np.polyfit(x, y, 1)
  r = np.corrcoef(x, y)[0, 1]

  filled["predicted_y"] = m * filled["distance_miles"] + b
  filled["residual"] = filled["value_per_sqft"] - filled["predicted_y"]

  print("\n--- REGRESSION SUMMARY ---")
  print(f"Mean Distance (x_bar): {x_bar:.4f} miles")
  print(f"Mean Unit Value (y_bar): ${y_bar:.2f}/sq ft")
  print(f"Slope (m): {m:.2f} $/sq ft per mile")
  print(f"Y-Intercept (b): ${b:.2f}/sq ft")
  print(f"Equation: y = {m:.2f}x + {b:.2f}")
  print(f"Correlation (r): {r:.4f}")

  print("\n--- PREDICTED VS ACTUAL ---")
  print(
      filled[[
          "property_name",
          "distance_miles",
          "value_per_sqft",
          "predicted_y",
          "residual",
      ]].round(2)
  )

  # Plot scatter + line of best fit
  plt.figure(figsize=(8, 5))
  plt.scatter(
      x, y, color="navy", s=75, zorder=3, label="Actual DCAD Real Estate"
  )
  x_grid = np.linspace(0, max(x.max() * 1.1, 0.5), 100)
  plt.plot(
      x_grid,
      m * x_grid + b,
      color="crimson",
      linestyle="--",
      linewidth=2,
      label=f"y = {m:.2f}x + {b:.2f}",
  )
  plt.title("DART Station Distance vs. Commercial Property Value ($/sq ft)")
  plt.xlabel("Distance to Downtown Carrollton Station (miles)")
  plt.ylabel("Appraised Value per Sq Ft ($)")
  plt.legend()
  plt.grid(True, alpha=0.3)
  plt.tight_layout()
  plt.savefig("dart_regression.png", dpi=300)
  plt.show()
  print("\nSaved chart to dart_regression.png")
else:
  print(
      "\nOnly 1 filled parcel so far (Fiesta Mart Plaza at 1.4 mi ->"
      f" ${filled['value_per_sqft'].iloc[0]:.2f}/sq ft)."
  )
  print(
      "Fill in at least 1 more property in data/properties.csv to calculate"
      " slope (m), intercept (b), and plot the regression line."
  )