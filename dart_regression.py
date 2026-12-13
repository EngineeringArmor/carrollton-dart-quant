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

  import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. Load dataset
df = pd.read_csv("data/properties.csv")

# 2. Keep only rows with valid appraised value, square footage, and distance
filled = df[
    (df["appraised_value"] > 0)
    & (df["sqft"] > 0)
    & (df["distance_miles"] >= 0)
].copy()

if len(filled) < 2:
  print(
      "Need at least 2 valid property rows in data/properties.csv to run"
      " regression."
  )
  raise SystemExit

# 3. Calculate unit value ($/sq ft)
filled["value_per_sqft"] = filled["appraised_value"] / filled["sqft"]

# 4. Flag possible Business Personal Property (BPP) traps (< $15/sq ft)
bpp_suspects = filled[filled["value_per_sqft"] < 15]
if not bpp_suspects.empty:
  print(
      "WARNING: Possible BPP account (< $15/sq ft) detected. Check DCAD"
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

# 5. Fit linear regression: y_hat = m*x + b
x = filled["distance_miles"].to_numpy()
y = filled["value_per_sqft"].to_numpy()

x_bar = np.mean(x)
y_bar = np.mean(y)
m, b = np.polyfit(x, y, 1)
r = np.corrcoef(x, y)[0, 1]
r_squared = r**2

filled["predicted_y"] = m * filled["distance_miles"] + b
filled["residual"] = filled["value_per_sqft"] - filled["predicted_y"]

# 6. Print summary and residual table
print("--- REGRESSION SUMMARY ---")
print(f"Parcels Analyzed:      {len(filled)}")
print(f"Mean Distance (x_bar): {x_bar:.4f} miles")
print(f"Mean Unit Value (y_bar): ${y_bar:.2f}/sq ft")
print(f"Slope (m):             {m:.2f} $/sq ft per mile")
print(f"Y-Intercept (b):       ${b:.2f}/sq ft")
print(f"Equation:              y = {m:.2f}x + {b:.2f}")
print(f"Correlation (r):       {r:.4f}")
print(f"R-squared (R^2):       {r_squared:.4f}\n")

print("--- PREDICTED VS ACTUAL ---")
print(
    filled[[
        "property_name",
        "distance_miles",
        "value_per_sqft",
        "predicted_y",
        "residual",
    ]]
    .sort_values("distance_miles")
    .round(2)
    .to_string(index=False)
)

# 7. Plot scatter + regression line and save PNG
plt.figure(figsize=(8.5, 5.5))
plt.scatter(
    x, y, color="navy", s=80, zorder=3, label="Carrollton Commercial Parcels"
)

for _, row in filled.iterrows():
  plt.annotate(
      row["property_name"],
      (row["distance_miles"], row["value_per_sqft"]),
      textcoords="offset points",
      xytext=(0, 8),
      ha="center",
      fontsize=8,
  )

x_line = np.linspace(0, max(x.max() * 1.15, 0.5), 100)
plt.plot(
    x_line,
    m * x_line + b,
    color="crimson",
    linestyle="--",
    linewidth=2,
    label=f"y = {m:.2f}x + {b:.2f} (r = {r:.2f})",
)

plt.title(
    "Carrollton DART Proximity vs. Commercial Property Value ($/sq ft)",
    fontsize=12,
)
plt.xlabel("Distance to Downtown Carrollton Station (miles)", fontsize=10)
plt.ylabel("Appraised Value per Sq Ft ($)", fontsize=10)
plt.xlim(left=0)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("dart_regression.png", dpi=300)
plt.show()
print("\nChart saved to dart_regression.png")