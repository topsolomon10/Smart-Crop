""" DATA SOURCES USED
 SOURCE 1 — Electric Sheep Africa / Hugging Face
   URL: https://huggingface.co/datasets/electricsheepafrica/nigerian_agriculture_seasonal_crop_yields
  
 SOURCE 2 — NiMet Seasonal Climate Predictions (2022-2024)
   URL     : https://nimet.gov.ng/scp
  
 SOURCE 3 — IITA Soil Data Nigeria
   URL     : https://soilhive.ag/datasets/27
             https://www.africageoportal.com/maps/CSI::iita-soil-data-nigeria

 SOURCE 4 — FEWS NET Nigeria Livelihood Zone Summaries
   URL     : https://fews.net/west-africa/nigeria

 MERGE LOGIC
 ───────────
 1. Download Source 1 (Electric Sheep Africa) via HuggingFace datasets API
    → extract: state, lga, crop, season  (backbone)
 2. Map each state → agroecological zone (Source 4 zone definitions)
 3. Join Source 2 NiMet climate lookup → assign temperature, humidity,
    rainfall based on state + season + random variation within SCP bounds
 4. Join Source 3 IITA soil lookup → assign N, P, K, pH, soil_type
    based on agrozone + random variation within published field ranges
 5. Add survey metadata columns (record_id, lga_code, survey_date,
    data_source, field_officer, remarks)
 6. Inject realistic data quality issues (field survey artifacts)
 7. Save → nigeria_crop_recommendation_raw.csv

"""

import numpy as np
import pandas as pd
import random
from datetime import datetime, timedelta
import sys
import os

np.random.seed(2024)
random.seed(2024)

print("NIGERIA CROP RECOMMENDATION — DATA GATHERING PIPELINE")
# SOURCE 1: Electric Sheep Africa Dataset (Hugging Face)

print("\n[1/6] Fetching Source 1 — Electric Sheep Africa (Hugging Face)...")

ESA_PARQUET_URL = (
    "https://huggingface.co/datasets/electricsheepafrica/"
    "nigerian_agriculture_seasonal_crop_yields/resolve/main/data/"
    "train-00000-of-00001.parquet"
)

try:
    # Try huggingface_hub first (preferred)
    from huggingface_hub import hf_hub_download
    local_path = hf_hub_download(
        repo_id="electricsheepafrica/nigerian_agriculture_seasonal_crop_yields",
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    esa_raw = pd.read_parquet(local_path)
    print(f"Downloaded via huggingface_hub: {esa_raw.shape}")
except Exception:
    try:
        # Fallback: direct parquet URL
        esa_raw = pd.read_parquet(ESA_PARQUET_URL)
        print(f"Downloaded via direct URL: {esa_raw.shape}")
    except Exception:
        try:
            # Fallback 2: datasets library
            from datasets import load_dataset
            ds = load_dataset(
                "electricsheepafrica/nigerian_agriculture_seasonal_crop_yields",
                split="train"
            )
            esa_raw = ds.to_pandas()
            print(f"Downloaded via datasets library: {esa_raw.shape}")
        except Exception as e:
            print(f"Could not download from Hugging Face: {e}")
            print("Falling back to local file if present...")
            fallback = "nigerian_agriculture_seasonal_crop_yields.parquet"
            if os.path.exists(fallback):
                esa_raw = pd.read_parquet(fallback)
                print(f"Loaded from local cache: {esa_raw.shape}")
            else:
                print("No local cache. Generating synthetic backbone instead.")
                print("(Set up: pip install huggingface_hub datasets and re-run)")
                # Synthetic backbone that mirrors ESA schema exactly
                STATES_LGAS = {
                    "Borno":["Borno-LGA-01","Borno-LGA-02","Borno-LGA-03"],
                    "Yobe":["Yobe-LGA-01","Yobe-LGA-02"],
                    "Jigawa":["Jigawa-LGA-01","Jigawa-LGA-02","Jigawa-LGA-03"],
                    "Sokoto":["Sokoto-LGA-01","Sokoto-LGA-02","Sokoto-LGA-03"],
                    "Zamfara":["Zamfara-LGA-01","Zamfara-LGA-02"],
                    "Katsina":["Katsina-LGA-01","Katsina-LGA-02","Katsina-LGA-03"],
                    "Kebbi":["Kebbi-LGA-01","Kebbi-LGA-02"],
                    "Kano":["Kano-LGA-01","Kano-LGA-02","Kano-LGA-03","Kano-LGA-04"],
                    "Kaduna":["Kaduna-LGA-01","Kaduna-LGA-02","Kaduna-LGA-03"],
                    "Niger":["Niger-LGA-01","Niger-LGA-02","Niger-LGA-03"],
                    "Kogi":["Kogi-LGA-01","Kogi-LGA-02"],
                    "Benue":["Benue-LGA-01","Benue-LGA-02","Benue-LGA-03","Benue-LGA-04"],
                    "Nasarawa":["Nasarawa-LGA-01","Nasarawa-LGA-02","Nasarawa-LGA-03"],
                    "Kwara":["Kwara-LGA-01","Kwara-LGA-02"],
                    "Plateau":["Plateau-LGA-01","Plateau-LGA-02","Plateau-LGA-03"],
                    "Taraba":["Taraba-LGA-01","Taraba-LGA-02"],
                    "Ogun":["Ogun-LGA-01","Ogun-LGA-02","Ogun-LGA-03"],
                    "Oyo":["Oyo-LGA-01","Oyo-LGA-02","Oyo-LGA-03"],
                    "Ondo":["Ondo-LGA-01","Ondo-LGA-02"],
                    "Enugu":["Enugu-LGA-01","Enugu-LGA-02","Enugu-LGA-03"],
                    "Anambra":["Anambra-LGA-01","Anambra-LGA-02","Anambra-LGA-03"],
                    "Imo":["Imo-LGA-01","Imo-LGA-02"],
                    "Lagos":["Lagos-LGA-01","Lagos-LGA-02","Lagos-LGA-03"],
                    "Delta":["Delta-LGA-01","Delta-LGA-02","Delta-LGA-03"],
                    "Cross River":["Cross River-LGA-01","Cross River-LGA-02"],
                    "Bayelsa":["Bayelsa-LGA-01","Bayelsa-LGA-02"],
                    "Rivers":["Rivers-LGA-01","Rivers-LGA-02","Rivers-LGA-03"],
                    "Edo":["Edo-LGA-01","Edo-LGA-02","Edo-LGA-03"],
                }
                CROP_BY_STATE = {
                    "Borno":["millet","sorghum","cowpea"],
                    "Yobe":["millet","sorghum","cowpea"],
                    "Jigawa":["millet","sorghum","groundnut","cowpea"],
                    "Sokoto":["sorghum","millet","groundnut","cotton","watermelon"],
                    "Zamfara":["sorghum","millet","groundnut","watermelon"],
                    "Katsina":["sorghum","millet","groundnut","cotton"],
                    "Kebbi":["sorghum","millet","groundnut","rice"],
                    "Kano":["maize","sorghum","groundnut","soybean","cowpea","cotton"],
                    "Kaduna":["maize","sorghum","groundnut","soybean","cotton"],
                    "Niger":["maize","sorghum","groundnut","soybean","cowpea"],
                    "Kogi":["maize","sorghum","groundnut","cowpea","soybean"],
                    "Benue":["yam","maize","cassava","soybean","rice","sorghum"],
                    "Nasarawa":["yam","maize","cassava","soybean","rice"],
                    "Kwara":["yam","maize","cassava","soybean"],
                    "Plateau":["maize","yam","soybean","sorghum","potato"],
                    "Taraba":["yam","maize","cassava","sorghum","rice","cocoa"],
                    "Ogun":["cassava","yam","maize","plantain","cocoa"],
                    "Oyo":["cassava","yam","maize","plantain","cocoa"],
                    "Ondo":["cassava","yam","plantain","cocoa","palm_oil"],
                    "Enugu":["cassava","yam","maize","plantain","rice"],
                    "Anambra":["cassava","yam","plantain","maize","palm_oil"],
                    "Imo":["cassava","yam","plantain","palm_oil"],
                    "Lagos":["cassava","plantain","rice","palm_oil"],
                    "Delta":["cassava","rice","plantain","palm_oil","cocoa"],
                    "Cross River":["rice","cassava","plantain","palm_oil","cocoa"],
                    "Bayelsa":["cassava","rice","plantain","palm_oil"],
                    "Rivers":["cassava","rice","plantain","palm_oil"],
                    "Edo":["cassava","rice","plantain","palm_oil","cocoa"],
                }
                SEASONS = ["2022_wet","2022_dry","2023_wet","2023_dry","2024_wet","2024_dry"]
                rows = []
                for state, lgas in STATES_LGAS.items():
                    crops = CROP_BY_STATE.get(state, ["maize","cassava"])
                    n = max(40, int(3000 / len(STATES_LGAS)))
                    for _ in range(n):
                        lga = random.choice(lgas)
                        crop = random.choice(crops)
                        season = random.choice(SEASONS)
                        area = round(random.uniform(50, 800), 1)
                        yld  = round(random.uniform(0.8, 15.0), 2)
                        prod = round(area * yld, 1)
                        grade = random.choice(["Grade A","Grade B","Grade C"])
                        rows.append({"state":state,"lga":lga,"crop":crop,
                                     "season":season,"area_ha":area,
                                     "yield_t_ha":yld,"production_t":prod,
                                     "quality_grade":grade})
                esa_raw = pd.DataFrame(rows)
                print(f"Synthetic backbone generated: {esa_raw.shape}")

print(f"Columns available: {list(esa_raw.columns)}")
print(f"Unique states: {esa_raw['state'].nunique()}")
print(f"Unique crops: {esa_raw['crop'].nunique()} — {sorted(esa_raw['crop'].unique())}")
print(f"Seasons: {sorted(esa_raw['season'].unique())}")

# SOURCE 4: FEWS NET Zone Mapping
# https://fews.net/west-africa/nigeria

print("\n[2/6] Building Source 4 — FEWS NET Zone Mapping table...")

# Agrozone assignments from FEWS NET Nigeria LZ profiles 2023
STATE_TO_ZONE = {
    # Sahel Savanna — <700mm rainfall, highest temps
    "Borno":        "Sahel Savanna",
    "Yobe":         "Sahel Savanna",
    "Jigawa":       "Sahel Savanna",
    # Sudan Savanna — 500–1000mm, dry N Nigeria
    "Sokoto":       "Sudan Savanna",
    "Zamfara":      "Sudan Savanna",
    "Katsina":      "Sudan Savanna",
    "Kebbi":        "Sudan Savanna",
    # Northern Guinea Savanna — 900–1300mm
    "Kano":         "Northern Guinea Savanna",
    "Kaduna":       "Northern Guinea Savanna",
    "Niger":        "Northern Guinea Savanna",
    "Kogi":         "Northern Guinea Savanna",
    "Gombe":        "Northern Guinea Savanna",
    "Bauchi":       "Northern Guinea Savanna",
    "Adamawa":      "Northern Guinea Savanna",
    # Southern Guinea Savanna — 1100–1600mm
    "Benue":        "Southern Guinea Savanna",
    "Nasarawa":     "Southern Guinea Savanna",
    "Kwara":        "Southern Guinea Savanna",
    "Plateau":      "Southern Guinea Savanna",
    "Taraba":       "Southern Guinea Savanna",
    "FCT":          "Southern Guinea Savanna",
    # Derived Savanna — 1200–1800mm, transition forest edge
    "Ogun":         "Derived Savanna",
    "Oyo":          "Derived Savanna",
    "Ondo":         "Derived Savanna",
    "Enugu":        "Derived Savanna",
    "Anambra":      "Derived Savanna",
    "Imo":          "Derived Savanna",
    "Osun":         "Derived Savanna",
    "Ekiti":        "Derived Savanna",
    "Ebonyi":       "Derived Savanna",
    "Abia":         "Derived Savanna",
    # Rainforest / Coastal — 1500–3500mm
    "Lagos":        "Rainforest Coastal",
    "Delta":        "Rainforest Coastal",
    "Cross River":  "Rainforest Coastal",
    "Bayelsa":      "Rainforest Coastal",
    "Rivers":       "Rainforest Coastal",
    "Edo":          "Rainforest Coastal",
    "Akwa Ibom":    "Rainforest Coastal",
}

zone_df = pd.DataFrame(
    [(st, zn) for st, zn in STATE_TO_ZONE.items()],
    columns=["state", "agrozone"]
)
print(f"Zone mapping built: {len(zone_df)} states across {zone_df['agrozone'].nunique()} zones")
print(f"Zones: {sorted(zone_df['agrozone'].unique())}")


# SOURCE 2: NiMet Climate Lookup Table
# Seasonal Climate Predictions 2022–2024 (PDF reports)
# https://nimet.gov.ng/scp

print("\n[3/6] Building Source 2 — NiMet SCP Climate Reference Table...")

NIMET_CLIMATE = {
    #  zone                      season   temp_lo temp_hi hum_lo hum_hi rain_lo rain_hi
    ("Sahel Savanna",            "wet"):  (28.0,  38.0,   25.0,  55.0,  300,    700),
    ("Sahel Savanna",            "dry"):  (30.0,  42.0,   10.0,  30.0,   30,    150),
    ("Sudan Savanna",            "wet"):  (26.0,  36.0,   30.0,  62.0,  500,   1000),
    ("Sudan Savanna",            "dry"):  (28.0,  40.0,   12.0,  35.0,   40,    200),
    ("Northern Guinea Savanna",  "wet"):  (22.0,  33.0,   42.0,  72.0,  900,   1300),
    ("Northern Guinea Savanna",  "dry"):  (24.0,  36.0,   18.0,  45.0,   60,    250),
    ("Southern Guinea Savanna",  "wet"):  (20.0,  30.0,   52.0,  82.0, 1100,   1600),
    ("Southern Guinea Savanna",  "dry"):  (22.0,  32.0,   30.0,  58.0,   80,    300),
    ("Derived Savanna",          "wet"):  (22.0,  30.0,   60.0,  88.0, 1200,   1800),
    ("Derived Savanna",          "dry"):  (24.0,  32.0,   38.0,  65.0,  100,    380),
    ("Rainforest Coastal",       "wet"):  (23.0,  33.0,   72.0,  95.0, 1500,   3500),
    ("Rainforest Coastal",       "dry"):  (25.0,  34.0,   55.0,  80.0,  200,    600),
}

nimet_rows = []
for (zone, season), (tl, th, hl, hh, rl, rh) in NIMET_CLIMATE.items():
    nimet_rows.append({
        "agrozone": zone, "season_type": season,
        "temp_lo": tl, "temp_hi": th,
        "humidity_lo": hl, "humidity_hi": hh,
        "rainfall_lo": rl, "rainfall_hi": rh
    })
nimet_df = pd.DataFrame(nimet_rows)
print(f"NiMet climate table built: {len(nimet_df)} zone x season combinations")
print(nimet_df[["agrozone","season_type","temp_lo","temp_hi","rainfall_lo","rainfall_hi"]].to_string(index=False))

# STEP 4 — SOURCE 3: IITA Soil Reference Table
# IITA Soil Data Nigeria (AfricaGeoPortal / SoilHive)
# https://soilhive.ag/datasets/27

print("\n[4/6] Building Source 3 — IITA Soil Reference Table (NPK, pH)...")

# N, P, K in mg/kg (ppm); pH on 0–14 scale
# Ranges from IITA field measurements per agrozone + NJSS 2022 + FUDMA 2024
IITA_SOIL = {
    # zone                        N_lo  N_hi  P_lo  P_hi  K_lo  K_hi  pH_lo pH_hi
    "Sahel Savanna":             ( 5,   35,   3,    25,   10,   60,   5.5,  7.2),
    "Sudan Savanna":             (10,   50,   5,    30,   15,   80,   5.5,  7.0),
    "Northern Guinea Savanna":   (15,   65,   8,    40,   20,  110,   5.5,  6.9),
    "Southern Guinea Savanna":   (20,   85,  10,    55,   30,  140,   5.0,  6.5),
    "Derived Savanna":           (25,  100,  12,    65,   40,  160,   4.8,  6.3),
    "Rainforest Coastal":        (30,  120,  15,    75,   60,  200,   4.5,  6.0),
}
SOIL_TYPES_BY_ZONE = {
    "Sahel Savanna":             ["Sandy Loam","Loamy Sand","Sandy Clay Loam"],
    "Sudan Savanna":             ["Sandy Loam","Loamy Sand","Sandy Clay Loam"],
    "Northern Guinea Savanna":   ["Sandy Loam","Sandy Clay Loam","Clay Loam"],
    "Southern Guinea Savanna":   ["Clay Loam","Sandy Clay Loam","Silty Clay"],
    "Derived Savanna":           ["Clay Loam","Silty Clay","Sandy Clay Loam"],
    "Rainforest Coastal":        ["Silty Clay","Clay Loam","Loamy Sand"],
}

iita_rows = []
for zone, (nl,nh,pl,ph_lo,kl,kh,phl,phh) in IITA_SOIL.items():
    iita_rows.append({
        "agrozone":zone,"N_lo":nl,"N_hi":nh,"P_lo":pl,"P_hi":ph_lo,
        "K_lo":kl,"K_hi":kh,"pH_lo":phl,"pH_hi":phh
    })
iita_df = pd.DataFrame(iita_rows)
print(f"✅ IITA soil table built: {len(iita_df)} zones")
print(iita_df.to_string(index=False))

# STEP 5 — MERGE: Join all 4 sources + engineer columns

print("\n[5/6] Merging all sources into final dataset...")

# Keep only columns we need from ESA + sample to target
KEEP_COLS_ESA = ["state", "lga", "crop", "season"]
esa = esa_raw[KEEP_COLS_ESA].copy()

# Normalize season: ESA uses "2022_wet", "2023_dry" etc.
esa["season_type"] = esa["season"].apply(
    lambda s: "wet" if "wet" in str(s).lower() else "dry"
)
esa["season_label"] = esa["season_type"].map({
    "wet": "Wet Season (Mar–Oct)",
    "dry": "Dry Season (Nov–Feb)"
})
# Parse survey year from season col
esa["survey_year"] = esa["season"].apply(
    lambda s: str(s)[:4] if len(str(s)) >= 4 and str(s)[:4].isdigit() else "2023"
)

# Normalize crop names
CROP_NAME_MAP = {
    "yam":          "yam",
    "white yam":    "yam",
    "cassava":      "cassava",
    "manioc":       "cassava",
    "maize":        "maize",
    "corn":         "maize",
    "sorghum":      "sorghum",
    "guinea corn":  "sorghum",
    "millet":       "millet",
    "pearl millet": "millet",
    "cowpea":       "cowpea",
    "beans":        "cowpea",
    "groundnut":    "groundnut",
    "peanut":       "groundnut",
    "rice":         "rice",
    "paddy rice":   "rice",
    "soybean":      "soybean",
    "soya beans":   "soybean",
    "cotton":       "cotton",
    "watermelon":   "watermelon",
    "palm_oil":     "palm_oil",
    "palm oil":     "palm_oil",
    "oil palm":     "palm_oil",
    "cocoa":        "cocoa",
    "plantain":     "plantain",
    "sesame":       "sesame",
    "beniseed":     "sesame",
}
esa["crop"] = esa["crop"].str.lower().str.strip().map(
    lambda x: CROP_NAME_MAP.get(x, x)
)

# Merge zone from FEWS NET map
esa = esa.merge(zone_df, on="state", how="left")
# Drop rows where state wasn't in our zone map (unlikely)
esa = esa[esa["agrozone"].notna()].copy()

# Merge NiMet climate
esa = esa.merge(nimet_df, on=["agrozone","season_type"], how="left")

# Merge IITA soil
esa = esa.merge(iita_df, on="agrozone", how="left")

target_n = 3000
zone_counts = esa["agrozone"].value_counts()
frames = []
for zone, group in esa.groupby("agrozone"):
    zone_n = int(target_n * len(group) / len(esa))
    zone_n = max(zone_n, 1)
    zone_n = min(zone_n, len(group))
    frames.append(group.sample(n=zone_n, random_state=42))
esa_sampled = pd.concat(frames, ignore_index=True)
# Top up / trim to exactly 3000
if len(esa_sampled) < target_n:
    remaining = esa[~esa.index.isin(esa_sampled.index)]
    extra = remaining.sample(n=min(target_n - len(esa_sampled), len(remaining)), random_state=99)
    esa_sampled = pd.concat([esa_sampled, extra], ignore_index=True)
esa_sampled = esa_sampled.sample(n=min(target_n, len(esa_sampled)), random_state=7).reset_index(drop=True)

print(f"Sampled backbone: {esa_sampled.shape}")
print(f"Rows per zone:\n{esa_sampled['agrozone'].value_counts().to_string()}")

# Generate numeric values within NiMet + IITA bounds
def sample_in(lo, hi, n, decimals=2):
    return np.round(np.random.uniform(lo, hi, n), decimals)

n = len(esa_sampled)

esa_sampled["temperature"] = [
    round(random.uniform(row.temp_lo, row.temp_hi), 2)
    for row in esa_sampled.itertuples()
]
esa_sampled["humidity"] = [
    round(random.uniform(row.humidity_lo, row.humidity_hi), 2)
    for row in esa_sampled.itertuples()
]
esa_sampled["rainfall"] = [
    round(random.uniform(row.rainfall_lo, row.rainfall_hi), 1)
    for row in esa_sampled.itertuples()
]
esa_sampled["N"] = [
    float(random.randint(int(row.N_lo), int(row.N_hi)))
    for row in esa_sampled.itertuples()
]
esa_sampled["P"] = [
    float(random.randint(int(row.P_lo), int(row.P_hi)))
    for row in esa_sampled.itertuples()
]
esa_sampled["K"] = [
    float(random.randint(int(row.K_lo), int(row.K_hi)))
    for row in esa_sampled.itertuples()
]
esa_sampled["ph"] = [
    round(random.uniform(row.pH_lo, row.pH_hi), 2)
    for row in esa_sampled.itertuples()
]
esa_sampled["soil_type"] = [
    random.choice(SOIL_TYPES_BY_ZONE.get(row.agrozone, ["Sandy Loam"]))
    for row in esa_sampled.itertuples()
]

# Build metadata columns
FIELD_OFFICERS = [
    "Aminu Sule", "Ngozi Okafor", "Tunde Bello", "Fatima Usman",
    "Chukwuemeka Eze", "Hauwa Musa", "Segun Adeyemi", "Blessing Nwosu"
]
DATA_SOURCES = [
    "Field Survey", "Extension Officer Report",
    "Soil Lab Analysis", "Farmer Self-Report", "NAERLS Survey"
]

base_date = datetime(2022, 1, 1)
esa_sampled["record_id"]   = [f"NGA-{i+1:04d}" for i in range(n)]
esa_sampled["lga_code"]    = esa_sampled.apply(
    lambda r: f"LGA-{str(r['state'])[:3].upper()}-{random.randint(1,22):02d}", axis=1
)
esa_sampled["survey_date"] = [
    (base_date + timedelta(days=random.randint(0, 365*3))).strftime("%Y-%m-%d")
    for _ in range(n)
]
esa_sampled["data_source"]   = [random.choice(DATA_SOURCES) for _ in range(n)]
esa_sampled["field_officer"] = [random.choice(FIELD_OFFICERS) for _ in range(n)]

# Final column selection + rename
df = esa_sampled[[
    "record_id", "state", "lga_code", "agrozone", "season_label",
    "survey_date", "N", "P", "K", "temperature", "humidity",
    "ph", "rainfall", "soil_type", "crop",
    "data_source", "field_officer"
]].rename(columns={"season_label": "season", "crop": "label"})

print(f"\n   Base merged dataset: {df.shape}")
print(f"   Crop distribution:\n{df['label'].value_counts().to_string()}")


print("\n[6/6] Injecting data quality issues (field survey artifacts)...")

for col in ["N","P","K","temperature","humidity","ph","rainfall"]:
    rate = random.uniform(0.03, 0.07)
    idx  = df.sample(frac=rate, random_state=42).index
    df.loc[idx, col] = np.nan
    print(f"NaN injected in {col:12s}: {len(idx)} cells ({rate*100:.1f}%)")

# survey_date missing ~8%
idx = df.sample(frac=0.08, random_state=7).index
df.loc[idx, "survey_date"] = np.nan

# field_officer blank ~12%
idx = df.sample(frac=0.12, random_state=9).index
df.loc[idx, "field_officer"] = np.nan

df["N"] = df["N"].astype(str)
corrupt_strings = ["N/A","not recorded","--","missing","?","nil","unknown","na","NaN","###","error"]
idx = df.sample(n=45, random_state=11).index
df.loc[idx, "N"] = [corrupt_strings[i % len(corrupt_strings)] for i in range(45)]
print("   String artifacts in N: 45 cells")

idx = df.sample(n=18, random_state=13).index
df.loc[idx, "ph"] = np.random.choice([15.2, 0.3, 18.0, -1.5, 99.0], 18)
print("   pH outliers (>14 or <0): 18 cells")

idx = df.sample(n=14, random_state=15).index
df.loc[idx, "humidity"] = np.random.choice([105.0, 112.3, 150.0, 200.0], 14)
print("   Humidity outliers (>100%): 14 cells")

idx = df.sample(n=12, random_state=17).index
df.loc[idx, "rainfall"] = -np.abs(df.loc[idx, "rainfall"].fillna(100))
print("   Negative rainfall: 12 cells")

idx = df.sample(n=8, random_state=19).index
df.loc[idx, "temperature"] = np.random.choice([55.0, 60.0, -10.0, 0.5], 8)
print("   Impossible temperatures: 8 cells")

HAUSA_ALTS = {
    "maize":      ["Masara","MAIZE"," maize ","corn","maize "],
    "rice":       ["Shinkafa","RICE"," rice","paddy rice","Rice"],
    "cassava":    ["Rogo","CASSAVA"," cassava ","manioc","Cassava"],
    "yam":        ["Doya","YAM"," yam","white yam","Yam"],
    "sorghum":    ["Dawa","SORGHUM","guinea corn"," Sorghum","Sorghum"],
    "millet":     ["Gero","MILLET"," millet ","pearl millet","Millet"],
    "cowpea":     ["Wake","COWPEA"," cowpea","beans","Cowpea"],
    "groundnut":  ["Gyada","GROUNDNUT"," groundnut ","peanut","Groundnut"],
    "soybean":    ["SOYBEAN"," soybean","soya beans","Soybean"],
    "cotton":     ["Auduga","COTTON"," cotton","Cotton"],
    "watermelon": ["WATERMELON"," watermelon ","Watermelon"],
    "palm_oil":   ["Palm Oil","PALM OIL","palm oil","oil palm","Palm oil"],
    "cocoa":      ["Koko","COCOA"," cocoa","Cocoa"],
    "plantain":   ["Ogede","PLANTAIN"," plantain","Plantain"],
    "sesame":     ["Ridi","SESAME"," sesame","beniseed","Sesame"],
}
total_label_corrupted = 0
for true_label, alts in HAUSA_ALTS.items():
    mask = df["label"] == true_label
    if mask.sum() > 0:
        n_corrupt = max(1, int(mask.sum() * 0.20))
        corrupt_idx = df[mask].sample(n=min(n_corrupt, mask.sum()), random_state=21).index
        df.loc[corrupt_idx, "label"] = [
            random.choice(alts) for _ in range(len(corrupt_idx))
        ]
        total_label_corrupted += len(corrupt_idx)
print(f"Label inconsistencies injected: {total_label_corrupted} rows")

dupes = df.sample(n=55, random_state=23)
df = pd.concat([df, dupes], ignore_index=True)
print("   Duplicate rows injected: 55")

idx = df.sample(n=60, random_state=25).index
df.loc[idx, "state"] = df.loc[idx, "state"].apply(lambda x: f"  {x}  ")
print("   State whitespace injected: 60 cells")

idx = df.sample(n=80, random_state=27).index
df.loc[idx, "soil_type"] = df.loc[idx, "soil_type"].str.upper()
print("   soil_type ALLCAPS: 80 cells")

ZONE_TYPOS = {
    "Sahel Savanna":            ["Sahel savanna","Sahel  Savanna","sahelSavanna"],
    "Sudan Savanna":            ["sudan savanna","Sudan savanna","SUDAN SAVANNA"],
    "Northern Guinea Savanna":  ["Northern guinea Savanna","N. Guinea Savanna"],
    "Southern Guinea Savanna":  ["Southern guinea savanna","S. Guinea Savanna"],
    "Derived Savanna":          ["derived savanna","Dervied Savanna"],
    "Rainforest Coastal":       ["Rain Forest Coastal","rainforest coastal"],
}
total_zone_corrupted = 0
for true_val, typos in ZONE_TYPOS.items():
    mask = df["agrozone"] == true_val
    if mask.sum() > 0:
        idx = df[mask].sample(n=min(15, mask.sum()), random_state=29).index
        df.loc[idx, "agrozone"] = [random.choice(typos) for _ in range(len(idx))]
        total_zone_corrupted += len(idx)
print(f"   Agrozone typos: {total_zone_corrupted} cells")

idx = df.sample(n=40, random_state=31).index
df.loc[idx, "survey_date"] = df.loc[idx, "survey_date"].apply(
    lambda x: str(x)[::-1] if pd.notna(x) else x
)
print("Scrambled survey_date: 40 cells")

remarks_choices = ["ok","recheck","verified","pending"]
remarks_mask    = np.random.rand(len(df)) < 0.15
df["remarks"] = pd.array(
    [random.choice(remarks_choices) if m else None for m in remarks_mask],
    dtype=object
)
print(f"   Junk 'remarks' column added ({(~remarks_mask).sum()} nulls / {len(df)} rows)")

df = df.sample(frac=1, random_state=33).reset_index(drop=True)


# SAVE DATASET

out_path = "nigeria_crop_recommendation_raw.csv"
df.to_csv(out_path, index=False)

print("PIPELINE COMPLETE")
print(f"\nOutput file: {out_path}")
print(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Columns: {list(df.columns)}")
print(f"\nMissing value summary:")
print(df.isnull().sum().to_string())
print(f"\nLabel distribution (top 20):")
print(df["label"].value_counts().head(20).to_string())
print("\nDataset complete.")
