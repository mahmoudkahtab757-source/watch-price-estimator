import json

import joblib
import pandas as pd

bundle = joblib.load("watch_model_bundle.joblib")
keep_models = set(bundle["keep_sets"]["model"]) - {"Unknown", "Other"}

df = pd.read_csv("watches_clean.csv", usecols=["brand", "model"])
df = df[df["model"].isin(keep_models)]

catalog = {brand: g["model"].value_counts().index.tolist() for brand, g in df.groupby("brand")}

with open("catalog.json", "w") as f:
    json.dump(catalog, f)

print(len(catalog), "brands,", sum(len(v) for v in catalog.values()), "brand-model pairs")