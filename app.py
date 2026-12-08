import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
OHE_COLS = ["brand", "mvmt", "casem", "bracem", "sex", "cond"]
COND_ORDER = ["Incomplete", "Poor", "Fair", "Good", "Very Good", "Unworn", "New", "Unknown"]
NOT_SURE = "Not sure"
NOT_LISTED = "Other (not listed)"

st.set_page_config(page_title="Watch Price Estimator", page_icon="⌚", layout="centered")


@st.cache_resource
def load_artifacts():
    bundle = joblib.load(BASE / "watch_model_bundle.joblib")
    with open(BASE / "interval_q.json") as f:
        quantiles = json.load(f)
    catalog_path = BASE / "catalog.json"
    catalog = json.load(open(catalog_path)) if catalog_path.exists() else None
    keep = {c: set(v) for c, v in bundle["keep_sets"].items()}
    ref_lookup = {v.lower(): v for v in keep["ref"]}
    return bundle, quantiles, catalog, keep, ref_lookup


def ordered(values, preferred=None):
    values = sorted(values)
    if preferred:
        head = [v for v in preferred if v in values]
        return head + [v for v in values if v not in head]
    return values


def group_value(col, value, keep):
    return value if value in keep[col] else "Other"


def build_row(bundle, keep, ref_lookup, brand_names, inp):
    ref_text = inp["ref"].strip()
    if ref_text and ref_text.lower() not in brand_names:
        full_ref = f"{inp['brand']} {ref_text}"
        ref_value = ref_lookup.get(full_ref.lower(), full_ref)
        ref_given = True
    else:
        ref_value, ref_given = "Unknown", False

    raw = {
        "brand": inp["brand"],
        "mvmt": inp["mvmt"],
        "casem": inp["casem"],
        "bracem": inp["bracem"],
        "sex": inp["sex"],
        "cond": inp["cond"],
        "model": inp["model"],
        "ref": ref_value,
    }
    grouped = {c: group_value(c, v, keep) for c, v in raw.items()}

    age = bundle["ref_year"] - inp["yop"] if inp["yop"] else np.nan
    age_ok = bool(inp["yop"]) and 0 <= age <= 120
    size_ok = bool(inp["size"])
    desc = inp["description"].strip().lower()

    values = {c: 0 for c in bundle["columns"]}
    values["age"] = float(age) if age_ok else np.nan
    values["size"] = float(inp["size"]) if size_ok else np.nan
    values["yop_approx"] = int(inp["yop_approx"])
    values["age_missing"] = int(not age_ok)
    values["size_missing"] = int(not size_ok)
    values["has_ref"] = int(ref_given)
    values["name_missing"] = int(desc == "")
    values["desc_len"] = len(desc)
    for col, pattern in bundle["name_patterns"].items():
        values[col] = int(bool(re.search(pattern, desc)))
    for c in OHE_COLS:
        name = re.sub(r"[^0-9a-zA-Z_]+", "_", f"{c}_grp_{grouped[c]}")
        if name in values:
            values[name] = 1

    row = pd.DataFrame([values], columns=bundle["columns"])
    row["model_grp"] = pd.Categorical([grouped["model"]], categories=bundle["model_cats"])
    row["ref_grp"] = pd.Categorical([grouped["ref"]], categories=bundle["ref_cats"])

    model_given = inp["model"] != "Unknown"
    if model_given and ref_given:
        info = "full"
    elif not model_given and not ref_given:
        info = "none"
    else:
        info = "partial"
    return row, info, grouped, raw


def predict_range(bundle, quantiles, row, info):
    pred_log = float(bundle["model"].predict(row)[0])
    point = float(np.expm1(pred_log))
    lo = float(np.expm1(np.log1p(point) - quantiles["q90"][info]))
    hi = float(np.expm1(np.log1p(point) - quantiles["q10"][info]))
    return point, max(lo, 0.0), hi


def money(x):
    return f"${x:,.0f}"


try:
    bundle, quantiles, catalog, keep, ref_lookup = load_artifacts()
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}. Run the notebook first so it saves the model files.")
    st.stop()

st.title("⌚ Watch Price Estimator")
st.caption(
    "Estimates the asking price of a pre-owned luxury watch from its details. "
    "The more you fill in, the narrower the range."
)

brand_names = {b.lower() for b in keep["brand"]}
brand_options = ordered(keep["brand"] - {"Unknown", "Other"}) + [NOT_LISTED]

c1, c2 = st.columns(2)
brand_pick = c1.selectbox("Brand", brand_options, index=None, placeholder="Choose a brand")
brand = "Other" if brand_pick == NOT_LISTED else brand_pick

if brand is None:
    model_choices = []
elif catalog and brand in catalog:
    model_choices = catalog[brand]
elif catalog:
    model_choices = []
else:
    model_choices = ordered(keep["model"] - {"Unknown", "Other"})
model_pick = c2.selectbox("Model", [NOT_SURE] + model_choices + [NOT_LISTED], disabled=brand is None)
model = "Unknown" if model_pick == NOT_SURE else ("Other" if model_pick == NOT_LISTED else model_pick)

ref = st.text_input("Reference number (optional)", placeholder="e.g. 116610LN")

c3, c4 = st.columns(2)
yop_known = c3.checkbox("I know the production year", value=True)
yop = c3.number_input("Production year", min_value=1900, max_value=2026, value=2018, step=1, disabled=not yop_known)
yop_approx = c3.checkbox("Year is approximate", value=False, disabled=not yop_known)
size_known = c4.checkbox("I know the case size", value=True)
size = c4.number_input("Case size (mm)", min_value=20.0, max_value=60.0, value=40.0, step=0.5, disabled=not size_known)

cond_options = ordered(keep["cond"], COND_ORDER)
cond_pick = st.selectbox(
    "Condition", cond_options, index=cond_options.index("Unknown") if "Unknown" in cond_options else 0
)

c5, c6 = st.columns(2)
mvmt = c5.selectbox("Movement", ordered(keep["mvmt"], ["Unknown"]))
sex = c6.selectbox("Target", ordered(keep["sex"], ["Unknown"]))
casem = c5.selectbox("Case material", ordered(keep["casem"], ["Unknown"]))
bracem = c6.selectbox("Bracelet material", ordered(keep["bracem"], ["Unknown"]))

description = st.text_input(
    "Listing description (optional)",
    placeholder="e.g. full set, rose gold, limited edition",
    help="Leaving this empty is treated as a listing with no title, which is common in the training data.",
)

inp = {
    "brand": brand,
    "model": model,
    "ref": ref,
    "yop": int(yop) if yop_known else None,
    "yop_approx": yop_approx and yop_known,
    "size": float(size) if size_known else None,
    "cond": cond_pick,
    "mvmt": mvmt,
    "sex": sex,
    "casem": casem,
    "bracem": bracem,
    "description": description,
}

if brand is None:
    st.divider()
    st.info("Choose a brand to see an estimate.")
    st.stop()

row, info, grouped, raw = build_row(bundle, keep, ref_lookup, brand_names, inp)
point, lo, hi = predict_range(bundle, quantiles, row, info)

st.divider()
st.subheader("Estimate")
m1, m2 = st.columns(2)
m1.metric("Estimated price", money(point))
m2.metric("Likely range (80%)", f"{money(lo)} to {money(hi)}")

levels = {
    "full": "model and reference given",
    "partial": "model or reference missing",
    "none": "model and reference both missing",
}
st.caption(
    f"Range level: {levels[info]}. The range is about {hi / max(lo, 1):.1f}x wide. "
    "It was measured on held-out listings whose reference numbers the model had not seen, "
    "so it is probably conservative for well-known references."
)

if info != "full":
    st.info("Adding the model and the reference number narrows the range the most.")

unseen = [c for c in ["model", "ref"] if raw[c] not in ("Unknown",) and grouped[c] == "Other"]
if unseen:
    st.warning(
        "The model has little or no history for your "
        + " and ".join("reference" if c == "ref" else "model" for c in unseen)
        + ", so it relies mostly on brand and condition. Treat the estimate with extra care."
    )

with st.expander("How this works and what it cannot do"):
    st.markdown(
        "- Trained on about 260k Chrono24 listings with LightGBM; prices are **asking prices**, not completed sales.\n"
        "- Missing details that matter in this market: box and papers, service history, exact dial and strap.\n"
        "- Prices are not adjusted for time; production year is measured against 2026.\n"
        "- This is an estimate for learning purposes, not financial or valuation advice."
    )