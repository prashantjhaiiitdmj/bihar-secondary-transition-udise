import glob
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pypdf import PdfReader
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

# 1. Exact folder path jahan aapki 38 PDFs hain
PDF_DIR = r"C:\Users\cosir\Downloads\dropout_school_Bihar"
pdf_files = sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf")))
print(f"Folder mein total PDFs mili: {len(pdf_files)}")

def get_val(pattern, text):
    m = re.search(pattern, text, re.IGNORECASE)
    return float(m.group(1).replace(",", "")) if m else np.nan

rows = []
for path in pdf_files:
    reader = PdfReader(path)
    full_text = "\n".join((p.extract_text() or "") for p in reader.pages)

    # District Name (e.g., Region: BIHAR / ARARIA)
    dist_m = re.search(r"Region:\s*BIHAR\s*/\s*([A-Z0-9\s\(\)\-]+)", full_text)
    district = dist_m.group(1).strip() if dist_m else os.path.basename(path)

    # Transition Rates
    tr_prep_mid = get_val(r"Transition\s+Rates\s+Preparatory\s+to\s+Middle\s+([\d.]+)", full_text)
    tr_mid_sec = get_val(r"Transition\s+Rates\s+Middle\s+to\s+Secondary\s+([\d.]+)", full_text)

    # Pupil Teacher Ratio (PTR)
    ptr_mid = get_val(r"PTR\s+at\s+Middle\s+level\s+([\d.]+)", full_text)
    ptr_sec = get_val(r"PTR\s+at\s+Secondary\s+level\s+([\d.]+)", full_text)

    # School Availability Ratio (Secondary + Higher Secondary vs Upper Primary)
    ups_1_8 = get_val(r"Upper\s+Primary\s+School\s*\(1-8\)\s+([\d,]+)", full_text)
    ups_6_8 = get_val(r"Upper\s+Primary\s+School\s*\(6-8\)\s+([\d,]+)", full_text)
    total_ups = (0 if np.isnan(ups_1_8) else ups_1_8) + (0 if np.isnan(ups_6_8) else ups_6_8)

    sec_patterns = [
        r"Secondary\s+School\s*\(1-10\)\s+([\d,]+)",
        r"Secondary\s+School\s*\(6-10\)\s+([\d,]+)",
        r"Secondary\s+School\s*\(9-10\)\s+([\d,]+)",
        r"Higher\s+Secondary\s+School\s*\(1-12\)\s+([\d,]+)",
        r"Higher\s+Secondary\s+School\s*\(6-12\)\s+([\d,]+)",
        r"Higher\s+Secondary\s+School\s*\(9-12\)\s+([\d,]+)",
        r"Higher\s+Secondary\s+School\s*\(11-12\)\s+([\d,]+)",
    ]
    sec_hss = sum(0 if np.isnan(get_val(pat, full_text)) else get_val(pat, full_text) for pat in sec_patterns)

    # Infrastructure & Digital Facilities
    func_comp = get_val(r"functional\s+computer\s+facility\s+([\d.]+)", full_text)
    smart_cls = get_val(r"functional\s+smart\s+classrooms\s+([\d.]+)", full_text)
    internet = get_val(r"internet\s+facility\s+([\d.]+)", full_text)
    cwsn_toilet = get_val(r"functional\s+CWSN\s+friendly\s+toilets\s+([\d.]+)", full_text)

    # Out-migration & Total Enrolment
    mig_dist = get_val(r"Migration\s+to\s+another\s+district\s+of[\s\S]*?Total:\s*([\d,]+)", full_text)
    mig_state = get_val(r"Migration\s+to\s+the\s+district\s+of\s+another\s+State[\s\S]*?Total:\s*([\d,]+)", full_text)
    tot_enrol = get_val(r"Total\s+Number\s+of\s+Enrolments\s*\(Foundational\s+to\s+Secondary\)\s+([\d,]+)", full_text)

    out_mig = (0 if np.isnan(mig_dist) else mig_dist) + (0 if np.isnan(mig_state) else mig_state)

    rows.append({
        "district": district,
        "trans_prep_to_mid": tr_prep_mid,
        "trans_mid_to_sec": tr_mid_sec,
        # Target: Middle-to-Secondary Transition Loss / Dropout Proxy (%)
        "dropout_proxy_pct": round(100.0 - tr_mid_sec, 2) if pd.notna(tr_mid_sec) else np.nan,
        "ptr_middle": ptr_mid,
        "ptr_secondary": ptr_sec,
        "sec_to_ups_school_ratio": round(sec_hss / total_ups, 3) if total_ups > 0 else np.nan,
        "functional_computer_pct": func_comp,
        "smart_classroom_pct": smart_cls,
        "internet_pct": internet,
        "cwsn_toilet_pct": cwsn_toilet,
        "out_migration_per_1000": round((out_mig / tot_enrol) * 1000, 2) if pd.notna(tot_enrol) and tot_enrol > 0 else np.nan
    })

# Unique districts CSV mein save karein
df = pd.DataFrame(rows).drop_duplicates(subset=["district"]).sort_values("district").reset_index(drop=True)
csv_path = os.path.join(PDF_DIR, "bihar_38_districts_udise_2025_26.csv")
df.to_csv(csv_path, index=False)

print(f"Unique Districts Extracted: {len(df)}")
print(f"CSV saved at: {csv_path}")
print("\nMissing values check:\n", df.isna().sum())

# 2. Har Factor Ko Percentage Assign Karein
features = [
    "ptr_secondary",
    "ptr_middle",
    "sec_to_ups_school_ratio",
    "functional_computer_pct",
    "smart_classroom_pct",
    "internet_pct",
    "cwsn_toilet_pct",
    "out_migration_per_1000"
]
target = "dropout_proxy_pct"

usable_features = [c for c in features if df[c].nunique(dropna=True) > 1]
model_df = df.dropna(subset=usable_features + [target]).copy()

X = model_df[usable_features]
y = model_df[target]

# Standardized Linear Regression -> Relative Percentage Share
X_scaled = StandardScaler().fit_transform(X)
lr = LinearRegression().fit(X_scaled, y)
abs_beta = np.abs(lr.coef_)
lr_pct = (abs_beta / abs_beta.sum()) * 100

# Random Forest -> Feature Importance Percentage Share
rf = RandomForestRegressor(n_estimators=300, random_state=42).fit(X, y)
rf_pct = (rf.feature_importances_ / rf.feature_importances_.sum()) * 100

impact_df = pd.DataFrame({
    "Factor": usable_features,
    "Direction_Beta": np.round(lr.coef_, 3),
    "Linear_Model_Pct": np.round(lr_pct, 1),
    "Random_Forest_Pct": np.round(rf_pct, 1)
}).sort_values("Linear_Model_Pct", ascending=False)

print("\n=== HAR FACTOR KA PERCENTAGE IMPACT ===")
print(impact_df.to_string(index=False))

# Leave-One-Out Cross-Validation (LOO-CV)
loo = LeaveOneOut()
loo_preds = [
    LinearRegression().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])[0]
    for tr, te in loo.split(X)
]
print(f"\nLOO-CV R2: {r2_score(y, loo_preds):.3f}")
print(f"LOO-CV MAE: {mean_absolute_error(y, loo_preds):.2f} percentage points")

# Top 5 Highest & Lowest Dropout Proxy Districts
print("\n=== TOP 5 HIGHEST TRANSITION LOSS (DROPOUT PROXY) DISTRICTS ===")
print(model_df.sort_values("dropout_proxy_pct", ascending=False)[["district", "trans_mid_to_sec", "dropout_proxy_pct", "ptr_secondary", "sec_to_ups_school_ratio"]].head(5).to_string(index=False))

# Chart save & display
plt.figure(figsize=(8.5, 4.8))
plot_df = impact_df.sort_values("Linear_Model_Pct", ascending=True)
plt.barh(plot_df["Factor"], plot_df["Linear_Model_Pct"], color="#1d4ed8")
plt.xlabel("Relative Impact Share (%)")
plt.title("Factor-wise Percentage Contribution to Secondary Transition Gap (38 Districts, Bihar)")
plt.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
chart_path = os.path.join(PDF_DIR, "factor_impact_chart.png")
plt.savefig(chart_path, dpi=150)
plt.show()