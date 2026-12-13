import gc
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, mean_absolute_error, r2_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
import streamlit as st

st.set_page_config(page_title="Planetary Defense | Plotly", page_icon="🛰️", layout="wide")

st.markdown("""
<style>
html, body, .stApp, [class*="css"], p, span, label, div, h1, h2, h3, li, td, th { color: #000000 !important; }
.stApp { background: #ffffff !important; }
section[data-testid="stSidebar"] { background: #f8fafc !important; }
.hdr { background: #fef2f2 !important; border: 1px solid #fecaca !important; border-left: 5px solid #dc2626 !important; border-radius: 10px; padding: 0.8rem 1.1rem; margin-bottom: 1rem; }
[data-testid="stMetric"], [data-testid="stMetric"] > div, [data-testid="stMetricLabel"], [data-testid="stMetricValue"], [data-testid="stMetricDelta"] { background: #fef2f2 !important; color: #000000 !important; }
[data-testid="stMetric"] { border: 1px solid #fca5a5 !important; border-top: 4px solid #dc2626 !important; border-radius: 8px; padding: 8px 12px; }
[data-baseweb="popover"], [data-baseweb="popover"] *, [role="listbox"], [role="listbox"] *, [role="option"], [data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stFileUploaderDropzone"], [data-testid="stFileUploaderDropzone"] * { background: #fef2f2 !important; color: #000000 !important; border-color: #f87171 !important; }
[data-baseweb="popover"] li:hover, [role="option"]:hover { background: #fecaca !important; }
[data-testid="stNumberInput"] input, [data-baseweb="input"] input, input[type="text"] { background: #ecfdf5 !important; color: #000000 !important; border-color: #34d399 !important; }
[data-testid="stNumberInput"] button, .stButton > button { background: #fee2e2 !important; color: #000000 !important; border: 1px solid #f87171 !important; font-weight: 600 !important; }
[data-testid="stNumberInput"] svg, [data-baseweb="select"] svg, [data-testid="stMetricDelta"] svg { fill: #000000 !important; color: #000000 !important; }
</style>
<div class="hdr"><h2 style="margin:0;">🛰️ Planetary Defense & NEO Analytics (Plotly)</h2>
<p style="margin:0.2rem 0 0;font-size:0.9rem;">Validated Orbital/Physical Inference • Class-Balanced PHA Classifier • Diameter Regressor • Ultra-Low-RAM</p></div>
""", unsafe_allow_html=True)

BOUNDS = {
    "H": (-5.0, 40.0), "e": (0.0, 0.9999), "a": (0.05, 100.0), "q": (0.005, 50.0),
    "i": (0.0, 180.0), "om": (0.0, 360.0), "w": (0.0, 360.0), "ma": (0.0, 360.0),
    "ad": (0.05, 200.0), "n": (0.0, 10.0), "per": (1.0, 500000.0), "per_y": (0.01, 1500.0),
    "moid": (0.0, 50.0), "moid_ld": (0.0, 20000.0),
}
BASE_FEATURES = ["neo", "H", "e", "a", "q", "i", "om", "w", "ma", "ad", "n", "per", "per_y", "moid", "moid_ld", "class"]


def to_f32(arr):
  return np.asarray(arr, dtype=np.float32)


def style_fig(fig, h=310):
  fig.update_layout(
      height=h, margin=dict(l=25, r=20, t=38, b=25),
      paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
      font=dict(color="#000000", size=12),
  )
  fig.update_xaxes(gridcolor="#cbd5e1", linecolor="#334155")
  fig.update_yaxes(gridcolor="#cbd5e1", linecolor="#334155")
  return fig


@st.cache_data(show_spinner=False)
def read_csv_compact(file_or_path, cap_rows: int = 250_000):
  df = pd.read_csv(file_or_path, low_memory=True)
  raw_n = len(df)
  if len(df) > cap_rows:
    df = df.sample(cap_rows, random_state=42).reset_index(drop=True)
  for c in df.select_dtypes(include=["float64"]).columns:
    df[c] = df[c].astype(np.float32)
  for c in df.select_dtypes(include=["int64"]).columns:
    df[c] = pd.to_numeric(df[c], downcast="integer")
  gc.collect()
  return df, raw_n


@st.cache_data(show_spinner=False)
def df_to_csv_bytes(sub_df: pd.DataFrame) -> bytes:
  return sub_df.to_csv(index=False).encode("utf-8")


@st.cache_data(show_spinner=False)
def clean_df(raw: pd.DataFrame, k: float = 1.5, sk: float = 1.0):
  df = raw
  df.columns = [str(c).strip() for c in df.columns]
  df = df.drop_duplicates()

  col_map = {c.lower(): c for c in df.columns}
  if "pha" not in df.columns and "pha" in col_map:
    df = df.rename(columns={col_map["pha"]: "pha"})
  if "diameter" not in df.columns and "diameter" in col_map:
    df = df.rename(columns={col_map["diameter"]: "diameter"})

  targets = {"pha", "diameter"}
  drop_c = [c for c in df.columns if c not in targets and (df[c].isna().all() or df[c].isna().mean() > 0.5)]
  if drop_c:
    df = df.drop(columns=drop_c)

  if "pha" in df.columns:
    if not pd.api.types.is_numeric_dtype(df["pha"]):
      df["pha"] = pd.to_numeric(
          df["pha"].astype(str).str.strip().map({"Y": 1, "N": 0, "y": 1, "n": 0, "1": 1, "0": 0, "TRUE": 1, "FALSE": 0, "True": 1, "False": 0}),
          errors="coerce",
      )
    else:
      df["pha"] = pd.to_numeric(df["pha"], errors="coerce")
    df["pha"] = df["pha"].fillna(0).astype(np.int8)

  if "diameter" in df.columns:
    df["diameter"] = pd.to_numeric(df["diameter"], errors="coerce").astype(np.float32)
    if df["diameter"].isna().any():
      med_d = float(df["diameter"].median())
      df["diameter"] = df["diameter"].fillna(med_d if np.isfinite(med_d) else 0.5).astype(np.float32)

  for c in df.select_dtypes(include=["object"]).columns:
    if c not in targets:
      conv = pd.to_numeric(df[c], errors="coerce")
      nn = float(df[c].notna().mean())
      if nn > 0 and (float(conv.notna().mean()) / nn) > 0.8:
        df[c] = conv.astype(np.float32)

  num_c = df.select_dtypes(include=[np.number]).columns.tolist()
  caps = []
  for c in [x for x in num_c if x not in targets]:
    s = df[c].dropna()
    if len(s) > 10 and abs(float(s.skew())) > sk:
      q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
      iqr = q3 - q1
      if iqr > 0:
        lo, hi = np.float32(q1 - k * iqr), np.float32(q3 + k * iqr)
        caps.append({"Feature": c, "Capped": int(((s < lo) | (s > hi)).sum()), "Lower": round(float(lo), 4), "Upper": round(float(hi), 4)})
        df[c] = df[c].clip(lo, hi).astype(np.float32)

  for c in [x for x in num_c if x not in targets]:
    if df[c].isna().any():
      med = float(df[c].median())
      df[c] = df[c].fillna(med if np.isfinite(med) else 0.0).astype(np.float32)

  for c in [x for x in df.select_dtypes(exclude=[np.number]).columns if x not in targets]:
    if df[c].isna().any():
      m = df[c].mode(dropna=True)
      df[c] = df[c].fillna(m.iloc[0] if len(m) else "Unknown")

  gc.collect()
  return df, pd.DataFrame(caps)


def prep_pipe(X: pd.DataFrame) -> ColumnTransformer:
  nc = X.select_dtypes(include=[np.number]).columns.tolist()
  cc = X.select_dtypes(exclude=[np.number]).columns.tolist()
  return ColumnTransformer([
      ("num", Pipeline([
          ("imp", SimpleImputer(strategy="median")),
          ("sc", StandardScaler()),
          ("f32", FunctionTransformer(to_f32)),
      ]), nc),
      ("cat", Pipeline([
          ("imp", SimpleImputer(strategy="most_frequent")),
          ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
      ]), cc),
  ])


@st.cache_resource(show_spinner=False)
def load_art(paths):
  for p in paths:
    if Path(p).exists():
      try:
        return joblib.load(p), p
      except Exception:
        pass
  return None, None


def get_expected_cols(est1, est2):
  cols = []
  for est in (est1, est2):
    if est is not None and hasattr(est, "feature_names_in_"):
      for c in est.feature_names_in_:
        if str(c) not in cols:
          cols.append(str(c))
  return cols if cols else BASE_FEATURES


def validate_asteroid_inputs(inputs: dict, req_cols: list):
  errors, warnings = [], []
  for c in req_cols:
    if c not in inputs or inputs[c] is None or str(inputs[c]).strip() == "":
      errors.append(f"Missing value for '{c}'.")
  for k, v in inputs.items():
    if isinstance(v, (int, float, np.number)):
      fv = float(v)
      if np.isnan(fv) or np.isinf(fv):
        errors.append(f"Invalid non-numeric or non-finite entry in '{k}'.")
      elif k in BOUNDS:
        lo, hi = BOUNDS[k]
        if fv < lo or fv > hi:
          errors.append(f"'{k}' ({fv}) must be within [{lo}, {hi}].")
      elif fv < 0 and k in {"diameter", "moid", "moid_ld", "per", "per_y"}:
        warnings.append(f"'{k}' ({fv}) is negative; check input value.")
  return errors, warnings


with st.sidebar:
  st.header("Controls")
  up = st.file_uploader("Upload Asteroid CSV", type=["csv"])
  lpath = st.text_input("Local CSV Path", value="cleaned_pha_dataset.csv")
  cap_rows = st.selectbox("Working Row Cap (RAM Safe)", [100_000, 250_000, 500_000], index=1)
  iqr_k = st.slider("IQR Multiplier", 1.0, 3.0, 1.5, 0.25)
  thr = st.slider("PHA Decision Threshold", 0.05, 0.95, 0.50, 0.05)
  max_train_rows = st.selectbox("Max Training Rows", [50_000, 100_000, 150_000], index=1)
  clf_m, clf_s = load_art(["best_pha_classifier.joblib", "pha_best_model.pkl", "case1_pha_pipeline.joblib"])
  reg_m, reg_s = load_art(["best_diameter_regressor.joblib", "best_diameter_regressor.pkl", "case2_diameter_pipeline.joblib"])
  st.write(f"**Case 1 Classifier:** `{clf_s}`" if clf_s else "**Case 1:** Not loaded")
  st.write(f"**Case 2 Regressor:** `{reg_s}`" if reg_s else "**Case 2:** Not loaded")

if up is not None:
  raw_df, raw_n = read_csv_compact(up, cap_rows)
  src = "Uploaded"
elif Path(lpath).exists():
  raw_df, raw_n = read_csv_compact(lpath, cap_rows)
  src = "Local CSV"
else:
  rng = np.random.default_rng(42); n = 600; pha = np.array([0]*540 + [1]*60); rng.shuffle(pha); raw_n = n
  raw_df = pd.DataFrame({
      "neo": np.where(pha == 1, "Y", "N"), "H": np.round(rng.normal(20.6, 2.0, n) - pha*2.5, 3).astype(np.float32),
      "e": np.round(np.clip(rng.beta(2.0, 5.0, n) + pha*0.14, 0.01, 0.94), 4).astype(np.float32),
      "a": np.round(np.clip(rng.lognormal(0.36, 0.4, n), 0.55, 4.5), 4).astype(np.float32),
      "q": np.round(np.clip(rng.uniform(0.3, 1.3, n) - pha*0.25, 0.08, 1.3), 4).astype(np.float32),
      "i": np.round(np.abs(rng.normal(8.0, 5.5, n)), 3).astype(np.float32),
      "om": np.round(rng.uniform(0, 360, n), 2).astype(np.float32), "w": np.round(rng.uniform(0, 360, n), 2).astype(np.float32),
      "ma": np.round(rng.uniform(0, 360, n), 2).astype(np.float32), "ad": np.round(rng.uniform(0.8, 5.0, n), 4).astype(np.float32),
      "n": np.round(rng.uniform(0.1, 1.5, n), 4).astype(np.float32), "per": np.round(rng.uniform(200, 3000, n), 2).astype(np.float32),
      "per_y": np.round(rng.uniform(0.5, 8.2, n), 3).astype(np.float32),
      "moid": np.round(np.where(pha == 1, rng.uniform(0.004, 0.049, n), rng.uniform(0.052, 1.6, n)), 5).astype(np.float32),
      "moid_ld": np.round(np.where(pha == 1, rng.uniform(1.5, 19.0, n), rng.uniform(20.0, 620.0, n)), 2).astype(np.float32),
      "class": rng.choice(["APO", "ATE", "AMO"], n, p=[0.55, 0.15, 0.30]),
      "diameter": np.round(np.clip(rng.lognormal(-0.4, 0.8, n) + pha*0.6, 0.02, 18.0), 3).astype(np.float32),
      "pha": pha.astype(np.int8),
  })
  src = "Sample"

df, cap_df = clean_df(raw_df, iqr_k)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Source", src)
k2.metric("Active Rows", f"{len(df):,}", f"raw: {raw_n:,}")
k3.metric("Features", f"{df.shape[1]}")
k4.metric("PHA=1 Rate", f"{(df['pha']==1).mean()*100:.2f}%" if "pha" in df.columns else "N/A")

t0, t1, t2, t3, t4 = st.tabs([
    "0. Asteroid Predictor (Case 1 & 2)",
    "1. EDA & Plotly Analysis",
    "2. PHA Classifier",
    "3. Diameter Reg",
    "4. Batch CSV",
])

with t0:
  st.subheader("Interactive Orbital & Physical Parameter Predictor")
  p1, p2, p3, _ = st.columns([1.2, 1.2, 1.2, 2.4])
  if p1.button("Example: High-Risk PHA"): st.session_state["pmode"] = "high"
  if p2.button("Example: Safe NEO"): st.session_state["pmode"] = "safe"
  if p3.button("Example: Missing/Invalid Test"): st.session_state["pmode"] = "bad"
  pmode = st.session_state.get("pmode", "safe")

  num_defaults = {
      "H": "" if pmode == "bad" else ("17.8000" if pmode == "high" else "22.4000"),
      "e": "1.4500" if pmode == "bad" else ("0.4800" if pmode == "high" else "0.1600"),
      "a": "1.6500" if pmode == "high" else "2.3500", "q": "0.8600" if pmode == "high" else "1.9700",
      "i": "11.2000" if pmode == "high" else "5.4000", "om": "145.0000" if pmode == "high" else "92.0000",
      "w": "198.0000" if pmode == "high" else "130.0000", "ma": "84.0000" if pmode == "high" else "210.0000",
      "ad": "2.4400" if pmode == "high" else "2.7300", "n": "0.4650" if pmode == "high" else "0.2730",
      "per": "774.0000" if pmode == "high" else "1318.0000", "per_y": "2.1200" if pmode == "high" else "3.6100",
      "moid": "-0.0500" if pmode == "bad" else ("0.0180" if pmode == "high" else "0.6400"),
      "moid_ld": "7.0000" if pmode == "high" else "249.0000",
  }

  req_cols = get_expected_cols(clf_m, reg_m)
  inp_vals, g0 = {}, st.columns(4)
  for idx, col in enumerate(req_cols):
    with g0[idx % 4]:
      if col == "neo":
        inp_vals[col] = st.selectbox("neo", ["Y", "N"], index=0 if pmode == "high" else 1, key=f"p_{col}_{pmode}")
      elif col == "class":
        inp_vals[col] = st.selectbox("class", ["APO", "ATE", "AMO", "IEO"], index=0 if pmode == "high" else 2, key=f"p_{col}_{pmode}")
      else:
        txt = st.text_input(col, value=num_defaults.get(col, "1.0000"), key=f"p_{col}_{pmode}").strip()
        inp_vals[col] = None if txt == "" else (float(txt) if txt.replace(".", "", 1).replace("-", "", 1).isdigit() else np.nan)

  if st.button("Run Case 1 & Case 2 Prediction", type="primary"):
    errs, warns = validate_asteroid_inputs(inp_vals, req_cols)
    for w in warns: st.warning(w)
    if errs:
      st.error("Invalid or missing input detected:")
      for err_msg in errs: st.write(f"- {err_msg}")
    elif clf_m is None or reg_m is None:
      st.error("Both Case 1 and Case 2 pipelines must be loaded to predict.")
    else:
      try:
        row_df = pd.DataFrame([inp_vals])
        X1 = row_df.reindex(columns=list(getattr(clf_m, "feature_names_in_", req_cols)))
        X2 = row_df.reindex(columns=list(getattr(reg_m, "feature_names_in_", req_cols)))
        prob1 = float(clf_m.predict_proba(X1)[0][1]) if hasattr(clf_m, "predict_proba") else float(clf_m.predict(X1)[0])
        pred1 = int(prob1 >= thr)
        diam2 = float(reg_m.predict(X2)[0])
        r1, r2, r3 = st.columns(3)
        r1.metric("Case 1: PHA Status", "Hazardous (PHA = 1)" if pred1 == 1 else "Non-Hazardous (PHA = 0)")
        r2.metric("Case 1: PHA Probability", f"{prob1:.2%}")
        r3.metric("Case 2: Predicted Diameter", f"{diam2:.4f} km")
        (st.error if pred1 == 1 else st.success)(f"{'⚠️ Potentially Hazardous Asteroid' if pred1 == 1 else '✅ Safe Non-Hazardous Asteroid'} | Prob: {prob1:.2%} | Diameter: {diam2:.4f} km")
      except Exception as e:
        st.error(f"Inference error: {e}")

with t1:
  c1, c2 = st.columns(2)
  num_f = [c for c in df.select_dtypes(include=[np.number]).columns if c != "pha"]
  with c1:
    if not cap_df.empty:
      st.plotly_chart(style_fig(px.bar(cap_df, x="Capped", y="Feature", orientation="h", title="IQR Capped Rows", color_discrete_sequence=["#dc2626"])), use_container_width=True)
    if {"moid", "H"}.issubset(df.columns):
      sub_sc = df.sample(min(2500, len(df)), random_state=42)
      fig_sc = px.scatter(sub_sc, x="moid", y="H", color=sub_sc["pha"].astype(str) if "pha" in sub_sc.columns else None, title="MOID vs. H Magnitude", opacity=0.7)
      st.plotly_chart(style_fig(fig_sc), use_container_width=True)
  with c2:
    if num_f:
      fsel = st.selectbox("Distribution Feature", num_f)
      sub_h = df.sample(min(20000, len(df)), random_state=42) if len(df) > 20000 else df
      fig_h = px.histogram(sub_h, x=fsel, color=sub_h["pha"].astype(str) if "pha" in sub_h.columns else None, barmode="overlay", opacity=0.7, title=f"{fsel} Distribution")
      st.plotly_chart(style_fig(fig_h), use_container_width=True)
    corr_cols = df.select_dtypes(include=[np.number]).columns[:8]
    if len(corr_cols) >= 2:
      sub_c = df[corr_cols].sample(min(30000, len(df)), random_state=42) if len(df) > 30000 else df[corr_cols]
      fig_hm = px.imshow(sub_c.corr().round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Feature Correlation Heatmap")
      st.plotly_chart(style_fig(fig_hm, 340), use_container_width=True)

  st.dataframe(cap_df if not cap_df.empty else df.head(6), use_container_width=True, height=170)
  st.download_button("Download cleaned_pha_dataset.csv", df_to_csv_bytes(df.head(100_000)), "cleaned_pha_dataset.csv", "text/csv")

with t2:
  if "pha" in df.columns:
    vc = df[df["pha"].isin([0, 1])]
    if len(vc) > max_train_rows:
      vc = vc.sample(max_train_rows, random_state=42)
    Xc = vc.drop(columns=[c for c in ["pha", "diameter"] if c in vc.columns]); yc = vc["pha"].astype(np.int8)
    if st.button("Benchmark Balanced Models & ROC") and len(yc.unique()) > 1:
      Xtr, Xte, ytr, yte = train_test_split(Xc, yc, test_size=0.2, stratify=yc, random_state=42)
      prep = prep_pipe(Xtr); Xtr_p, Xte_p = prep.fit_transform(Xtr), prep.transform(Xte)
      mods = {
          "LogReg (Balanced)": LogisticRegression(max_iter=300, class_weight="balanced", random_state=42),
          "RF (Balanced)": RandomForestClassifier(n_estimators=40, max_depth=8, class_weight="balanced", n_jobs=1, random_state=42),
          "HistGB (Balanced)": HistGradientBoostingClassifier(max_iter=60, max_depth=6, class_weight="balanced", random_state=42),
      }
      rows, best_f1, best_p = [], -1.0, None
      fig_r = go.Figure()
      for nm, est in mods.items():
        est.fit(Xtr_p, ytr); pr, pb = est.predict(Xte_p), est.predict_proba(Xte_p)[:, 1]
        f1v, aucv = float(f1_score(yte, pr, zero_division=0)), float(roc_auc_score(yte, pb))
        rows.append({"Model": nm, "F1": round(f1v, 4), "ROC_AUC": round(aucv, 4)})
        fpr, tpr, _ = roc_curve(yte, pb)
        fig_r.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{nm} ({aucv:.3f})"))
        if f1v > best_f1: best_f1, best_p = f1v, Pipeline([("preprocessor", prep), ("classifier", est)])
      fig_r.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="#64748b")))
      st.dataframe(pd.DataFrame(rows).sort_values("F1", ascending=False), use_container_width=True)
      st.plotly_chart(style_fig(fig_r, 310), use_container_width=True)
      if best_p is not None: joblib.dump(best_p, "best_pha_classifier.joblib"); st.success("Saved best_pha_classifier.joblib!")
      del Xtr, Xte, Xtr_p, Xte_p; gc.collect()

with t3:
  if "diameter" in df.columns:
    vr = df[df["diameter"].notna()]
    if len(vr) > max_train_rows:
      vr = vr.sample(max_train_rows, random_state=42)
    Xr = vr.drop(columns=[c for c in ["diameter", "pha"] if c in vr.columns]); yr = vr["diameter"].astype(np.float32)
    if st.button("Train & Save Diameter Regressor") and len(vr) >= 20:
      Xtr_r, Xte_r, ytr_r, yte_r = train_test_split(Xr, yr, test_size=0.2, random_state=42)
      pipe_r = Pipeline([
          ("preprocessor", prep_pipe(Xtr_r)),
          ("regressor", HistGradientBoostingRegressor(max_iter=100, max_depth=8, random_state=42)),
      ])
      pipe_r.fit(Xtr_r, ytr_r); pr_r = pipe_r.predict(Xte_r)
      st.write(f"**R²:** `{r2_score(yte_r, pr_r):.4f}` | **MAE:** `{mean_absolute_error(yte_r, pr_r):.4f} km`")
      fig_avp = px.scatter(
          x=yte_r.iloc[:4000] if hasattr(yte_r, "iloc") else yte_r[:4000],
          y=pr_r[:4000],
          labels={"x": "Actual Diameter (km)", "y": "Predicted Diameter (km)"},
          title="Actual vs. Predicted Diameter", opacity=0.65,
      )
      st.plotly_chart(style_fig(fig_avp, 310), use_container_width=True)
      joblib.dump(pipe_r, "best_diameter_regressor.joblib"); st.success("Saved best_diameter_regressor.joblib!")
      del Xtr_r, Xte_r, ytr_r, yte_r; gc.collect()

with t4:
  b_up = st.file_uploader("Upload Unseen CSV", type=["csv"], key="bcsv")
  if b_up is not None:
    b_df, _ = clean_df(read_csv_compact(b_up, cap_rows)[0], iqr_k)
    if clf_m is not None:
      ec = list(getattr(clf_m, "feature_names_in_", [c for c in b_df.columns if c not in {"pha", "diameter"}]))
      b_df["predicted_pha"] = clf_m.predict(b_df.reindex(columns=ec))
      if hasattr(clf_m, "predict_proba"): b_df["pha_prob"] = np.round(clf_m.predict_proba(b_df.reindex(columns=ec))[:, 1], 4)
    if reg_m is not None:
      er = list(getattr(reg_m, "feature_names_in_", [c for c in b_df.columns if c not in {"pha", "diameter"}]))
      b_df["predicted_diameter_km"] = np.round(reg_m.predict(b_df.reindex(columns=er)), 4)
    st.dataframe(b_df.head(25), use_container_width=True)
    st.download_button("Download Predictions CSV", df_to_csv_bytes(b_df.head(100_000)), "batch_predictions.csv", "text/csv")