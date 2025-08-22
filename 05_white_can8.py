# 05_white_space_cannibalisation.py
# --------------------------------------------------------------
# Streamlit app to map White Space (assortment gaps) and detect
# potential Cannibalisation between SKUs using residual
# correlations (after removing the effect of price & promo).
#
# Works with your CSV OR built-in HARDWARE demo data.
#
# Expected columns (case-insensitive, flexible mapper provided):
# - date           (YYYY-MM-DD or any parseable date)
# - store          (store/site/branch code or name)
# - category       (product category)
# - brand          (brand/manufacturer)
# - sku            (unique product id or name)
# - price          (transaction or average price)
# - quantity       (units sold)
# Optional:
# - promo          (0/1 flag; if missing we assume 0)
#
# How to run locally:
#   1) pip install -r requirements.txt
#   2) streamlit run 05_white_space_cannibalisation.py
#
# Notes:
# - Uses Altair for charts.
# - Cannibalisation uses Pearson r on weekly residuals from a
#   per-SKU OLS: qty ~ 1 + price + promo. Negative, significant
#   r suggests substitution/cannibalisation.
# --------------------------------------------------------------

import io
import itertools
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import altair as alt
import streamlit as st

st.set_page_config(
    page_title="White Space & Cannibalisation",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("White Space & Cannibalisation — Assortment Intelligence")
st.caption(
    "Upload your CSV or use the built-in HARDWARE demo data. "
    "Includes a flexible column mapper. "
    "Outputs: brand × price-band heatmap for whitespace and a residual-correlation table for potential cannibalisation."
)

# -----------------------------
# Schema
# -----------------------------
REQUIRED = ["date", "store", "category", "brand", "sku", "price", "quantity"]
OPTIONAL = ["promo"]

# -----------------------------
# Demo Data (HARDWARE)
# -----------------------------
def make_demo_hardware(seed: int = 12) -> pd.DataFrame:
    """Synthetic HARDWARE transactions with realistic categories/brands."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", "2025-07-31", freq="D")

    stores = [
        "Build-It North", "Build-It East", "Builders Central",
        "Hardware Hub South", "ProTools West"
    ]

    categories = [
        "Power Tools", "Hand Tools", "Paint", "Plumbing", "Electrical"
    ]

    # brand pools by category for realism
    brand_pool = {
        "Power Tools": ["Makita", "Bosch", "Ryobi", "DeWalt", "Hilti"],
        "Hand Tools": ["Stanley", "Gedore", "Tactix", "Wiha", "Bahco"],
        "Paint": ["Dulux", "Plascon", "Prominent", "Hammerite", "UniPaint"],
        "Plumbing": ["KwikFit", "Cobra", "PlumbPro", "Fluid-Tek", "Aquafix"],
        "Electrical": ["Schneider", "Legrand", "Hager", "Ellies", "CitiPower"],
    }

    # base price ranges per category
    price_ranges = {
        "Power Tools": (800, 6000),
        "Hand Tools": (80, 1200),
        "Paint": (120, 1600),
        "Plumbing": (30, 1500),
        "Electrical": (20, 2200),
    }

    rows = []
    for cat in categories:
        # 7–12 SKUs per category
        n_skus = rng.integers(7, 13)
        brands = rng.choice(brand_pool[cat], size=n_skus, replace=True)
        low, high = price_ranges[cat]
        base_prices = rng.uniform(low, high, size=n_skus).round(2)
        elas = rng.normal(-0.8, 0.35, size=n_skus)          # price elasticity
        seas_amp = rng.uniform(0.05, 0.30, size=n_skus)     # weekly seasonality amplitude

        for j in range(n_skus):
            sku = f"{cat[:2].upper()}-{brands[j][:3].upper()}-{j+1:02d}"  # e.g., PO-MAK-03
            for store in stores:
                # seasonality + random walk-ish trend
                level = rng.uniform(3, 30)
                trend = np.linspace(0, rng.uniform(-2, 2), len(dates))
                weekly = 1 + seas_amp[j] * np.sin(2 * np.pi * (dates.dayofweek / 7))
                noise = rng.normal(0, 0.25, len(dates))

                # random price moves and promos
                price = base_prices[j] * (1 + rng.normal(0, 0.10, len(dates))).clip(0.6, 1.7)
                promo = (rng.random(len(dates)) < 0.08).astype(int)

                # demand influenced by price (elastic) and promo
                qty = (level * weekly + trend + noise)
                qty = np.maximum(0, qty)
                qty = qty * (price / base_prices[j]) ** elas[j]
                qty = qty * (1 + 0.40 * promo)

                rows.append(pd.DataFrame({
                    "date": dates,
                    "store": store,
                    "category": cat,
                    "brand": brands[j],
                    "sku": sku,
                    "price": price.round(2),
                    "quantity": np.maximum(0, qty).round(2),
                    "promo": promo,
                }))

    df = pd.concat(rows, ignore_index=True)
    df["quantity"] = df["quantity"].astype(float)
    return df

# -----------------------------
# Utilities
# -----------------------------
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    return df

def ui_column_mapper(df: pd.DataFrame) -> pd.DataFrame:
    st.subheader("1) Column Mapper")

    candidates = list(df.columns)
    mapping = {}
    cols = st.columns(3)
    for i, col in enumerate(REQUIRED + OPTIONAL):
        with cols[i % 3]:
            options = ["— not present —"] + candidates
            default = col if col in candidates else "— not present —"
            idx = options.index(default) if default in options else 0
            sel = st.selectbox(f"Map to **{col}**", options, index=idx, key=f"map_{col}")
            mapping[col] = None if sel == "— not present —" else sel

    missing = [c for c in REQUIRED if mapping.get(c) is None]
    if missing:
        st.error(f"Missing required columns after mapping: {missing}")
        st.stop()

    out = pd.DataFrame({c: df[mapping[c]].values for c in REQUIRED if mapping[c] is not None})
    for c in OPTIONAL:
        if mapping.get(c):
            out[c] = df[mapping[c]].values
    return out

def ensure_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    for c in ["price", "quantity"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["price", "quantity"])
    if "promo" not in df.columns:
        df["promo"] = 0
    else:
        df["promo"] = pd.to_numeric(df["promo"], errors="coerce").fillna(0).astype(int)
    for c in ["store", "category", "brand", "sku"]:
        df[c] = df[c].astype(str)
    df["week"] = df["date"].dt.to_period("W-SUN").dt.start_time
    return df

def make_price_bands(df: pd.DataFrame, n_bands: int = 4) -> pd.DataFrame:
    df = df.copy()
    def bander(s: pd.Series):
        try:
            return pd.qcut(s, q=min(n_bands, s.nunique()), duplicates="drop")
        except Exception:
            # fallback: equal-width bins (ensure >=1 bin)
            bins = max(1, min(n_bands, int(s.nunique())))
            return pd.cut(s, bins=bins, include_lowest=True)
    df["price_band"] = (
        df.groupby("category", observed=False)["price"]
          .transform(bander)
          .astype(str)
    )
    return df

def per_sku_residuals(g: pd.DataFrame) -> pd.DataFrame:
    # aggregate to weekly
    wk = (
        g.groupby("week", observed=False)
         .agg(quantity=("quantity", "sum"),
              price=("price", "mean"),
              promo=("promo", "max"))
         .reset_index()
    )
    wk = wk.dropna(subset=["quantity", "price"])
    if len(wk) < 6:
        wk["resid"] = np.nan
        return wk

    X = np.column_stack([np.ones(len(wk)), wk["price"].values, wk["promo"].values])
    y = wk["quantity"].values.astype(float)
    try:
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
    except Exception:
        resid = y - y.mean()
    wk["resid"] = resid
    return wk

@st.cache_data(show_spinner=False)
def compute_residual_panel(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for sku, g in df.groupby("sku", observed=False):
        wk = per_sku_residuals(g)
        wk["sku"] = sku
        one = g.iloc[-1]
        wk["brand"] = one["brand"]
        wk["category"] = one["category"]
        parts.append(wk[["week", "sku", "brand", "category", "resid"]])
    panel = pd.concat(parts, ignore_index=True)
    return panel.dropna(subset=["resid"])

def pairwise_cannibalisation(panel: pd.DataFrame,
                             min_overlap: int = 8) -> pd.DataFrame:
    out_rows = []
    for cat, gcat in panel.groupby("category", observed=False):
        wide = gcat.pivot_table(index="week", columns="sku", values="resid",
                                aggfunc="mean", observed=False)
        skus = list(wide.columns)
        for a, b in itertools.combinations(skus, 2):
            mask = wide[a].notna() & wide[b].notna()
            n = int(mask.sum())
            if n < min_overlap:
                continue
            ra = wide.loc[mask, a].values
            rb = wide.loc[mask, b].values
            try:
                r, p = pearsonr(ra, rb)
            except Exception:
                continue
            out_rows.append({
                "category": cat,
                "sku_a": a,
                "sku_b": b,
                "r_residual": float(r),
                "p_value": float(p),
                "overlap_weeks": n,
            })
    if not out_rows:
        return pd.DataFrame(columns=[
            "category", "sku_a", "sku_b", "r_residual", "p_value", "overlap_weeks"
        ])
    return pd.DataFrame(out_rows).sort_values("r_residual")

def to_csv_download(df: pd.DataFrame, filename: str, label: str):
    buff = io.BytesIO()
    df.to_csv(buff, index=False)
    st.download_button(label=label, data=buff.getvalue(), file_name=filename, mime="text/csv")

# -----------------------------
# Sidebar — Data Input
# -----------------------------
with st.sidebar:
    st.header("Data Input")
    mode = st.radio("Choose data source", ["Use HARDWARE demo data", "Upload CSV"], index=0)

    if mode == "Upload CSV":
        up = st.file_uploader("Upload CSV", type=["csv"])
        if up is not None:
            raw = pd.read_csv(up)
        else:
            st.info("Upload a CSV to continue, or switch to demo data.")
            raw = None
    else:
        raw = make_demo_hardware()
        st.success("Loaded HARDWARE demo data.")
        to_csv_download(raw.sample(min(5000, len(raw)), random_state=1),
                        "demo_hardware_sample.csv", "Download a demo CSV sample")

if raw is None:
    st.stop()

raw = normalize_columns(raw)
mapped = ui_column_mapper(raw)
df = ensure_types(mapped)

# -----------------------------
# Filters
# -----------------------------
st.subheader("2) Filters")
cols = st.columns(3)
with cols[0]:
    stores = ["(All)"] + sorted(df["store"].unique().tolist())
    f_store = st.selectbox("Store", stores, index=0)
with cols[1]:
    cats = ["(All)"] + sorted(df["category"].unique().tolist())
    f_cat = st.selectbox("Category", cats, index=0)
with cols[2]:
    n_bands = st.slider("Price bands (per category)", min_value=3, max_value=8, value=5, step=1)

work = df.copy()
if f_store != "(All)":
    work = work[work["store"] == f_store]
if f_cat != "(All)":
    work = work[work["category"] == f_cat]
if work.empty:
    st.warning("No data after filters.")
    st.stop()

work = make_price_bands(work, n_bands=n_bands)

# -----------------------------
# White Space Heatmap
# -----------------------------
st.subheader("3) White Space — Brand × Price-Band")
st.caption("Cells show the count of unique SKUs a brand offers in each price band. "
           "Gaps (zeroes) suggest potential white space.")

grid = (
    work.groupby(["category", "brand", "price_band"], observed=False)["sku"]
        .nunique()
        .reset_index(name="sku_count")
)

# Ensure full grid to highlight zeros
all_brands = sorted(work["brand"].unique().tolist())
all_bands = sorted(work["price_band"].unique().tolist())
full = (
    pd.MultiIndex.from_product(
        [sorted(work["category"].unique().tolist()), all_brands, all_bands],
        names=["category", "brand", "price_band"]
    ).to_frame(index=False)
    .merge(grid, on=["category","brand","price_band"], how="left")
    .fillna({"sku_count": 0})
)

# Pivot for table view
pivot_tbl = full.pivot_table(index=["category","brand"], columns="price_band", values="sku_count", fill_value=0, observed=False)
st.dataframe(pivot_tbl, use_container_width=True)

# Heatmap (Altair)
heat = alt.Chart(full).mark_rect().encode(
    x=alt.X("price_band:N", title="Price Band"),
    y=alt.Y("brand:N", sort=all_brands, title="Brand"),
    tooltip=["category", "brand", "price_band", alt.Tooltip("sku_count:Q", title="SKU count")],
    color=alt.Color("sku_count:Q", title="SKU count")
).properties(height=380)

# If multiple categories, facet by category
if len(full["category"].unique()) > 1:
    chart = heat.facet(row=alt.Row("category:N", header=alt.Header(title="Category")))
else:
    chart = heat

st.altair_chart(chart, use_container_width=True)

# Downloads
to_csv_download(full, "whitespace_grid.csv", "Download whitespace grid (CSV)")
to_csv_download(pivot_tbl.reset_index(), "whitespace_pivot.csv", "Download pivot (CSV)")

# -----------------------------
# Cannibalisation Candidates
# -----------------------------
st.subheader("4) Cannibalisation — Residual Correlations")
st.caption("Computes Pearson correlation of weekly residuals from per-SKU OLS "
           "(quantity ~ 1 + price + promo). Negative r with significant p-value suggests potential substitution/cannibalisation.")

c1, c2, c3 = st.columns(3)
with c1:
    min_overlap = st.slider("Min overlapping weeks", 6, 30, 10, 1)
with c2:
    r_threshold = st.slider("Max r (more negative is stronger)", -1.0, 0.9, -0.25, 0.05)
with c3:
    p_cut = st.selectbox("p-value cutoff", [0.10, 0.05, 0.01], index=1)

panel = compute_residual_panel(work)

pairs = pairwise_cannibalisation(panel, min_overlap=min_overlap)
if pairs.empty:
    st.info("No pairs with sufficient overlap to evaluate.")
else:
    # Filter by thresholds
    cand = pairs[(pairs["r_residual"] <= r_threshold) & (pairs["p_value"] <= p_cut)].copy()
    cand = cand.sort_values(["r_residual", "p_value"])

    st.write(f"Found {len(cand)} potential cannibalisation pairs (r ≤ {r_threshold}, p ≤ {p_cut})")
    st.dataframe(cand.head(500), use_container_width=True, height=350)

    to_csv_download(cand, "cannibalisation_candidates.csv", "Download candidates (CSV)")

st.markdown("---")
st.markdown(
    "<small>Tip: Use Store and Category filters to focus the analysis. "
    "Price bands are computed per category to keep bins meaningful.</small>",
    unsafe_allow_html=True
)
