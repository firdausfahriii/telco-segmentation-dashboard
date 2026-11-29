# Dashboard Segmentasi Pelanggan Telco dengan K-Prototypes (data campuran)
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from kmodes.kprototypes import KPrototypes
from sklearn.metrics import pairwise_distances, silhouette_score

st.set_page_config(page_title="Segmentasi Pelanggan Telco", page_icon="📡", layout="wide")

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
       "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
       "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
CAT_IDX = list(range(len(NUM), len(NUM) + len(CAT)))  # indeks kolom kategorik (sesuai slide 43)


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)  # 11 baris kosong
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)
    return df


def build_matrix(df: pd.DataFrame) -> np.ndarray:
    """Standardisasi z-score (simpangan baku populasi, ddof=0) + kolom kategorik."""
    z = (df[NUM] - df[NUM].mean()) / df[NUM].std(ddof=0)
    return pd.concat([z, df[CAT]], axis=1).to_numpy(dtype=object)


@st.cache_data(show_spinner="Menjalankan K-Prototypes...")
def run_kproto(k: int, gamma: float, init: str):
    X = build_matrix(load_data())
    kp = KPrototypes(n_clusters=k, gamma=gamma, init=init,
                     n_init=1 if init == "Cao" else 5, random_state=0)
    labels = kp.fit_predict(X, categorical=CAT_IDX)
    return labels, float(kp.cost_)


@st.cache_data(show_spinner="Menghitung elbow & silhouette...")
def k_selection(gamma: float, init: str, kmax: int = 8):
    """Biaya (cost) per k + silhouette pada sampel 1.500 objek (jarak Huang)."""
    df = load_data()
    X = build_matrix(df)
    rng = np.random.RandomState(0)
    idx = rng.choice(len(df), 1500, replace=False)
    Xs = X[idx]
    numd = pairwise_distances(Xs[:, :len(NUM)].astype(float), metric="sqeuclidean")
    cats = Xs[:, len(NUM):]
    mism = (cats[:, None, :] != cats[None, :, :]).sum(axis=2)
    D = numd + gamma * mism
    rows = []
    for k in range(2, kmax + 1):
        lab, cost = run_kproto(k, gamma, init)
        rows.append({"k": k, "Cost": cost, "Silhouette": silhouette_score(D, lab[idx], metric="precomputed")})
    return pd.DataFrame(rows)


def name_segments(df: pd.DataFrame) -> pd.Series:
    """Nama segmen otomatis dari modus kontrak, internet, dan rata-rata tenure."""
    names = {}
    order = df["cluster"].value_counts().index
    for n, c in enumerate(order, 1):
        s = df[df["cluster"] == c]
        names[c] = (f"S{n}: {s['Contract'].mode()[0]} · {s['InternetService'].mode()[0]} "
                    f"· tenure ±{s['tenure'].mean():.0f} bln")
    return df["cluster"].map(names)


df_all = load_data()

# ---------------- Sidebar ----------------
st.sidebar.title("⚙️ Pengaturan K-Prototypes")
k = st.sidebar.slider("Jumlah klaster (k)", 2, 8, 3, help="Lihat tab Pemilihan k: elbow dan silhouette terbaik di k = 3.")
init = st.sidebar.selectbox("Inisialisasi", ["Cao", "Huang"], help="Cao deterministik; Huang acak (dijalankan 5x).")
gamma = st.sidebar.slider("Bobot γ (kategorik)", 0.0, 3.0, 0.5, 0.1,
                          help="Bawaan kmodes = 0,5 × rata-rata simpangan baku numerik = 0,5 setelah z-score.")
st.sidebar.markdown("---")
st.sidebar.subheader("Filter tampilan")
contract = st.sidebar.multiselect("Contract", df_all["Contract"].unique(), df_all["Contract"].unique())
internet = st.sidebar.multiselect("Internet service", df_all["InternetService"].unique(),
                                  df_all["InternetService"].unique())

labels, cost = run_kproto(k, gamma, init)
seg_all = df_all.copy()
seg_all["cluster"] = labels
seg_all["Segmen"] = name_segments(seg_all)
df = seg_all[seg_all["Contract"].isin(contract) & seg_all["InternetService"].isin(internet)]

st.title("📡 Segmentasi Pelanggan Telco — K-Prototypes")
st.caption(f"k = {k} · γ = {gamma} · inisialisasi {init} · biaya (cost) = {cost:,.1f} · "
           "Churn tidak dipakai untuk membentuk klaster, hanya untuk memprofilkan segmen.")

if df.empty:
    st.warning("Tidak ada data yang cocok dengan filter.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Pelanggan", f"{len(df):,}")
c2.metric("Churn rate", f"{df.ChurnFlag.mean():.1%}")
c3.metric("Rata-rata tagihan/bulan", f"${df.MonthlyCharges.mean():.2f}")
c4.metric("Rata-rata tenure", f"{df.tenure.mean():.1f} bulan")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["🧾 Data & Persiapan", "📐 Pemilihan k", "🎯 Profil Segmen",
                                        "🔍 Deep-Dive", "🗂️ Data"])

# ---------------- Tab 1 ----------------
with tab1:
    st.markdown(f"""
**Mengapa K-Prototypes?** Dataset berisi **{len(NUM)} fitur numerik** dan **{len(CAT)} fitur kategorik**
(data campuran), sehingga K-Means saja tidak cukup (rata-rata untuk kategori tidak terdefinisi).
K-Prototypes memakai jarak Huang: `d = Σ(x−q)² + γ · Σ δ(x, q)`.

**Persiapan data**
- Numerik: `{", ".join(NUM)}` → distandardisasi z-score (σ populasi, `ddof=0`).
- Kategorik: `{", ".join(CAT)}` → dibandingkan dengan ketidakcocokan (simple matching).
- `TotalCharges` punya 11 nilai kosong (pelanggan baru, tenure 0) → diisi 0.
- `customerID` dibuang; `Churn` **tidak** ikut klasterisasi.
""")
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(df_all, x="tenure", nbins=36, title="Distribusi tenure"), width="stretch")
    b.plotly_chart(px.histogram(df_all, x="MonthlyCharges", nbins=40, title="Distribusi tagihan bulanan"),
                   width="stretch")

# ---------------- Tab 2 ----------------
with tab2:
    st.markdown("Pilih k dengan **elbow** (cost), **silhouette**, dan pertimbangan substantif (slide 45). "
                "Silhouette dihitung pada sampel 1.500 pelanggan memakai jarak Huang.")
    sel = k_selection(gamma, init)
    a, b = st.columns(2)
    fa = px.line(sel, x="k", y="Cost", markers=True, title="Elbow: biaya K-Prototypes vs k")
    a.plotly_chart(fa, width="stretch")
    fb = px.line(sel, x="k", y="Silhouette", markers=True, title="Silhouette vs k")
    b.plotly_chart(fb, width="stretch")
    st.dataframe(sel.round(3), width="stretch", hide_index=True)

# ---------------- Tab 3 ----------------
with tab3:
    a, b = st.columns([1, 2])
    size = df["Segmen"].value_counts().reset_index()
    size.columns = ["Segmen", "Pelanggan"]
    a.plotly_chart(px.pie(size, names="Segmen", values="Pelanggan", hole=0.45, title="Ukuran segmen"),
                   width="stretch")
    b.plotly_chart(px.scatter(df, x="tenure", y="MonthlyCharges", color="Segmen", opacity=0.55,
                              hover_data=["Contract", "InternetService", "Churn"],
                              title="Tenure vs tagihan bulanan"), width="stretch")

    st.subheader("Profil segmen (rata-rata numerik, modus kategorik)")
    g = df.groupby("Segmen")
    prof = g.agg(Pelanggan=("Segmen", "size"), Tenure=("tenure", "mean"),
                 Tagihan_Bulanan=("MonthlyCharges", "mean"), Total_Tagihan=("TotalCharges", "mean"),
                 Churn_Rate=("ChurnFlag", "mean"))
    for c in ["Contract", "InternetService", "PaymentMethod", "TechSupport", "StreamingTV", "Partner"]:
        prof[c] = g[c].agg(lambda s: s.mode()[0])
    st.dataframe(prof.style.format({"Tenure": "{:.1f}", "Tagihan_Bulanan": "${:.2f}",
                                    "Total_Tagihan": "${:,.0f}", "Churn_Rate": "{:.1%}"}),
                 width="stretch")

    var = st.selectbox("Distribusi variabel kategorik per segmen", CAT, index=CAT.index("Contract"))
    pct = (df.groupby(["Segmen", var]).size() / df.groupby("Segmen").size()).reset_index(name="Proporsi")
    fig = px.bar(pct, x="Segmen", y="Proporsi", color=var, barmode="stack", text_auto=".0%")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")

# ---------------- Tab 4 ----------------
with tab4:
    seg = st.selectbox("Pilih segmen", sorted(df["Segmen"].unique()))
    s = df[df["Segmen"] == seg]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pelanggan", f"{len(s):,}", f"{len(s)/len(df):.0%} dari total", delta_color="off")
    m2.metric("Churn rate", f"{s.ChurnFlag.mean():.1%}",
              f"{(s.ChurnFlag.mean()-df.ChurnFlag.mean())*100:+.1f} pp vs rata-rata", delta_color="inverse")
    m3.metric("Tagihan/bulan", f"${s.MonthlyCharges.mean():.2f}")
    m4.metric("Tenure", f"{s.tenure.mean():.1f} bln")
    a, b, c = st.columns(3)
    a.plotly_chart(px.pie(s, names="Contract", title="Kontrak", hole=0.4), width="stretch")
    b.plotly_chart(px.pie(s, names="PaymentMethod", title="Metode bayar", hole=0.4), width="stretch")
    c.plotly_chart(px.pie(s, names="InternetService", title="Internet", hole=0.4), width="stretch")

    st.subheader("💡 Saran tindakan")
    churn = s.ChurnFlag.mean()
    if churn >= 0.35:
        st.info("Risiko churn tinggi. Tawarkan insentif kontrak 1–2 tahun, perkuat onboarding, dan dorong "
                "layanan TechSupport / OnlineSecurity.")
    elif churn >= 0.15:
        st.info("Risiko churn sedang. Pantau, tawarkan bundling layanan, dan ajak pindah ke kontrak lebih panjang.")
    else:
        st.info("Segmen stabil. Pertahankan dengan program loyalitas dan upsell halus (bukan diskon besar).")

# ---------------- Data ----------------
with tab5:
    out = df.drop(columns=["ChurnFlag", "cluster"])
    st.dataframe(out, width="stretch", height=450)
    st.download_button("⬇️ Unduh data bersegmen (CSV)", out.to_csv(index=False).encode(),
                       "telco_segmented.csv", "text/csv")
