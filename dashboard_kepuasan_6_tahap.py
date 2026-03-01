
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================================
# 1️⃣ KONFIGURASI & LOAD DATA
# ==========================================================
st.set_page_config(page_title="Dashboard Kepuasan 6 Tahap", layout="wide")
st.title("📊 Dashboard Kepuasan Layanan – 6 Tahap Analisis")

uploaded_file = st.file_uploader("Upload File Excel", type=["xlsx"])

if uploaded_file is not None:

    df = pd.read_excel(uploaded_file)
    
    st.subheader("1️⃣ Preview Data")
    st.dataframe(df.head())

    indikator = df.iloc[:, 1:6].apply(pd.to_numeric, errors="coerce")

    # ==========================================================
    # 2️⃣ KPI – INDEKS KEPUASAN
    # ==========================================================
    st.subheader("2️⃣ Indeks Kepuasan (IKM)")
    
    mean_scores = indikator.mean()
    ikm = (mean_scores.mean() / 5) * 100

    def kategori_ikm(x):
        if x >= 81: return "Sangat Baik"
        elif x >= 66: return "Baik"
        elif x >= 51: return "Cukup"
        else: return "Kurang"

    col1, col2, col3 = st.columns(3)
    col1.metric("IKM (%)", f"{ikm:.2f}")
    col2.metric("Kategori", kategori_ikm(ikm))
    col3.metric("Jumlah Responden", len(df))

    # ==========================================================
    # 3️⃣ ANALISIS GAP
    # ==========================================================
    st.subheader("3️⃣ Analisis GAP")

    gap_scores = 5 - mean_scores

    fig1, ax1 = plt.subplots()
    ax1.bar(gap_scores.index, gap_scores.values)
    ax1.set_ylabel("Nilai GAP")
    ax1.set_title("GAP per Indikator")
    st.pyplot(fig1)

    st.info(f"Prioritas perbaikan: {gap_scores.idxmax()}")

    # ==========================================================
    # 4️⃣ ANALISIS KORELASI
    # ==========================================================
    st.subheader("4️⃣ Korelasi Antar Indikator")

    corr = indikator.corr()

    fig2, ax2 = plt.subplots()
    im = ax2.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im)
    ax2.set_xticks(range(len(corr.columns)))
    ax2.set_xticklabels(corr.columns, rotation=45)
    ax2.set_yticks(range(len(corr.columns)))
    ax2.set_yticklabels(corr.columns)
    st.pyplot(fig2)

    st.dataframe(corr)

    # ==========================================================
    # 5️⃣ ANALISIS REGRESI
    # ==========================================================
    st.subheader("5️⃣ Regresi Linear")

    X = sm.add_constant(indikator.iloc[:, 0:4])
    y = indikator.iloc[:, 4]

    model = sm.OLS(y, X, missing="drop").fit()

    coef = model.params[1:]

    fig3, ax3 = plt.subplots()
    ax3.bar(coef.index, coef.values)
    ax3.axhline(0, linestyle="--")
    ax3.set_title("Koefisien Regresi")
    st.pyplot(fig3)

    st.write("R² :", round(model.rsquared, 3))
    st.success(f"Faktor dominan: {coef.abs().idxmax()}")

    # ==========================================================
    # 6️⃣ SEGMENTASI (CLUSTERING)
    # ==========================================================
    st.subheader("6️⃣ Segmentasi Kepuasan")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(indikator.fillna(indikator.mean()))

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    cluster_label = kmeans.fit_predict(X_scaled)

    indikator_cluster = indikator.copy()
    indikator_cluster["Cluster"] = cluster_label

    cluster_mean = indikator_cluster.groupby("Cluster").mean()

    st.write("Rata-rata per Cluster")
    st.dataframe(cluster_mean)

    st.success("Segmentasi selesai 🎯")

