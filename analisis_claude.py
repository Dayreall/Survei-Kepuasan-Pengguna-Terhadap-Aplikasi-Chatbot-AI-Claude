import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import root_mean_squared_error
import statsmodels.api as sm
from statsmodels.stats.diagnostic import (
    acorr_breusch_godfrey,
    het_breuschpagan,
)
from statsmodels.stats.outliers_influence import (
    reset_ramsey,
    variance_inflation_factor,
)

# ==========================================
# 1. LOAD DATA & DATA CLEANING AWAL
# ==========================================
df_raw = pd.read_csv("SurveiClaude.csv")

rename_map = {
    "Program Studi": "prodi",
    "Angkatan": "angkatan",
    "Apakah anda pernah menggunakan chatbot AI Claude?": "pernah_pakai",
    "Seberapa akurat dan relevan jawaban yang diberikan Claude terhadap pertanyaan yang Anda ajukan?": "X1_akurasi",
    "Seberapa besar Claude membantu mempercepat penyelesaian tugas-tugas Anda?": "X2_kebermanfaatan",
    "Seberapa nyaman dan intuitif tampilan antarmuka Claude saat digunakan sehari-hari?": "X3_ui",
    "Seberapa cepat waktu respons Claude saat memproses dan menjawab permintaan Anda?": "X4_kecepatan",
    "Seberapa Puas anda menggunakan Chatbot AI Claude secara Keseluruhan?": "Y_kepuasan",
}

df = df_raw.rename(columns=rename_map).copy()
if "Timestamp" in df.columns:
    df = df.drop(columns=["Timestamp"])

for col in ["prodi", "angkatan", "pernah_pakai"]:
    df[col] = df[col].astype(str).str.strip()

print(f"Total respons masuk: {len(df)}")
print("Distribusi 'pernah_pakai':\n", df["pernah_pakai"].value_counts())

# Filter responden pengguna Claude ('Ya') dan pastikan kolom numerik valid
df_ya = df[df["pernah_pakai"].str.lower() == "ya"].copy()
x_cols = ["X1_akurasi", "X2_kebermanfaatan", "X3_ui", "X4_kecepatan"]
y_col = "Y_kepuasan"
num_cols = x_cols + [y_col]

for col in num_cols:
    df_ya[col] = pd.to_numeric(df_ya[col], errors="coerce")

df_ya = df_ya.dropna(subset=num_cols).reset_index(drop=True)
print(f"\nJumlah responden pengguna aktif ('Ya'): {len(df_ya)}")
print("\nStatistik Deskriptif Responden Aktif:\n", df_ya[num_cols].describe().round(4))


# ==========================================
# 2. UJI VALIDITAS & RELIABILITAS
# ==========================================
n = len(df_ya)
df_dof = n - 2
t_crit = stats.t.ppf(1 - 0.025, df_dof)
r_tabel = t_crit / np.sqrt(df_dof + t_crit**2)

df_ya["X_total"] = df_ya[x_cols].sum(axis=1)
df_ya["All_total"] = df_ya[num_cols].sum(axis=1)

print(f"\n=== 2A. UJI VALIDITAS (n={n}, r_tabel={r_tabel:.4f}, alpha=0.05) ===")
for col in x_cols:
    r_val, p_val = stats.pearsonr(df_ya[col], df_ya["X_total"])
    status = "VALID" if (r_val > r_tabel and p_val < 0.05) else "TIDAK VALID"
    print(f"  {col:20s} vs X_total  : r = {r_val:.4f}, p = {p_val:.4e} -> {status}")

print("\n--- Validitas seluruh item (X1-X4 & Y) terhadap skor total skala ---")
for col in num_cols:
    r_val, p_val = stats.pearsonr(df_ya[col], df_ya["All_total"])
    status = "VALID" if (r_val > r_tabel and p_val < 0.05) else "TIDAK VALID"
    print(f"  {col:20s} vs All_total: r = {r_val:.4f}, p = {p_val:.4e} -> {status}")

def cronbach_alpha(data_frame: pd.DataFrame) -> float:
    k = data_frame.shape[1]
    item_vars = data_frame.var(axis=0, ddof=1)
    total_var = data_frame.sum(axis=1).var(ddof=1)
    return (k / (k - 1)) * (1 - item_vars.sum() / total_var)

print("\n=== 2B. UJI RELIABILITAS (CRONBACH'S ALPHA) ===")
print(f"  Cronbach's Alpha (4 item X)    : {cronbach_alpha(df_ya[x_cols]):.4f}")
print(f"  Cronbach's Alpha (5 item X + Y): {cronbach_alpha(df_ya[num_cols]):.4f}")


# ==========================================
# 3. DETEKSI & PENANGANAN OUTLIER (IQR)
# ==========================================
print("\n=== 3. DETEKSI OUTLIER (METODE IQR) ===")
outlier_mask = pd.Series(False, index=df_ya.index)

for col in num_cols:
    q1 = df_ya[col].quantile(0.25)
    q3 = df_ya[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    col_mask = (df_ya[col] < lower) | (df_ya[col] > upper)
    print(f"  {col:20s}: batas [{lower:.2f}, {upper:.2f}], jumlah outlier = {col_mask.sum()}")
    outlier_mask = outlier_mask | col_mask

print(f"Total baris outlier terdeteksi: {outlier_mask.sum()}")
if outlier_mask.sum() > 0:
    print(df_ya[outlier_mask][["prodi", "angkatan"] + num_cols].to_string())

df_clean = df_ya[~outlier_mask].reset_index(drop=True)
print(f"Jumlah data bersih setelah penghapusan outlier: {len(df_clean)}")


# ==========================================
# 4, 5, 6. REGRESI OLS, 5 ASUMSI KLASIK & RMSE
# ==========================================
def evaluasi_model(data: pd.DataFrame, judul: str):
    print(f"\n==================== {judul} (n={len(data)}) ====================")
    X = sm.add_constant(data[x_cols])
    y = data[y_col]
    model = sm.OLS(y, X).fit()

    print(f"R-squared      : {model.rsquared:.4f}")
    print(f"Adj. R-squared : {model.rsquared_adj:.4f}")
    print(f"Uji F          : F = {model.fvalue:.4f}, p = {model.f_pvalue:.4e}")
    print("\nUji t & Koefisien:")
    for var in x_cols:
        b = model.params[var]
        t_val = model.tvalues[var]
        p_val = model.pvalues[var]
        ket = "Signifikan (p < 0.05)" if p_val < 0.05 else "Tidak signifikan (p >= 0.05)"
        print(f"  {var:20s}: b = {b:+.4f}, t = {t_val:+.4f}, p = {p_val:.4e} -> {ket}")

    res = model.resid
    print("\nLima Uji Asumsi Klasik:")
    # 1. Ramsey RESET
    reset_out = reset_ramsey(model, degree=2)
    reset_f = float(np.squeeze(reset_out.fvalue))
    reset_p = float(np.squeeze(reset_out.pvalue))
    print(f"  1. Ramsey RESET     : F = {reset_f:.4f}, p = {reset_p:.4e} -> {'Lolos' if reset_p > 0.05 else 'Belum lolos'}")

    # 2. Shapiro-Wilk
    sw_stat, sw_p = stats.shapiro(res)
    print(f"  2. Shapiro-Wilk     : W = {sw_stat:.4f}, p = {sw_p:.4e} -> {'Lolos' if sw_p > 0.05 else 'Belum lolos'}")

    # 3. Breusch-Pagan
    bp_lm, bp_p, _, _ = het_breuschpagan(res, model.model.exog)
    print(f"  3. Breusch-Pagan    : LM = {bp_lm:.4f}, p = {bp_p:.4e} -> {'Lolos' if bp_p > 0.05 else 'Belum lolos'}")

    # 4. Breusch-Godfrey
    bg_lm, bg_p, _, _ = acorr_breusch_godfrey(model, nlags=1)
    print(f"  4. Breusch-Godfrey  : LM = {bg_lm:.4f}, p = {bg_p:.4e} -> {'Lolos' if bg_p > 0.05 else 'Belum lolos'}")

    # 5. VIF
    for i, var in enumerate(x_cols):
        vif_val = variance_inflation_factor(model.model.exog, i + 1)
        print(f"  5. VIF ({var:17s}): {vif_val:.4f} -> {'Lolos (< 10)' if vif_val < 10 else 'Tinggi (>= 10)'}")

    # 6. RMSE
    y_pred = model.predict(X)
    rmse = root_mean_squared_error(y, y_pred)
    print(f"\nRMSE: {rmse:.4f} (pada skala 1–5)")

evaluasi_model(df_ya, "SEBELUM HAPUS OUTLIER")
evaluasi_model(df_clean, "SETELAH HAPUS OUTLIER (FINAL)")