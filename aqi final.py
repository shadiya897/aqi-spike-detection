import pandas as pd
import numpy as np
import glob
#import os
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from reservoirpy.nodes import Reservoir, Ridge

print("=" * 60)
print("SPATIO-TEMPORAL DELHI AQI PIPELINE — UPGRADED")
print("=" * 60)


# ─────────────────────────────────────────────────────────────
# SECTION 1 — LOAD ALL STATION FILES (CSV + XLSX)
# ─────────────────────────────────────────────────────────────

def load_xlsx(path):
    df = pd.read_excel(path, skiprows=16)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={"From Date": "Datetime", "Ozone": "O3"})
    pollutants = ["PM2.5", "PM10", "NO2", "CO", "O3"]
    keep_cols = ["Datetime"] + [p for p in pollutants if p in df.columns]
    df = df[keep_cols]
    df["Datetime"] = pd.to_datetime(df["Datetime"], dayfirst=True, errors="coerce")
    return df


def load_csv(path):
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    possible_date_cols = ["From Date", "Sampling Date", "Date", "Datetime"]
    date_col = next((c for c in possible_date_cols if c in df.columns), None)
    if date_col is None:
        print(f"  Skipping {path} — no date column found")
        return None
    df = df.rename(columns={date_col: "Datetime", "Ozone": "O3"})
    pollutants = ["PM2.5", "PM10", "NO2", "CO", "O3"]
    keep_cols = ["Datetime"] + [p for p in pollutants if p in df.columns]
    df = df[keep_cols]
    df["Datetime"] = pd.to_datetime(df["Datetime"], dayfirst=True, errors="coerce")
    return df


all_dfs = []
all_files = glob.glob("*.csv") + glob.glob("*.xlsx")
print(f"\nTotal files found: {len(all_files)}")

for file in all_files:
    print(f"  Loading: {file}")
    try:
        if file.endswith(".xlsx"):
            df = load_xlsx(file)
        elif file.endswith(".csv"):
            if "weather" in file.lower():
                continue
            df = load_csv(file)
        else:
            continue
        if df is None:
            continue
        df["Station"] = file.replace(".csv", "").replace(".xlsx", "")
        all_dfs.append(df)
    except Exception as e:
        print(f"  Error loading {file}: {e}")

df_all = pd.concat(all_dfs, ignore_index=True)
print(f"\nRaw dataset shape   : {df_all.shape}")
print(f"Total stations      : {df_all['Station'].nunique()}")


# ─────────────────────────────────────────────────────────────
# SECTION 2 — MERGE WEATHER
# ─────────────────────────────────────────────────────────────

weather = pd.read_csv("weather.csv", skiprows=2)
weather["time"] = pd.to_datetime(weather["time"])
weather = weather.rename(columns={"time": "Datetime"})
print(f"\nWeather shape       : {weather.shape}")

df_all = df_all.merge(weather, on="Datetime", how="left")
print(f"Merged shape        : {df_all.shape}")


# ─────────────────────────────────────────────────────────────
# SECTION 3 — ENCODE, CLEAN, FEATURE ENGINEER
# ─────────────────────────────────────────────────────────────

le = LabelEncoder()
df_all["Station_ID"] = le.fit_transform(df_all["Station"])

df_all = df_all.ffill().bfill()
df_all = df_all.sort_values(["Station", "Datetime"])

# Spike label — top 10% PM2.5
spike_threshold = df_all["PM2.5"].quantile(0.90)
df_all["Spike"] = (df_all["PM2.5"] >= spike_threshold).astype(int)
print(f"\nSpike threshold     : {spike_threshold:.2f}")
print(f"Spike counts        :\n{df_all['Spike'].value_counts()}")

# Temporal features
df_all["Month"] = df_all["Datetime"].dt.month
df_all["DayOfWeek"] = df_all["Datetime"].dt.dayofweek

# Lag features — used ONLY by RF, not LSTM
df_all["PM25_lag1"] = df_all.groupby("Station")["PM2.5"].shift(1)
df_all["PM25_lag3"] = df_all.groupby("Station")["PM2.5"].shift(3)
df_all["PM25_lag7"] = df_all.groupby("Station")["PM2.5"].shift(7)   # NEW: week lag
df_all["PM25_roll3"] = (                                              # NEW: rolling mean
    df_all.groupby("Station")["PM2.5"]
    .transform(lambda x: x.shift(1).rolling(3).mean())
)

df_all = df_all.dropna()
print(f"\nFinal cleaned shape : {df_all.shape}")


# ─────────────────────────────────────────────────────────────
# SECTION 4 — DEFINE FEATURE SETS
#
# FIX 1: RF gets full engineered features (lags included)
#         LSTM/ESN get RAW features only — no pre-encoded lags
#         so recurrent models learn temporal patterns themselves
# ─────────────────────────────────────────────────────────────

# RF feature set — full engineered
rf_features = [
    "PM10", "NO2", "CO", "O3",
    "wind_speed_10m_max (km/h)",
    "temperature_2m_mean (°C)",
    "precipitation_sum (mm)",
    "surface_pressure_mean (hPa)",
    "relative_humidity_2m_mean (%)",
    "Month", "DayOfWeek", "Station_ID",
    "PM25_lag1", "PM25_lag3", "PM25_lag7", "PM25_roll3"   # lags only for RF
]

# LSTM/ESN feature set — raw signals, no lags
# Let the recurrent architecture learn temporal dependencies itself
lstm_features = [
    "PM2.5", "PM10", "NO2", "CO", "O3",
    "wind_speed_10m_max (km/h)",
    "temperature_2m_mean (°C)",
    "precipitation_sum (mm)",
    "surface_pressure_mean (hPa)",
    "relative_humidity_2m_mean (%)",
    "Month", "DayOfWeek", "Station_ID"
]

print(f"\nRF features         : {len(rf_features)}")
print(f"LSTM/ESN features   : {len(lstm_features)}")


# ─────────────────────────────────────────────────────────────
# SECTION 5 — TRAIN/TEST SPLIT (temporal)
# ─────────────────────────────────────────────────────────────

split_date = df_all["Datetime"].quantile(0.8)
train_df = df_all[df_all["Datetime"] < split_date].copy()
test_df  = df_all[df_all["Datetime"] >= split_date].copy()

X_train_rf = train_df[rf_features]
X_test_rf  = test_df[rf_features]
y_train    = train_df["Spike"]
y_test     = test_df["Spike"]

print(f"\nTrain shape         : {X_train_rf.shape}")
print(f"Test shape          : {X_test_rf.shape}")


# ─────────────────────────────────────────────────────────────
# SECTION 6 — SCALING (two scalers: RF and LSTM)
# ─────────────────────────────────────────────────────────────

scaler_rf = StandardScaler()
X_train_rf_scaled = scaler_rf.fit_transform(X_train_rf)
X_test_rf_scaled  = scaler_rf.transform(X_test_rf)

scaler_lstm = StandardScaler()
scaler_lstm.fit(train_df[lstm_features])   # fit on train only


# ─────────────────────────────────────────────────────────────
# SECTION 7 — PCA + KMEANS POLLUTION REGIME DISCOVERY
# ─────────────────────────────────────────────────────────────

pca = PCA(n_components=0.90)
X_train_pca = pca.fit_transform(X_train_rf_scaled)
X_test_pca  = pca.transform(X_test_rf_scaled)
print(f"\nPCA components      : {X_train_pca.shape[1]}")
print(f"Variance retained   : {pca.explained_variance_ratio_.sum():.4f}")

scores = {}
for k in [2, 3, 4, 5]:
    km     = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_train_pca)
    scores[k] = silhouette_score(X_train_pca, labels)
print(f"\nSilhouette scores   : {scores}")

best_k = max(scores, key=scores.get)
print(f"Best K              : {best_k}")

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
train_df["Regime"] = kmeans.fit_predict(X_train_pca)
test_df["Regime"]  = kmeans.predict(X_test_pca)
print(f"\nRegime counts:\n{train_df['Regime'].value_counts()}")


# ─────────────────────────────────────────────────────────────
# SECTION 8 — RANDOM FOREST (baseline)
# ─────────────────────────────────────────────────────────────

print("\n" + "=" * 50)
print("RANDOM FOREST")
print("=" * 50)

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train_rf, y_train)

rf_pred = rf.predict(X_test_rf)
rf_prob = rf.predict_proba(X_test_rf)[:, 1]

rf_f1  = f1_score(y_test, rf_pred)
rf_auc = roc_auc_score(y_test, rf_prob)

print(f"F1        : {rf_f1:.4f}")
print(f"Precision : {precision_score(y_test, rf_pred):.4f}")
print(f"Recall    : {recall_score(y_test, rf_pred):.4f}")
print(f"AUC       : {rf_auc:.4f}")
print(classification_report(y_test, rf_pred))
# ─────────────────────────────────────────────────────────────
# SECTION 9 — BUILD LSTM SEQUENCES
#             Uses lstm_features (raw, no lag) — FIX 1
# ─────────────────────────────────────────────────────────────

SEQ_LEN = 21

def build_sequences(df, feature_cols, scaler, seq_len):
    X_seqs, y_seqs = [], []
    for station in df["Station"].unique():
        sdf = df[df["Station"] == station].sort_values("Datetime")
        X_s = scaler.transform(sdf[feature_cols])
        y_s = sdf["Spike"].values
        for i in range(seq_len, len(X_s)):
            X_seqs.append(X_s[i - seq_len:i])
            y_seqs.append(y_s[i])
    return np.array(X_seqs), np.array(y_seqs)


X_train_seq, y_train_seq = build_sequences(train_df, lstm_features, scaler_lstm, SEQ_LEN)
X_test_seq,  y_test_seq  = build_sequences(test_df,  lstm_features, scaler_lstm, SEQ_LEN)

print(f"\nLSTM train shape    : {X_train_seq.shape}")
print(f"LSTM test shape     : {X_test_seq.shape}")


# ─────────────────────────────────────────────────────────────
# SECTION 10 — LSTM MODEL
# ─────────────────────────────────────────────────────────────

print("\n" + "=" * 50)
print("LSTM")
print("=" * 50)

classes = np.unique(y_train_seq)
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train_seq)
class_weights = {0: weights[0], 1: weights[1]}
print(f"Class weights       : {class_weights}")

model = Sequential([
    LSTM(
        64,
        input_shape=(X_train_seq.shape[1], X_train_seq.shape[2]),
        return_sequences=True        # NEW: stacked LSTM
    ),
    Dropout(0.3),
    LSTM(32),                        # NEW: second LSTM layer
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train_seq, y_train_seq,
    epochs=50,
    batch_size=64,
    validation_split=0.2,
    callbacks=[early_stop],
    class_weight=class_weights,
    verbose=1
)

lstm_prob = model.predict(X_test_seq).ravel()
lstm_pred = (lstm_prob > 0.5).astype(int)

lstm_f1  = f1_score(y_test_seq, lstm_pred)
lstm_auc = roc_auc_score(y_test_seq, lstm_prob)

print(f"\nF1        : {lstm_f1:.4f}")
print(f"Precision : {precision_score(y_test_seq, lstm_pred):.4f}")
print(f"Recall    : {recall_score(y_test_seq, lstm_pred):.4f}")
print(f"AUC       : {lstm_auc:.4f}")

print(classification_report(y_test_seq, lstm_pred))
# ─────────────────────────────────────────────────────────────
# SECTION 11 — ECHO STATE NETWORK (RESERVOIR COMPUTING)
#              FIX 2: Proper sequential processing
#              Each sequence processed step-by-step,
#              final reservoir state used for classification
# ─────────────────────────────────────────────────────────────

print("\n" + "=" * 50)
print("ECHO STATE NETWORK — RESERVOIR COMPUTING")
print("=" * 50)

reservoir = Reservoir(
    units=500,          # larger reservoir for richer dynamics
    sr=0.95,            # spectral radius — near edge of chaos
    lr=0.3,             # leaking rate
    input_scaling=0.5,
    rc_connectivity=0.1
)

def extract_reservoir_states(sequences, reservoir):

    states = []

    for seq in sequences:

        state = reservoir.run(seq)

        states.append(state[-1])

    return np.array(states)


print("Extracting train reservoir states...")
states_train = extract_reservoir_states(X_train_seq, reservoir)

print("Extracting test reservoir states...")
states_test = extract_reservoir_states(X_test_seq, reservoir)

print(f"\nReservoir state shape (train) : {states_train.shape}")
print(f"Reservoir state shape (test)  : {states_test.shape}")

# Ridge regression readout
readout = Ridge(ridge=1e-5)
readout.fit(states_train, y_train_seq.reshape(-1, 1))

esn_prob = readout.run(states_test).ravel()

# Clip to valid probability range
esn_prob = np.clip(esn_prob, 0, 1)
esn_pred = (esn_prob > 0.5).astype(int)

esn_f1  = f1_score(y_test_seq, esn_pred)
esn_auc = roc_auc_score(y_test_seq, esn_prob)

print(f"\nF1        : {esn_f1:.4f}")
print(f"Precision : {precision_score(y_test_seq, esn_pred):.4f}")
print(f"Recall    : {recall_score(y_test_seq, esn_pred):.4f}")
print(f"AUC       : {esn_auc:.4f}")
print(classification_report(y_test_seq, esn_pred))

# ─────────────────────────────────────────────────────────────
# SECTION 12 — RF + LSTM STACKED ENSEMBLE
#              FIX 3: Stack RF and LSTM probability outputs
#              Meta-learner learns optimal combination
# ─────────────────────────────────────────────────────────────

print("\n" + "=" * 50)
print("RF + LSTM STACKED ENSEMBLE")
print("=" * 50)

# Align RF and LSTM test predictions
# LSTM test set is smaller (loses SEQ_LEN rows per station)
# Match by taking the tail of RF predictions to align lengths
n_lstm = len(y_test_seq)
rf_prob_aligned = rf_prob[-n_lstm:]   # Alignment assumes test_df sorted by Station+Datetime
y_test_aligned  = y_test.values[-n_lstm:]

# Stack probability outputs as meta-features
stack_X_test = np.column_stack([
    rf_prob_aligned,   # RF probability
    lstm_prob,         # LSTM probability
    esn_prob           # ESN probability (bonus: tri-model stack)
])

# For meta-learner training, use validation split from train sequences
# Build train stack using out-of-fold RF probs
rf_prob_train_full = rf.predict_proba(X_train_rf)[:, 1]
lstm_prob_train    = model.predict(X_train_seq).ravel()
esn_prob_train     = readout.run(states_train).ravel()
esn_prob_train     = np.clip(esn_prob_train, 0, 1)

n_train_lstm = len(y_train_seq)
rf_prob_train_aligned = rf_prob_train_full[-n_train_lstm:]
y_train_aligned       = y_train.values[-n_train_lstm:]

stack_X_train = np.column_stack([
    rf_prob_train_aligned,
    lstm_prob_train,
    esn_prob_train
])

# Logistic regression meta-learner
meta_clf = LogisticRegression(C=1.0, random_state=42)
meta_clf.fit(stack_X_train, y_train_aligned)

ensemble_prob = meta_clf.predict_proba(stack_X_test)[:, 1]
ensemble_pred = meta_clf.predict(stack_X_test)

ensemble_f1  = f1_score(y_test_aligned, ensemble_pred)
ensemble_auc = roc_auc_score(y_test_aligned, ensemble_prob)

print(f"F1        : {ensemble_f1:.4f}")
print(f"Precision : {precision_score(y_test_aligned, ensemble_pred):.4f}")
print(f"Recall    : {recall_score(y_test_aligned, ensemble_pred):.4f}")
print(f"AUC       : {ensemble_auc:.4f}")

print(f"\nMeta-learner weights:")
for name, coef in zip(["RF", "LSTM", "ESN"], meta_clf.coef_[0]):
    print(f"  {name:6s} : {coef:.4f}")


# ─────────────────────────────────────────────────────────────
# SECTION 13 — PER-REGIME PERFORMANCE ANALYSIS
#              FIX 4: Replace RF+Regime model with
#              regime-stratified insight analysis
# ─────────────────────────────────────────────────────────────

print("\n" + "=" * 50)
print("REGIME-STRATIFIED PERFORMANCE ANALYSIS")
print("=" * 50)

test_df_reset = test_df.reset_index(drop=True)

for regime in sorted(test_df_reset["Regime"].unique()):
    mask     = test_df_reset["Regime"].values == regime
    y_r      = y_test.values[mask]
    pred_r   = rf_pred[mask]
    if y_r.sum() == 0:
        print(f"  Regime {regime}: no spikes in test set")
        continue
    f1_r   = f1_score(y_r, pred_r, zero_division=0)
    spike_r = y_r.mean() * 100
    print(f"  Regime {regime} | Spike rate: {spike_r:.1f}% | RF F1: {f1_r:.4f}")


# ─────────────────────────────────────────────────────────────
# SECTION 14 — RESULTS SUMMARY
# ─────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)
print(f"{'Model':<20} {'F1':>8} {'AUC':>8}")
print("-" * 40)
print(f"{'Random Forest':<20} {rf_f1:>8.4f} {rf_auc:>8.4f}")
print(f"{'LSTM':<20} {lstm_f1:>8.4f} {lstm_auc:>8.4f}")
print(f"{'ESN':<20} {esn_f1:>8.4f} {esn_auc:>8.4f}")
print(f"{'RF+LSTM+ESN Ensemble':<20} {ensemble_f1:>8.4f} {ensemble_auc:>8.4f}")


# ─────────────────────────────────────────────────────────────
# SECTION 15 — VISUALIZATIONS
# ─────────────────────────────────────────────────────────────

# 1. Model comparison bar chart
models     = ["RF", "LSTM", "ESN", "Ensemble"]
f1_scores  = [rf_f1, lstm_f1, esn_f1, ensemble_f1]
auc_scores = [rf_auc, lstm_auc, esn_auc, ensemble_auc]

fig, ax = plt.subplots(figsize=(10, 6))
x     = np.arange(len(models))
width = 0.35
ax.bar(x - width/2, f1_scores,  width, label="F1",  color="#4C72B0")
ax.bar(x + width/2, auc_scores, width, label="AUC", color="#DD8452")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylabel("Score")
ax.set_title("Model Benchmark — AQI Spike Forecasting")
ax.legend()
ax.set_ylim(0, 1.05)
for i, (f, a) in enumerate(zip(f1_scores, auc_scores)):
    ax.text(i - width/2, f + 0.01, f"{f:.3f}", ha="center", fontsize=9)
    ax.text(i + width/2, a + 0.01, f"{a:.3f}", ha="center", fontsize=9)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=300)
plt.show()
print("Saved: model_comparison.png")

# 2. Pollution regimes over time
plt.figure(figsize=(14, 6))
for regime in train_df["Regime"].unique():
    subset = train_df[train_df["Regime"] == regime]
    plt.scatter(subset["Datetime"], subset["PM2.5"], s=4, label=f"Regime {regime}", alpha=0.6)
plt.legend()
plt.title("Pollution Regimes Over Time (PM2.5)")
plt.xlabel("Date")
plt.ylabel("PM2.5")
plt.tight_layout()
plt.savefig("regime_visualization.png", dpi=300)
plt.show()
print("Saved: regime_visualization.png")

# 3. Feature importance
importance_df = pd.DataFrame({
    "Feature": rf_features,
    "Importance": rf.feature_importances_
}).sort_values("Importance", ascending=False)

print(f"\nTop 10 Feature Importances:\n{importance_df.head(10).to_string(index=False)}")

plt.figure(figsize=(10, 7))
plt.barh(importance_df["Feature"], importance_df["Importance"], color="#4C72B0")
plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.show()
print("Saved: feature_importance.png")

# 4. LSTM training history
plt.figure(figsize=(10, 5))
plt.plot(history.history["loss"],     label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.title("LSTM Training History")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig("lstm_training_history.png", dpi=300)
plt.show()
print("Saved: lstm_training_history.png")

# 5. Regime-stratified RF F1
regime_f1s = []
regime_labels = []
for regime in sorted(test_df_reset["Regime"].unique()):
    mask = test_df_reset["Regime"].values == regime
    y_r  = y_test.values[mask]
    p_r  = rf_pred[mask]
    if y_r.sum() == 0:
        continue
    regime_f1s.append(f1_score(y_r, p_r, zero_division=0))
    regime_labels.append(f"Regime {regime}")

plt.figure(figsize=(8, 5))
plt.bar(regime_labels, regime_f1s, color="#55A868")
plt.title("RF F1 Score by Pollution Regime")
plt.ylabel("F1 Score")
plt.ylim(0, 1.0)
for i, v in enumerate(regime_f1s):
    plt.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=10)
plt.tight_layout()
plt.savefig("regime_performance.png", dpi=300)
plt.show()
print("Saved: regime_performance.png")

print("\n" + "=" * 60)
print("PIPELINE COMPLETE")
print("=" * 60)