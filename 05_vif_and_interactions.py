"""
Definitive supplementary analyses using the EXACT reproduced-experiment pipeline
(generate_final_plots.py): TabDiff(retrain_v1/1800) + 2x original train, test=182,
10 seeds, 5-class, LabelEncoder.

Outputs to ./outputs/:
1. verify.txt          — pipeline verification vs paper numbers
2. vif_table.csv       — VIF for all 36 features (on combined train, encoded)
3. interactions.csv    — top SHAP interaction pairs (RF seed42, test set)
"""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd, numpy as np, os, json, time
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, recall_score

BASE = '.'
OUT = './outputs'
os.makedirs(OUT, exist_ok=True)

t0 = time.time()
orig = pd.read_csv(f'{BASE}/TabDiff/data/avoid/train.csv')
syn  = pd.read_csv(f'{BASE}/TabDiff/tabdiff/result/avoid/retrain_v1/1800/samples.csv')
test = pd.read_csv(f'{BASE}/smote/data/test.csv')
combined = pd.concat([syn, orig, orig], ignore_index=True)

tgt = combined.columns[-1]
Xtr = combined.drop(columns=[tgt]); ytr = combined[tgt]
Xte = test.drop(columns=[tgt]);     yte = test[tgt]
feature_names = Xtr.columns.tolist()

for c in Xtr.columns:
    if Xtr[c].dtype == 'object':
        le = LabelEncoder(); le.fit(pd.concat([Xtr[c], Xte[c]]).astype(str))
        Xtr[c] = le.transform(Xtr[c].astype(str)); Xte[c] = le.transform(Xte[c].astype(str))
tle = LabelEncoder(); tle.fit(pd.concat([ytr, yte]).astype(str))
ytr = tle.transform(ytr.astype(str)); yte = tle.transform(yte.astype(str))

log = []
log.append(f"combined train: {Xtr.shape}, test: {Xte.shape}, classes: {len(set(ytr))}")

# ===== 1. Verify pipeline =====
SEEDS = [42, 123, 456, 789, 1024, 2048, 3333, 5555, 7777, 9999]
aucs, f1s, recs = [], [], []
rf42 = None
for seed in SEEDS:
    rf = RandomForestClassifier(n_estimators=237, random_state=seed, max_depth=14,
                                min_samples_split=11, min_samples_leaf=1,
                                max_features='sqrt', class_weight='balanced', n_jobs=4)
    rf.fit(Xtr.values, ytr)
    proba = rf.predict_proba(Xte.values); pred = rf.predict(Xte.values)
    aucs.append(roc_auc_score(yte, proba, multi_class='ovr'))
    f1s.append(f1_score(yte, pred, average='weighted'))
    recs.append(recall_score(yte, pred, average='weighted'))
    if seed == 42: rf42 = rf
log.append(f"REPRO TabDiff+RF (10 seeds): AUC={np.mean(aucs):.4f}±{np.std(aucs):.4f} F1={np.mean(f1s):.4f} Recall={np.mean(recs):.4f}")
log.append("PAPER:                       AUC=0.9031±0.0033 F1=0.8131 Recall=0.8077")
with open(f'{OUT}/verify.txt','w') as f: f.write('\n'.join(log))
print('\n'.join(log), flush=True)

# ===== 2. VIF =====
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
# VIF on the ORIGINAL (non-augmented) encoded training data — the natural choice for a data-quality diagnostic
orig_enc = orig.drop(columns=[tgt]).copy()
for c in orig_enc.columns:
    if orig_enc[c].dtype == 'object':
        le = LabelEncoder(); orig_enc[c] = le.fit_transform(orig_enc[c].astype(str))
Xv = add_constant(orig_enc.astype(float))
vif_rows = []
for i, col in enumerate(Xv.columns):
    if col == 'const': continue
    vif_rows.append({'Feature': col, 'VIF': variance_inflation_factor(Xv.values, i)})
vif_df = pd.DataFrame(vif_rows).sort_values('VIF', ascending=False)
vif_df.to_csv(f'{OUT}/vif_table.csv', index=False)
print(f"\nVIF done. max={vif_df['VIF'].max():.2f}, >10 count={(vif_df['VIF']>10).sum()}, >5 count={(vif_df['VIF']>5).sum()}", flush=True)
print(vif_df.head(8).to_string(index=False), flush=True)

# ===== 3. SHAP interactions (RF seed42, test set) =====
import shap
print(f"\n[{time.time()-t0:.0f}s] computing SHAP interaction values (may take a while)...", flush=True)
expl = shap.TreeExplainer(rf42)
inter = expl.shap_interaction_values(Xte.values)   # list per class OR array
if isinstance(inter, list):
    # aggregate |interaction| across classes
    inter_abs = np.mean([np.abs(iv) for iv in inter], axis=0)   # (n, f, f)
else:
    inter_abs = np.abs(inter)
    if inter_abs.ndim == 4:  # (n, f, f, classes)
        inter_abs = inter_abs.mean(axis=-1)
mean_inter = inter_abs.mean(axis=0)   # (f, f)
np.fill_diagonal(mean_inter, 0)
pairs = []
F = len(feature_names)
for i in range(F):
    for j in range(i+1, F):
        pairs.append({'Feature_1': feature_names[i], 'Feature_2': feature_names[j],
                      'Mean_abs_SHAP_interaction': mean_inter[i, j]})
pair_df = pd.DataFrame(pairs).sort_values('Mean_abs_SHAP_interaction', ascending=False)
pair_df.to_csv(f'{OUT}/interactions.csv', index=False)
print(f"[{time.time()-t0:.0f}s] SHAP interactions done. Top-10:", flush=True)
print(pair_df.head(10).to_string(index=False), flush=True)
print("\nALL ANALYSES COMPLETE", flush=True)
