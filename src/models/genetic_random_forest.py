# ==============================================================================
# SCRIPT V2.0 (NESTED CROSS-VALIDATION PIPELINE)
# MODEL: Random Forest (RF)
# NOVELTIES: Complete Metrics, Runtime_Sec, Full Excel Exports & 300 DPI Plots.
# ==============================================================================

!pip install pygad fairlearn scipy seaborn pandas numpy openpyxl -q

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import f1_score
from fairlearn.metrics import equalized_odds_difference
from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds
from fairlearn.preprocessing import CorrelationRemover
import pygad

warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
FILE_PATH = "clean_german_credit.csv"

config_map = {
    "clean_compas.csv": {"target": "two_year_recid", "sensitive": "race"},
    "clean_adult.csv": {"target": "income", "sensitive": "race"},
    "clean_student_mat.csv": {"target": "class", "sensitive": "sex"},
    "clean_german_credit.csv": {"target": "Risk", "sensitive": "Sex"},
    "clean_hepatitisC.csv": {"target": "Target", "sensitive": "Sex"},
    "clean_bank.csv": {"target": "y", "sensitive": "marital"}
}

if FILE_PATH not in config_map:
    raise ValueError(f"❌ Configuration not defined for {FILE_PATH}")

TARGET_COL = config_map[FILE_PATH]["target"]
SENSITIVE_COL = config_map[FILE_PATH]["sensitive"]
DATASET_NAME = FILE_PATH.split('.')[0]
OUTPUT_DIR = f"NESTED_RF_{DATASET_NAME}"
SEED = 42

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def set_seed(seed=42):
    np.random.seed(seed)

def cohen_d(x, y):
    n1, n2 = len(x), len(y)
    v1, v2 = np.var(x, ddof=1), np.var(y, ddof=1)
    s_pooled = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    return (np.mean(x) - np.mean(y)) / s_pooled if s_pooled != 0 else 0

def calculate_hypervolume(f1_array, bias_array):
    points = np.column_stack((f1_array, 1.0 - bias_array))
    is_efficient = np.ones(points.shape[0], dtype=bool)
    for i, c in enumerate(points):
        if is_efficient[i]:
            is_efficient[is_efficient] = np.any(points[is_efficient] > c, axis=1) | np.any(points[is_efficient] == c, axis=1)
            is_efficient[i] = True
    pareto_points = points[is_efficient]
    pareto_points = pareto_points[np.argsort(pareto_points[:, 0])]
    hv, last_x = 0.0, 0.0
    for x, y_val in pareto_points:
        if x > last_x:
            hv += (x - last_x) * y_val
            last_x = x
    return hv

def get_group_reweighing_weights(y_train, A_train):
    """
    Calcula los pesos de Group Reweighing para mitigar el sesgo en el dataset de entrenamiento.
    """
    # Convertir a Series/Arrays de Pandas/NumPy para asegurar alineación de índices
    y_vec = pd.Series(y_train).reset_index(drop=True)
    a_vec = pd.Series(A_train).reset_index(drop=True)
    
    n_samples = len(y_vec)
    weights = np.ones(n_samples, dtype=np.float64)
    
    # Crear un DataFrame temporal para agrupar de forma segura
    df_temp = pd.DataFrame({'A': a_vec, 'Y': y_vec})
    
    # Iterar sobre las combinaciones únicas de Atributo Protegido (a) y Etiqueta (y)
    for (a_val, y_val), group_indices in df_temp.groupby(['A', 'Y']).groups.items():
        # P(A = a, Y = y) observado
        p_observed = len(group_indices) / n_samples
        
        # P(A = a) y P(Y = y) esperados bajo independencia
        p_a = np.sum(a_vec == a_val) / n_samples
        p_y = np.sum(y_vec == y_val) / n_samples
        p_expected = p_a * p_y
        
        # Peso W = P_expected / P_observed
        if p_observed > 0:
            weight_val = p_expected / p_observed
            weights[group_indices] = weight_val

    return weights

# --- DATA PREPROCESSING ---
set_seed(SEED)
df = pd.read_csv(FILE_PATH).dropna().reset_index(drop=True)
y = LabelEncoder().fit_transform(df[TARGET_COL])
X_raw = df.drop([TARGET_COL, SENSITIVE_COL], axis=1)
X_encoded = pd.get_dummies(X_raw, drop_first=True)
A_encoded = LabelEncoder().fit_transform(df[SENSITIVE_COL])

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X_encoded), columns=X_encoded.columns)

# --- NESTED CV PIPELINE ---
print(f"\n🚀 Starting Nested CV for '{FILE_PATH}' using Random Forest...")
outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
nested_results = []
alphas_list = [0.1, 0.3, 0.5, 0.7, 0.9]

for outer_fold, (train_outer_idx, test_outer_idx) in enumerate(outer_cv.split(X_scaled, y)):
    X_train_out, X_test_out = X_scaled.iloc[train_outer_idx], X_scaled.iloc[test_outer_idx]
    y_train_out, y_test_out = y[train_outer_idx], y[test_outer_idx]
    A_train_out, A_test_out = A_encoded[train_outer_idx], A_encoded[test_outer_idx]
    
    base_clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=SEED, n_jobs=-1)
    
    # Baseline 1: Base
    t0 = time.time()
    base_clf.fit(X_train_out, y_train_out)
    y_p_base = base_clf.predict(X_test_out)
    t_base = time.time() - t0
    nested_results.append({
        "Outer_Fold": outer_fold, "Method": "Base", 
        "F1": f1_score(y_test_out, y_p_base), 
        "Bias": equalized_odds_difference(y_test_out, y_p_base, sensitive_features=A_test_out),
        "Runtime_Sec": round(t_base, 4)
    })
    
    # Baseline 2: Group Reweighing
    t0 = time.time()
    w_gr = get_group_reweighing_weights(y_train_out, A_train_out)
    base_clf.fit(X_train_out, y_train_out, sample_weight=w_gr)
    y_p_gr = base_clf.predict(X_test_out)
    t_gr = time.time() - t0
    nested_results.append({
        "Outer_Fold": outer_fold, "Method": "GroupReweighing", 
        "F1": f1_score(y_test_out, y_p_gr), 
        "Bias": equalized_odds_difference(y_test_out, y_p_gr, sensitive_features=A_test_out),
        "Runtime_Sec": round(t_gr, 4)
    })
    
    # Baseline 3: Correlation Remover
    t0 = time.time()
    X_tr_cr_in = X_train_out.copy(); X_te_cr_in = X_test_out.copy()
    X_tr_cr_in[SENSITIVE_COL] = A_train_out; X_te_cr_in[SENSITIVE_COL] = A_test_out
    cr = CorrelationRemover(sensitive_feature_ids=[SENSITIVE_COL])
    X_tr_cr = cr.fit_transform(X_tr_cr_in); X_te_cr = cr.transform(X_te_cr_in)
    base_clf.fit(X_tr_cr, y_train_out); y_p_cr = base_clf.predict(X_te_cr)
    t_cr = time.time() - t0
    nested_results.append({
        "Outer_Fold": outer_fold, "Method": "CorrRemover", 
        "F1": f1_score(y_test_out, y_p_cr), 
        "Bias": equalized_odds_difference(y_test_out, y_p_cr, sensitive_features=A_test_out),
        "Runtime_Sec": round(t_cr, 4)
    })

    # Baseline 4: Fairlearn EG
    try:
        t0 = time.time()
        eg = ExponentiatedGradient(base_clf, constraints=EqualizedOdds())
        eg.fit(X_train_out, y_train_out, sensitive_features=A_train_out)
        y_p_eg = eg.predict(X_test_out)
        t_eg = time.time() - t0
        nested_results.append({
            "Outer_Fold": outer_fold, "Method": "Fairlearn_EG", 
            "F1": f1_score(y_test_out, y_p_eg), 
            "Bias": equalized_odds_difference(y_test_out, y_p_eg, sensitive_features=A_test_out),
            "Runtime_Sec": round(t_eg, 4)
        })
    except:
        pass

    # GA Loop
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    group_indices_train_out = pd.Series(zip(A_train_out, y_train_out)).groupby(lambda x: x).indices
    
    for alpha in alphas_list:
        t0_ga = time.time()
        def fitness_func(ga_instance, solution, solution_idx):
            inner_fitnesses = []
            for tr_in_idx, val_in_idx in inner_cv.split(X_train_out, y_train_out):
                X_tr_in, X_val_in = X_train_out.iloc[tr_in_idx], X_train_out.iloc[val_in_idx]
                y_tr_in, y_val_in = y_train_out[tr_in_idx], y_train_out[val_in_idx]
                A_tr_in, A_val_in = A_train_out[tr_in_idx], A_train_out[val_in_idx]
                
                w_vec = np.ones(len(y_tr_in))
                gr_in_indices = pd.Series(zip(A_tr_in, y_tr_in)).groupby(lambda x: x).indices
                for i, idx in enumerate(gr_in_indices.values()):
                    w_vec[idx] = abs(solution[i]) + 1e-6
                
                m_eval = RandomForestClassifier(n_estimators=30, max_depth=6, random_state=SEED, n_jobs=-1)
                m_eval.fit(X_tr_in, y_tr_in, sample_weight=w_vec)
                y_v = m_eval.predict(X_val_in)
                
                f1_in = f1_score(y_val_in, y_v, zero_division=0)
                bias_in = equalized_odds_difference(y_val_in, y_v, sensitive_features=A_val_in)
                inner_fitnesses.append((alpha * f1_in) + ((1 - alpha) * (1 - bias_in)))
            return np.mean(inner_fitnesses)

        ga = pygad.GA(num_generations=10, num_parents_mating=2, fitness_func=fitness_func,
                      sol_per_pop=6, num_genes=len(group_indices_train_out),
                      suppress_warnings=True, random_seed=SEED)
        ga.run()
        
        best_sol, _, _ = ga.best_solution()
        fw_out = np.ones(len(y_train_out))
        for i, idx in enumerate(group_indices_train_out.values()):
            fw_out[idx] = abs(best_sol[i]) + 1e-6
        
        final_ga_clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=SEED, n_jobs=-1)
        final_ga_clf.fit(X_train_out, y_train_out, sample_weight=fw_out)
        y_p_ga_test = final_ga_clf.predict(X_test_out)
        t_ga = time.time() - t0_ga
        
        nested_results.append({
            "Outer_Fold": outer_fold, "Method": f"GA_a{alpha}", 
            "F1": f1_score(y_test_out, y_p_ga_test), 
            "Bias": equalized_odds_difference(y_test_out, y_p_ga_test, sensitive_features=A_test_out),
            "Runtime_Sec": round(t_ga, 4)
        })

# --- STATISTICAL ANALYSIS & EXCEL ---
df_res = pd.DataFrame(nested_results)
df_desc = df_res.groupby('Method').agg({
    'F1': ['mean', 'std'], 'Bias': ['mean', 'std'], 'Runtime_Sec': ['mean', 'std']
}).reset_index()
df_desc.columns = ['Method', 'F1_Mean', 'F1_Std', 'Bias_Mean', 'Bias_Std', 'Runtime_Sec_Mean', 'Runtime_Sec_Std']

hv_results = []
for fold in range(5):
    fold_df = df_res[df_res['Outer_Fold'] == fold]
    ga_fold = fold_df[fold_df['Method'].str.contains('GA_a')]
    hv_val = calculate_hypervolume(ga_fold['F1'].values, ga_fold['Bias'].values)
    hv_results.append({'Outer_Fold': fold, 'Pareto_Hypervolume': round(hv_val, 4)})
df_hv = pd.DataFrame(hv_results)

stats_final = []
competitors = ['Base', 'GroupReweighing', 'CorrRemover', 'Fairlearn_EG']
for alpha in alphas_list:
    ga_vals_f1 = df_res[df_res['Method'] == f'GA_a{alpha}']['F1']
    ga_vals_bias = df_res[df_res['Method'] == f'GA_a{alpha}']['Bias']
    for comp in competitors:
        comp_df = df_res[df_res['Method'] == comp]
        if not comp_df.empty:
            for metric, ga_vals in [('F1', ga_vals_f1), ('Bias', ga_vals_bias)]:
                comp_vals = comp_df[metric]
                _, p = mannwhitneyu(ga_vals, comp_vals)
                d = cohen_d(ga_vals, comp_vals)
                stats_final.append({
                    'Proposed_Method': f'GA (α={alpha})', 'Baseline': comp, 'Metric': metric,
                    'p_value': round(p, 5), 'Cohen_d': round(d, 4), 'Significant_p_005': 'Yes' if p < 0.05 else 'No'
                })
df_stats = pd.DataFrame(stats_final)

excel_path = os.path.join(OUTPUT_DIR, f"Results_NestedCV_RF_{DATASET_NAME}.xlsx")
with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    df_desc.to_excel(writer, sheet_name='Descriptive Metrics', index=False)
    df_stats.to_excel(writer, sheet_name='Hypothesis Testing', index=False)
    df_hv.to_excel(writer, sheet_name='Pareto Hypervolume', index=False)

# --- 300 DPI PLOT GENERATION ---
df_means = df_res.groupby('Method').mean(numeric_only=True).reset_index()

# 1. Pareto Front
plt.figure(figsize=(8, 5))
ga_pareto = df_means[df_means['Method'].str.contains("GA_")].sort_values("Bias")
plt.plot(ga_pareto['Bias'], ga_pareto['F1'], 'r--o', label='Proposed GA (Nested CV)')
for m in competitors:
    r = df_means[df_means['Method'] == m]
    if not r.empty:
        plt.scatter(r['Bias'], r['F1'], s=150, label=m, edgecolors='k')
plt.xlabel("Bias (Equalized Odds Difference)", fontsize=11)
plt.ylabel("F1-Score", fontsize=11)
plt.title(f"Pareto Trade-off Front (RF)", fontsize=12)
plt.legend(frameon=True); plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(OUTPUT_DIR, f"pareto_front_{DATASET_NAME}.png"), dpi=300, bbox_inches='tight')
plt.close()

# 2. Stability Boxplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
methods_to_plot = ['Base', 'GroupReweighing', 'GA_a0.5', 'CorrRemover', 'Fairlearn_EG']
avail_methods = [m for m in methods_to_plot if m in df_res['Method'].values]
sns.boxplot(data=df_res[df_res['Method'].isin(avail_methods)], x='Method', y='F1', ax=ax1, palette="Set2")
sns.boxplot(data=df_res[df_res['Method'].isin(avail_methods)], x='Method', y='Bias', ax=ax2, palette="Set2")
ax1.set_title(f"F1-Score Stability (RF)"); ax1.tick_params(axis='x', rotation=30)
ax2.set_title(f"Fairness Stability (RF)"); ax2.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, f"stability_boxplots_{DATASET_NAME}.png"), dpi=300, bbox_inches='tight')
plt.close()

# 3. Sensitivity Plot
df_sens = df_res[df_res['Method'].str.contains("GA_a")].copy()
df_sens['alpha'] = df_sens['Method'].str.extract(r'(\d+\.\d+)').astype(float)
df_sens_agg = df_sens.groupby('alpha').agg({'F1': ['mean', 'std'], 'Bias': ['mean', 'std']})
fig, ax1 = plt.subplots(figsize=(8, 5)); ax2 = ax1.twinx()
ax1.plot(df_sens_agg.index, df_sens_agg[('F1', 'mean')], 'b-o', label='F1-Score')
ax1.fill_between(df_sens_agg.index, df_sens_agg[('F1', 'mean')] - df_sens_agg[('F1', 'std')], df_sens_agg[('F1', 'mean')] + df_sens_agg[('F1', 'std')], color='blue', alpha=0.15)
ax2.plot(df_sens_agg.index, df_sens_agg[('Bias', 'mean')], 'r--s', label='Bias')
ax2.fill_between(df_sens_agg.index, df_sens_agg[('Bias', 'mean')] - df_sens_agg[('Bias', 'std')], df_sens_agg[('Bias', 'mean')] + df_sens_agg[('Bias', 'std')], color='red', alpha=0.15)
ax1.set_xlabel("Trade-off Parameter α", fontsize=11)
ax1.set_ylabel("F1-Score", color='blue', fontsize=11); ax2.set_ylabel("Bias (Equalized Odds)", color='red', fontsize=11)
plt.title(f"Sensitivity Analysis of Alpha (RF)", fontsize=12)
plt.savefig(os.path.join(OUTPUT_DIR, f"alpha_sensitivity_{DATASET_NAME}.png"), dpi=300, bbox_inches='tight')
plt.close()

print(f"✅ Finished RF pipeline. All plots and Excel saved to {OUTPUT_DIR}")