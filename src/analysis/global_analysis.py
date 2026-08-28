# ==============================================================================
# GLOBAL PARETO DOMINANCE, RUNTIME ANALYSIS & LATEX GENERATOR
# Consolidates results across all (Dataset, Model) pairs.
# Generates publication-ready stacked bar charts and LaTeX tables.
# ==============================================================================

import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

excel_files = glob.glob("NESTED_*/*.xlsx")

if not excel_files:
    print("❌ No Excel files found. Run the model evaluation scripts first.")
    exit()

all_descriptive_data = []

for file_path in excel_files:
    folder_name = os.path.dirname(file_path)
    parts = folder_name.replace("NESTED_", "").split("_")
    model_name = parts[0]
    dataset_name = "_".join(parts[1:])
    
    df_desc = pd.read_excel(file_path, sheet_name='Descriptive Metrics')
    df_desc['Model'] = model_name
    df_desc['Dataset'] = dataset_name
    
    all_descriptive_data.append(df_desc)

df_global = pd.concat(all_descriptive_data, ignore_index=True)

# ------------------------------------------------------------------------------
# 1. PARETO DOMINANCE COMPUTATION
# ------------------------------------------------------------------------------
baselines = ['Base', 'GroupReweighing', 'CorrRemover', 'Fairlearn_EG']
alphas = ['GA_a0.1', 'GA_a0.3', 'GA_a0.5', 'GA_a0.7', 'GA_a0.9']

dominance_records = []
grouped = df_global.groupby(['Dataset', 'Model'])

for (dataset, model), group in grouped:
    for alpha in alphas:
        ga_row = group[group['Method'] == alpha]
        if ga_row.empty:
            continue
            
        ga_f1 = ga_row['F1_Mean'].values[0]
        ga_bias = ga_row['Bias_Mean'].values[0]
        ga_time = ga_row['Runtime_Sec_Mean'].values[0] if 'Runtime_Sec_Mean' in ga_row.columns else np.nan
        
        for base in baselines:
            base_row = group[group['Method'] == base]
            if base_row.empty:
                continue
                
            b_f1 = base_row['F1_Mean'].values[0]
            b_bias = base_row['Bias_Mean'].values[0]
            b_time = base_row['Runtime_Sec_Mean'].values[0] if 'Runtime_Sec_Mean' in base_row.columns else np.nan
            
            if (ga_f1 >= b_f1 and ga_bias <= b_bias) and (ga_f1 > b_f1 or ga_bias < b_bias):
                status = "GA Dominates Baseline"
            elif (b_f1 >= ga_f1 and b_bias <= ga_bias) and (b_f1 > ga_f1 or b_bias < ga_bias):
                status = "Baseline Dominates GA"
            else:
                status = "Trade-off (Pareto Optimal)"
                
            dominance_records.append({
                'Dataset': dataset, 'Model': model, 'Proposed_GA': alpha, 'Baseline': base,
                'GA_F1': round(ga_f1, 4), 'GA_Bias': round(ga_bias, 4),
                'GA_Runtime_Sec': round(ga_time, 2) if not np.isnan(ga_time) else "N/A",
                'Base_F1': round(b_f1, 4), 'Base_Bias': round(b_bias, 4),
                'Base_Runtime_Sec': round(b_time, 2) if not np.isnan(b_time) else "N/A",
                'Pareto_Status': status
            })

df_dominance_detailed = pd.DataFrame(dominance_records)

# ------------------------------------------------------------------------------
# 2. AGGREGATED DOMINANCE TABLE
# ------------------------------------------------------------------------------
df_summary = df_dominance_detailed.groupby(['Proposed_GA', 'Baseline', 'Pareto_Status']).size().unstack(fill_value=0)

for col in ["GA Dominates Baseline", "Baseline Dominates GA", "Trade-off (Pareto Optimal)"]:
    if col not in df_summary.columns:
        df_summary[col] = 0

df_summary['Total_Pairs'] = df_summary.sum(axis=1)
df_summary['GA_Dominance_%'] = round((df_summary['GA Dominates Baseline'] / df_summary['Total_Pairs']) * 100, 2)
df_summary['Trade-off_%'] = round((df_summary['Trade-off (Pareto Optimal)'] / df_summary['Total_Pairs']) * 100, 2)
df_summary['Baseline_Dominance_%'] = round((df_summary['Baseline Dominates GA'] / df_summary['Total_Pairs']) * 100, 2)
df_summary = df_summary.reset_index()

# ------------------------------------------------------------------------------
# 3. GENERATE GLOBAL PARETO DOMINANCE STACKED BAR CHART (300 DPI)
# ------------------------------------------------------------------------------
print("🖼️ Generating global Pareto dominance chart...")

plot_df = df_dominance_detailed.groupby(['Baseline', 'Pareto_Status']).size().unstack(fill_value=0)
for col in ["GA Dominates Baseline", "Trade-off (Pareto Optimal)", "Baseline Dominates GA"]:
    if col not in plot_df.columns:
        plot_df[col] = 0

plot_df_pct = plot_df.div(plot_df.sum(axis=1), axis=0) * 100

colors = ['#2ca02c', '#ff7f0e', '#d62728']
ax = plot_df_pct[["GA Dominates Baseline", "Trade-off (Pareto Optimal)", "Baseline Dominates GA"]].plot(
    kind='barh', stacked=True, color=colors, figsize=(10, 5), edgecolor='black', linewidth=0.8
)

plt.title("Global Pareto Dominance Analysis Across All Models & Datasets", fontsize=12, fontweight='bold')
plt.xlabel("Percentage of Evaluated Pairs (%)", fontsize=11)
plt.ylabel("Baseline Competitor", fontsize=11)
plt.legend(["GA Dominates Baseline", "Trade-off (Pareto Optimal)", "Baseline Dominates GA"], 
           bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True)

for p in ax.patches:
    width, height = p.get_width(), p.get_height()
    if width > 5:
        x, y = p.get_xy() 
        ax.text(x + width / 2, y + height / 2, f"{width:.1f}%", 
                ha='center', va='center', color='white', fontweight='bold', fontsize=9)

plt.tight_layout()
global_plot_path = "global_pareto_dominance.png"
plt.savefig(global_plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"📊 Global plot saved at: {global_plot_path}")

# ------------------------------------------------------------------------------
# 4. EXPORT AUTOMATED LATEX TABLES (.tex)
# ------------------------------------------------------------------------------
latex_file = "Latex_Tables_Report.tex"
with open(latex_file, "w") as f:
    f.write("% ==================================================================\n")
    f.write("% AUTOMATICALLY GENERATED LATEX TABLES FOR JCR MANUSCRIPT\n")
    f.write("% ==================================================================\n\n")
    
    f.write("% --- TABLE 1: AGGREGATED PARETO DOMINANCE SUMMARY ---\n")
    tex_summary = df_summary[['Proposed_GA', 'Baseline', 'GA Dominates Baseline', 'Trade-off (Pareto Optimal)', 'Baseline Dominates GA', 'GA_Dominance_%', 'Trade-off_%']].to_latex(
        index=False, 
        caption="Aggregated Pareto Dominance comparison across all evaluated datasets and machine learning models.",
        label="tab:pareto_dominance_summary",
        column_format="llccccc"
    )
    f.write(tex_summary)
    f.write("\n\n")
    
    f.write("% --- TABLE 2: CONSOLIDATED PERFORMANCE AND COMPUTATIONAL RUNTIME ---\n")
    df_latex_raw = df_global[['Dataset', 'Model', 'Method', 'F1_Mean', 'Bias_Mean', 'Runtime_Sec_Mean']] if 'Runtime_Sec_Mean' in df_global.columns else df_global[['Dataset', 'Model', 'Method', 'F1_Mean', 'Bias_Mean']]
    tex_raw = df_latex_raw.head(30).to_latex(
        index=False,
        caption="Sample of consolidated performance metrics and execution times (seconds) across experimental setups.",
        label="tab:consolidated_metrics",
        column_format="l" * len(df_latex_raw.columns)
    )
    f.write(tex_raw)

print(f"📝 LaTeX tables successfully written to: {latex_file}")

# ------------------------------------------------------------------------------
# 5. EXPORT GLOBAL REPORT TO EXCEL
# ------------------------------------------------------------------------------
output_global_excel = "Global_Pareto_Dominance_Report.xlsx"
with pd.ExcelWriter(output_global_excel, engine='openpyxl') as writer:
    df_summary.to_excel(writer, sheet_name='Aggregated Dominance', index=False)
    df_dominance_detailed.to_excel(writer, sheet_name='Detailed Pairwise Dominance', index=False)
    df_global.to_excel(writer, sheet_name='Consolidated Raw Metrics', index=False)

print(f"✅ Excel report saved at: {output_global_excel}")