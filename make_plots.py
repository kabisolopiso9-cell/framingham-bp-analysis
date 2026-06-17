import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import OLSInfluence
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns

matplotlib.rcParams['figure.dpi'] = 150
sns.set_theme(style="whitegrid", font_scale=1.0)
PRIMARY = "#2E5C8A"
ACCENT = "#C0504D"
GREY = "#7f7f7f"

df = pd.read_csv('framingham.csv', lineterminator='\r')
df.columns = [c.strip() for c in df.columns]
predictors_full = ['age','education','currentSmoker','cigsPerDay','BPMeds',
                    'prevalentHyp','diabetes','totChol','diaBP','BMI','heartRate','glucose']
clean = df.dropna(subset=['sysBP'] + predictors_full).copy()

final_vars = ['diaBP','prevalentHyp','age','BPMeds','glucose','education','heartRate','totChol']
formula_final = 'sysBP ~ ' + ' + '.join(final_vars)
final_model = smf.ols(formula_final, data=clean).fit()

resid = final_model.resid
fitted = final_model.fittedvalues
influence = OLSInfluence(final_model)
cooks_d = influence.cooks_distance[0]
std_resid = influence.resid_studentized_internal
n, p = clean.shape[0], len(final_vars) + 1

# ---------------- Figure 1: 4-panel diagnostics ----------------
fig, axes = plt.subplots(2, 2, figsize=(11, 9))

ax = axes[0, 0]
sns.scatterplot(x=fitted, y=resid, ax=ax, color=PRIMARY, alpha=0.35, s=18, edgecolor='none')
sns.regplot(x=fitted, y=resid, ax=ax, scatter=False, lowess=True, color=ACCENT, line_kws={'linewidth': 2})
ax.axhline(0, color=GREY, linestyle='--', linewidth=1)
ax.set_title('Residuals vs Fitted', fontsize=12, weight='bold')
ax.set_xlabel('Fitted values'); ax.set_ylabel('Residuals')

ax = axes[0, 1]
sm.qqplot(resid, line='s', ax=ax, markerfacecolor=PRIMARY, markeredgecolor='none', alpha=0.4)
ax.set_title('Normal Q-Q', fontsize=12, weight='bold')
ax.get_lines()[1].set_color(ACCENT)
ax.get_lines()[1].set_linewidth(2)

ax = axes[1, 0]
sqrt_std_resid = np.sqrt(np.abs(std_resid))
sns.scatterplot(x=fitted, y=sqrt_std_resid, ax=ax, color=PRIMARY, alpha=0.35, s=18, edgecolor='none')
sns.regplot(x=fitted, y=sqrt_std_resid, ax=ax, scatter=False, lowess=True, color=ACCENT, line_kws={'linewidth': 2})
ax.set_title('Scale-Location', fontsize=12, weight='bold')
ax.set_xlabel('Fitted values'); ax.set_ylabel(r'$\sqrt{|Standardized\ residuals|}$')

ax = axes[1, 1]
leverage = influence.hat_matrix_diag
sns.scatterplot(x=leverage, y=std_resid, ax=ax, color=PRIMARY, alpha=0.35, s=18, edgecolor='none')
ax.axhline(0, color=GREY, linestyle='--', linewidth=1)
thresh = 4 / n
flagged = cooks_d > thresh
ax.scatter(leverage[flagged], std_resid[flagged], color=ACCENT, s=18, alpha=0.6, label="Cook's D > 4/n")
ax.set_title('Residuals vs Leverage', fontsize=12, weight='bold')
ax.set_xlabel('Leverage'); ax.set_ylabel('Standardized residuals')
ax.legend(fontsize=9, loc='upper right')

plt.tight_layout()
plt.savefig('diagnostics_panel.png', bbox_inches='tight')
plt.close()

# ---------------- Figure 2: Coefficient / effect plot ----------------
conf = final_model.conf_int()
coef_df = pd.DataFrame({
    'variable': final_model.params.index,
    'estimate': final_model.params.values,
    'lower': conf[0].values,
    'upper': conf[1].values
})
coef_df = coef_df[coef_df['variable'] != 'Intercept'].sort_values('estimate')

name_map = {
    'diaBP': 'Diastolic BP (+1 mmHg)',
    'prevalentHyp': 'Prior hypertension (yes vs no)',
    'age': 'Age (+1 year)',
    'BPMeds': 'On BP medication (yes vs no)',
    'glucose': 'Glucose (+1 mg/dL)',
    'education': 'Education (+1 level)',
    'heartRate': 'Heart rate (+1 bpm)',
    'totChol': 'Total cholesterol (+1 mg/dL)',
}
coef_df['label'] = coef_df['variable'].map(name_map)

fig, ax = plt.subplots(figsize=(8, 5.5))
colors = [ACCENT if v < 0 else PRIMARY for v in coef_df['estimate']]
ax.hlines(y=coef_df['label'], xmin=coef_df['lower'], xmax=coef_df['upper'], color=colors, linewidth=2.5, alpha=0.8)
ax.scatter(coef_df['estimate'], coef_df['label'], color=colors, s=60, zorder=3)
ax.axvline(0, color=GREY, linestyle='--', linewidth=1)
ax.set_xlabel('Effect on systolic BP (mmHg), 95% CI')
ax.set_title("What predicts systolic blood pressure?\nFinal model coefficients (n=3,658)", fontsize=13, weight='bold')
plt.tight_layout()
plt.savefig('coefficient_plot.png', bbox_inches='tight')
plt.close()

# ---------------- Figure 3: diaBP vs sysBP by hypertension status ----------------
fig, ax = plt.subplots(figsize=(8, 6))
clean['Hypertension history'] = clean['prevalentHyp'].map({0: 'No', 1: 'Yes'})
sns.scatterplot(data=clean.sample(1200, random_state=1), x='diaBP', y='sysBP',
                 hue='Hypertension history', hue_order=['No', 'Yes'], palette=[PRIMARY, ACCENT],
                 alpha=0.45, s=22, ax=ax)
for grp, color in zip([0, 1], [PRIMARY, ACCENT]):
    sub = clean[clean['prevalentHyp'] == grp]
    sns.regplot(data=sub, x='diaBP', y='sysBP', scatter=False, ax=ax, color=color, line_kws={'linewidth': 2.5})
ax.set_title('Systolic vs diastolic blood pressure,\nby prior hypertension status', fontsize=13, weight='bold')
ax.set_xlabel('Diastolic BP (mmHg)'); ax.set_ylabel('Systolic BP (mmHg)')
ax.legend(title='Hypertension history')
plt.tight_layout()
plt.savefig('sysbp_diabp_scatter.png', bbox_inches='tight')
plt.close()

# ---------------- Figure 4: model comparison ----------------
m1 = smf.ols('sysBP ~ age', data=clean).fit()
m_full = smf.ols('sysBP ~ ' + ' + '.join(predictors_full), data=clean).fit()
models = pd.DataFrame({
    'model': ['Age only\n(1 predictor)', 'Stepwise-selected\n(8 predictors)', 'Full model\n(12 predictors)'],
    'adj_r2': [m1.rsquared_adj, final_model.rsquared_adj, m_full.rsquared_adj]
})
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(models['model'], models['adj_r2'], color=[GREY, PRIMARY, GREY], width=0.55)
for bar, val in zip(bars, models['adj_r2']):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.015, f"{val:.3f}", ha='center', fontsize=11, weight='bold')
ax.set_ylim(0, 0.85)
ax.set_ylabel('Adjusted R²')
ax.set_title('Adding predictors beyond the stepwise set\nadds complexity, not explanatory power', fontsize=12, weight='bold')
plt.tight_layout()
plt.savefig('model_comparison_bar.png', bbox_inches='tight')
plt.close()

print("All figures saved.")
