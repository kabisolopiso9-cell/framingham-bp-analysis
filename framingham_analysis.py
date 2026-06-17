import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor, OLSInfluence
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns

matplotlib.rcParams['figure.dpi'] = 150
sns.set_theme(style="whitegrid", font_scale=1.0)
PRIMARY = "#2E5C8A"
ACCENT = "#C0504D"

# ---------- Load & clean ----------
df = pd.read_csv('framingham.csv', lineterminator='\r')
df.columns = [c.strip() for c in df.columns]

predictors_full = ['age','education','currentSmoker','cigsPerDay','BPMeds',
                    'prevalentHyp','diabetes','totChol','diaBP','BMI','heartRate','glucose']
cols_needed = ['sysBP'] + predictors_full
clean = df.dropna(subset=cols_needed).copy()
print("N after dropping missing:", len(clean))

# ---------- Model 1: simple regression ----------
m1 = smf.ols('sysBP ~ age', data=clean).fit()
print("\n=== Model 1: sysBP ~ age ===")
print(m1.summary().tables[1])
print("R2:", m1.rsquared)

# ---------- Model 2: full model ----------
formula_full = 'sysBP ~ ' + ' + '.join(predictors_full)
m2 = smf.ols(formula_full, data=clean).fit()
print("\n=== Model 2: full model ===")
print(m2.summary().tables[1])

# ---------- Forward stepwise by AIC ----------
def forward_select(data, response, candidates):
    remaining = set(candidates)
    selected = []
    current_aic = smf.ols(f"{response} ~ 1", data=data).fit().aic
    improved = True
    while remaining and improved:
        improved = False
        scores = []
        for cand in remaining:
            formula = f"{response} ~ " + " + ".join(selected + [cand])
            aic = smf.ols(formula, data=data).fit().aic
            scores.append((aic, cand))
        scores.sort()
        best_aic, best_cand = scores[0]
        if best_aic < current_aic:
            remaining.remove(best_cand)
            selected.append(best_cand)
            current_aic = best_aic
            improved = True
    return selected, current_aic

selected, aic_final = forward_select(clean, 'sysBP', predictors_full)
print("\nForward-selected predictors (AIC):", selected)

formula_final = 'sysBP ~ ' + ' + '.join(selected)
final_model = smf.ols(formula_final, data=clean).fit()
print("\n=== Final model ===")
print(final_model.summary())

# ---------- Model comparison table ----------
candidates_models = {
    'age only': m1,
    'full model (12 predictors)': m2,
    'stepwise-selected model': final_model
}
rows = []
for name, mod in candidates_models.items():
    rows.append({'model': name, 'predictors': mod.df_model, 'AIC': mod.aic, 'BIC': mod.bic, 'Adj_R2': mod.rsquared_adj})
comparison = pd.DataFrame(rows)
print("\n", comparison)
comparison.to_csv('model_comparison.csv', index=False)

# ---------- Coefficient table with CI for final model ----------
conf = final_model.conf_int()
conf.columns = ['CI_lower', 'CI_upper']
coef_table = pd.DataFrame({
    'Estimate': final_model.params,
    'Std_Error': final_model.bse,
    't_value': final_model.tvalues,
    'p_value': final_model.pvalues
}).join(conf)
coef_table.to_csv('final_model_coefficients.csv')
print("\nFinal model coefficient table:\n", coef_table)

# ---------- Diagnostics ----------
resid = final_model.resid
fitted = final_model.fittedvalues

# Shapiro-Wilk (subsample if too large; Shapiro caps ~5000, we have ~3658 so fine)
shapiro_stat, shapiro_p = stats.shapiro(resid)
print(f"\nShapiro-Wilk: W={shapiro_stat:.4f}, p={shapiro_p:.3e}")

# Breusch-Pagan
bp_stat, bp_p, bp_f, bp_fp = het_breuschpagan(resid, final_model.model.exog)
print(f"Breusch-Pagan: LM={bp_stat:.2f}, p={bp_p:.3e}  -> {'HETEROSCEDASTICITY PRESENT' if bp_p < 0.05 else 'homoscedastic'}")

# Durbin-Watson
dw = durbin_watson(resid)
print(f"Durbin-Watson: {dw:.4f}")

# VIF
X = final_model.model.exog
vif_data = pd.DataFrame({
    'variable': final_model.model.exog_names,
    'VIF': [variance_inflation_factor(X, i) for i in range(X.shape[1])]
})
print("\nVIF:\n", vif_data)

# Cook's distance
influence = OLSInfluence(final_model)
cooks_d = influence.cooks_distance[0]
n = len(clean)
threshold = 4 / n
n_influential = (cooks_d > threshold).sum()
print(f"\nInfluential points (Cook's D > 4/n): {n_influential} of {n}")

print("\nDone.")
