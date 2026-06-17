# What Predicts Systolic Blood Pressure? A Regression Analysis of the Framingham Heart Study

**Question:** Which demographic, lifestyle, and clinical factors are independently associated with systolic blood pressure (sysBP), after adjusting for other risk factors, among adults aged 32–70 in the Framingham Heart Study?

## Data

The [Framingham Heart Study](https://en.wikipedia.org/wiki/Framingham_Heart_Study) dataset (n = 4,240; analytic sample n = 3,658 after removing rows with missing values on the predictors used here) contains demographic, behavioral, and clinical risk factors collected from participants, along with their systolic and diastolic blood pressure.

## Approach

1. **Baseline model** — simple linear regression of sysBP on age alone. Age explains about 15% of the variance in systolic BP on its own.
2. **Full model** — all 12 candidate predictors (age, education, smoking status, cigarettes/day, BP medication use, prevalent hypertension, diabetes, total cholesterol, diastolic BP, BMI, heart rate, glucose). Several predictors (current smoking, cigarettes/day, diabetes, BMI) are not statistically significant once the others are accounted for.
3. **Variable selection** — forward stepwise selection by AIC. The selected model keeps 8 of the 12 predictors and matches the full model's adjusted R² (0.730 vs. 0.730) with a third fewer parameters — the dropped predictors were carrying no real signal.
4. **Diagnostics** — residual and leverage plots, Breusch-Pagan test for heteroscedasticity, Shapiro-Wilk test for normality, Durbin-Watson test for autocorrelation, VIF for multicollinearity, and Cook's distance for influential observations.

## Final model

`sysBP ~ diaBP + prevalentHyp + age + BPMeds + glucose + education + heartRate + totChol`

Adjusted R² = 0.730. All eight predictors are statistically significant (p < 0.05).

![Coefficient plot](coefficient_plot.png)

Diastolic BP and a prior hypertension diagnosis are by far the strongest predictors — unsurprising given how directly they relate to systolic pressure, but a useful sanity check that the model recovers a clinically sensible result. Age, BP medication use, glucose, and heart rate all carry smaller but still significant positive effects; education has a small negative effect, consistent with its common role as a socioeconomic proxy in cardiovascular risk studies.

![Model comparison](model_comparison_bar.png)

The 8-predictor model captures essentially all the explanatory power of the full 12-predictor model. This is the practical payoff of stepwise selection: a simpler, more interpretable model with no real loss of fit.

![Systolic vs diastolic BP by hypertension history](sysbp_diabp_scatter.png)

## Diagnostics

![Diagnostic panel](diagnostics_panel.png)

- **Linearity:** the residuals-vs-fitted plot shows no strong systematic curve, so the linearity assumption holds reasonably well.
- **Normality:** the Q-Q plot shows a right-skewed deviation in the upper tail, confirmed by a significant Shapiro-Wilk test (p < .001). This is a known feature of blood pressure data, which is naturally right-skewed; with n = 3,658, the regression's coefficient estimates remain reliable by the central limit theorem, but the standard errors are likely slightly off.
- **Homoscedasticity:** the Breusch-Pagan test is significant (p < .001), indicating heteroscedasticity — residual variance increases somewhat at higher fitted values. A practical fix would be to refit with heteroscedasticity-robust (HC) standard errors, or to model log(sysBP) instead.
- **Independence:** Durbin-Watson ≈ 2.0 (p = .57), no evidence of autocorrelation — expected, since these are cross-sectional, not repeated-measures, data.
- **Multicollinearity:** all VIFs are below 2, well under the common threshold of 5, so multicollinearity is not a concern for this model.
- **Influential points:** roughly 6% of observations exceed the conventional Cook's distance threshold of 4/n — a typical share for a dataset this size using that rule of thumb, not a sign of a structural problem.

## A note on a correction made during this writeup

The original coursework version of this analysis manually defined a 6-predictor "final model" that wasn't actually the output of the stepwise procedure — it had dropped two predictors (education and total cholesterol) that the AIC-based stepwise search and the full model both find significant. Re-running the stepwise search from scratch in Python recovers the same 8-predictor model implied by the AIC trace, with a lower AIC and BIC than the 6-predictor version. The result above reflects the actual stepwise-selected model.

## Limitations

This is cross-sectional data, so the model describes association, not causation. Likely confounders not in the dataset — physical activity, diet, alcohol use, family history — could shift some of these estimates. The heteroscedasticity and non-normal residuals suggest the linear specification isn't a perfect fit for blood pressure's underlying distribution; a log transformation or robust standard errors would be a natural next step.

## Files

- `framingham_analysis.py` — data loading, model fitting, and diagnostics
- `make_plots.py` — figure generation
- `model_comparison.csv`, `final_model_coefficients.csv` — exported result tables
- `framingham.csv` — the dataset (public, from the Framingham Heart Study teaching set)

## Tools

Python (pandas, statsmodels, scipy, matplotlib, seaborn)
