# Viva Questions and Answers — Machine Learning-Based CE Adoption Study

1. Q: What is the Circular Economy?  
A: The Circular Economy (CE) is an economic system aimed at eliminating waste and continual use of resources through reuse, repair, remanufacture, and recycling, closing material loops and decoupling growth from resource consumption.

2. Q: Why focus on entrepreneurs for CE adoption?  
A: Entrepreneurs and SMEs often control product design and business models that can implement circular practices quickly; they also face resource constraints that make CE attractive for efficiency and cost savings.

3. Q: How did you construct the CE Readiness Index?  
A: The index aggregates normalized domain scores (sustainability knowledge, innovation, digital maturity, resource availability, funding access, customer demand, government incentives, circular practices) with literature-informed weights and maps the composite to Low/Moderate/High thresholds.

4. Q: How did you handle missing data?  
A: I used context-aware imputation: numeric fields imputed with median, categorical with the most frequent category, and domain-specific defaults for absent CE indicators; sensitivity checks were performed.

5. Q: How did you combine public and survey data?  
A: Public datasets (World Bank, MSME summaries, etc.) provide macro and sectoral features; survey responses provide firm-level behavioral variables. I merged by industry and used survey as validation and calibration (20% weight).

6. Q: How did you detect and correct bias in the survey?  
A: I computed occupation, industry, and firm-size distributions; applied weighting to upweight entrepreneurs and downweight students; flagged or removed low-quality/random responses based on response patterns.

7. Q: What models did you train and why?  
A: Logistic Regression for interpretability, Decision Tree for transparency, Random Forest/XGBoost/LightGBM/CatBoost for performance on tabular data; ensembles and gradient-boosted trees typically perform best for mixed-type features.

8. Q: How did you select the final model?  
A: Models were compared using stratified K-fold CV on accuracy and F1; top performers underwent randomized hyperparameter search and the best CV mean accuracy model was selected and saved.

9. Q: How do you interpret SHAP values?  
A: SHAP provides additive feature attributions per prediction; global mean absolute SHAP ranks feature importance; individual SHAP values explain which features pushed a prediction up or down.

10. Q: How is permutation importance different from SHAP?  
A: Permutation importance measures performance degradation when a feature is shuffled, capturing model reliance; SHAP attributes contributions per-instance. Both complement each other.

11. Q: How did you handle class imbalance?  
A: Used class_weight='balanced' for some models, and evaluated SMOTE for oversampling when necessary; stratified CV ensured class distributions preserved.

12. Q: Why include PCA and clustering?  
A: PCA reduces dimensionality for visualization and identifies principal variance directions; clustering segments entrepreneurs into behavioral cohorts (leaders, potential, resistant) to inform tailored recommendations.

13. Q: How were thresholds for readiness classes chosen?  
A: Thresholds were set based on normalized scores and literature guidance; 0.4 and 0.7 were chosen to separate clear low, moderate, and high readiness. Sensitivity analyses were recommended.

14. Q: How can the model be deployed in production?  
A: Save preprocessor and model artifacts, expose a REST API (Flask implemented), containerize with Docker, and host on a cloud service with a simple frontend integration.

15. Q: What are the main limitations of your study?  
A: Limited size and representativeness of the survey, incomplete coverage of India-specific public indicators, potential self-reporting bias, and simplified index weighting choices.

16. Q: How would you validate the model externally?  
A: Use independent datasets (MSME registries, firm surveys) or run targeted field validations with a sample of firms to compare predicted readiness with observed adoption.

17. Q: What ethical considerations apply?  
A: Ensure privacy of respondents, avoid decisions that unfairly discriminate against firm types, disclose model uncertainty, and use recommendations as advisory rather than deterministic.

18. Q: How does digital maturity influence CE adoption?  
A: Digital tools enable tracking, reverse logistics, and design-for-reuse; higher digital maturity often correlates with better operational capabilities to implement circular models.

19. Q: How were categorical variables encoded?  
A: Categorical variables were one-hot encoded with unknown handling in production; rare categories were grouped when appropriate.

20. Q: How do you interpret model coefficients for logistic regression?  
A: Coefficients indicate log-odds change per unit increase in standardized features; exponentiating gives odds ratios for interpretable effect sizes.

21. Q: How much did public indicators improve the model?  
A: Public indicators add contextual macro and sector signals (e.g., regional incentives, industry-level waste costs). I measured model delta with/without public features and reported improvements in CV metrics.

22. Q: How were outliers handled?  
A: Outliers in numeric features were winsorized or capped at percentile thresholds; extreme survey responses were flagged for manual review.

23. Q: How do you present explainability to non-technical stakeholders?  
A: Use SHAP summary plots, simple ranking of top drivers, example cases with driver breakdowns, and plain-language recommendations derived from drivers.

24. Q: Why use stratified K-fold?  
A: To preserve class distributions across folds, important for robust estimation and model selection with imbalanced classes.

25. Q: What are potential policy implications of your findings?  
A: Identified drivers such as funding access and innovation capability can guide targeted subsidies, training programs, and supplier incentives to accelerate CE adoption.

26. Q: How would you extend the model for temporal predictions?  
A: Incorporate time-series indicators at firm or regional level, use panel models or recurrent/temporal models, and retrain periodically with new survey waves.

27. Q: How do you ensure reproducibility?  
A: Use fixed random seeds, save preprocessor and model artifacts, provide a requirements.txt, and document data-source versions and transformations.

28. Q: How was hyperparameter tuning performed?  
A: RandomizedSearchCV over small parameter spaces with stratified CV to balance computation and performance; report CV means and choose the best model.

29. Q: Which features were most predictive?  
A: The feature importance output (permutation and SHAP) highlights top predictors—commonly firm size, sustainability knowledge, resource availability, and access to funding in this dataset.

30. Q: If you had more time, what would you add?  
A: Expand public-data mapping for India (MSME registries, CPCB sectoral waste costs), implement Bayesian calibration for the CE index, run larger hyperparameter searches, and conduct external validation.
