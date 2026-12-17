# Student Outcome Prediction on OULAD — Machine Learning Project

**Author:** Rudnic Otilia

## Project Overview (`oulad_classification_regression_experiments.ipynb`)

This project implements an end-to-end machine learning workflow on the **Open University Learning Analytics Dataset (OULAD)** (`CB_OUALD_train.csv` and `CB_OUALD_test.csv`) to predict student outcomes across two distinct tasks: **multi-class classification** (`final_result`: *Distinction*, *Pass*, *Fail*, *Withdrawn*) and **continuous regression** (`final_coursework_score`).

The workflow is structured around iterative experimentation and ablation analysis:
1. **Exploratory Data Analysis (EDA):** Examining feature types, distributions, missing values, class imbalance, and correlations with both targets to guide preprocessing and metric selection.
2. **Preprocessing & Leakage Prevention:** Imputing missing values and IQR-detected outliers, standardizing numerical features, and encoding categorical variables within `scikit-learn` pipelines (`OneHotEncoder` for categorical predictors and `LabelEncoder` for the classification target).
3. **Classification & Ablation Study:** Benchmarking a baseline `DecisionTreeClassifier`, running controlled hyperparameter ablation experiments (`max_depth`, `min_samples_leaf`, `criterion`), comparing against a `RandomForestClassifier` ensemble, and analyzing confusion matrices alongside per-class Precision, Recall, and F1-score.
4. **Regression, Regularization & Non-Linear Models:** Establishing a `LinearRegression` baseline, evaluating L2 (`Ridge`) and L1 (`Lasso`) regularization across varying `alpha` values, exploring `DecisionTreeRegressor` and `RandomForestRegressor`, and inspecting train vs. validation/test error curves (`MAE` / `MSE`) to assess bias, variance, and overfitting.

## 1. Exploratory Data Analysis (EDA)

### 1.1 Attribute Types and Value Ranges

The tables below present the descriptive statistics for the analyzed attributes. For the continuous numerical variables, we observe that `total_clicks_early` shows a very high data variation (a high standard deviation compared to the mean) and potential extreme values (the maximum being `12783`), while `mean_score_early` has a few missing values (`18770` valid entries out of a total of `18802`). The categorical attributes (`highest_education` and `age_band`) have no missing data, being completely populated, and are divided into 5 and 3 unique classification categories, respectively.

| Statistic | `total_clicks_early` | `mean_score_early` |
| ----- | ----- | ----- |
| **count** | 18802.000000 | 18770.000000 |
| **mean** | 791.462557 | 74.364529 |
| **std** | 860.590991 | 17.155703 |
| **min** | 0.000000 | 0.000000 |
| **25%** | 262.000000 | 66.500000 |
| **50%** | 523.000000 | 78.333333 |
| **75%** | 1004.750000 | 86.666667 |
| **max** | 12783.000000 | 100.000000 |

*Table 1: Statistics for continuous numerical attributes*

| Attribute | Non-Null Values | Unique Values |
| ----- | ----- | ----- |
| `highest_education` | 18802 | 5 |
| `age_band` | 18802 | 3 |

*Table 2: Statistics for discrete / categorical attributes*

Visual analysis of the distributions highlights several essential characteristics of the dataset:

* **Numerical Attributes (Boxplots):** The `mean_score_early` variable exhibits a left-skewed distribution, with a concentration of averages in the 65–85 range and numerous outliers in the low-grade area. In contrast, `total_clicks_early` is strongly right-skewed, with a high density of small values and a long tail of outliers exceeding the 2000-click threshold.

![Boxplot: mean_score_early](images/fig1_boxplot_mean_score.png)

![Boxplot: total_clicks_early](images/fig2_boxplot_total_clicks.png)

* **Categorical Attributes (Bar charts):** A major demographic imbalance is observed. The `0-35` age group is dominant, while the other groups have a much smaller share. From an educational standpoint, the majority of students fall under *A Level or Equivalent* and *Lower Than A Level*, whereas *Post Graduate Qualification* or *No Formal quals* are extremely rare.

![Distribution of age bands](images/fig3_distribution_age_band.png)

![Distribution of education levels](images/fig4_distribution_highest_education.png)

### 1.2 Class Balance Analysis

Analyzing the target variable `final_result` indicates a significant class imbalance in the dataset. The absolute majority class is `Pass` (approximately 9000 instances), with more than double the weight of the next classes, `Fail` and `Withdrawn`. The minority class is `Distinction` (around 2000 instances). Due to this imbalance, a model could become biased toward predominantly predicting the `Pass` class. Therefore, overall accuracy will not be sufficient for evaluation; using metrics such as **Precision**, **Recall**, and **F1-score** is crucial.

![Class Balance: final_result](images/fig5_class_balance_final_result.png)

### 1.3 Attribute Correlation Analysis

Correlation analysis reveals the following relationships between attributes and target variables:

* **Numerical Attribute vs. Classification (`mean_score_early` vs. `final_result`):** There is a clear distinction in grade averages depending on the final result. Students in the `Distinction` category predictably have a high median (over 80), followed by those with `Pass`. The `Fail` and `Withdrawn` categories have similar distributions, with lower medians and a wider dispersion of low grades.

* **Categorical Attribute vs. Classification (`highest_education` vs. `final_result`):** From the proportions heatmap, we observe that all students, regardless of education level, have a high `Pass` rate (between 41% and 51%). However, those with higher education (*Post Graduate*) have a significantly higher proportion of `Distinction` (30%) compared to the other groups.

* **Categorical Attribute vs. Regression (`highest_education` vs. `final_coursework_score`):** Previous educational level has a visible, though not defining, impact on the final grade. Students with *Post Graduate Qualification* achieve higher scores on average, but variance remains high across all educational categories.

* **Numerical Attributes vs. Regression (Pearson Matrix):** The `mean_score_early` variable shows a very strong positive correlation (`0.82`) with the regression target, `final_coursework_score`. This indicates a high level of informational redundancy, suggesting that the grade obtained early in the course is an excellent (almost directly proportional) predictor of the final grade. In contrast, `total_clicks_early` has a weak correlation (`0.29`) with the final grade.

![Correlation: mean_score_early vs final_result](images/corelatie-mean_score_early-vs-final-result.png)

![Correlation: highest_education vs final_result](images/corelatie-highest-education-vs-final-result.png)

![Correlation: highest_education vs final_coursework_score](images/corelatie-highest_education-vs-final-coursework_score.png)

![Pearson Correlation Matrix - Numerical Attributes](images/matrice-de-corelatie-atribute-numerice.png)

## 2. Data Preprocessing

### 2.1 Missing Data for an Attribute

To address the missing data issue, I initially generated a list of all affected columns. Although attributes like `date_unregistration` have a huge volume of missing values (`15,260`), this is structurally normal (it represents students who did not withdraw). Therefore, I decided to keep and impute missing values for attributes with real predictive potential.

To accomplish this task, I used the `SimpleImputer` class from the `scikit-learn` library, applying univariate strategies specific to the data type:

* **Numerical attribute (`mean_score_early`):** Had `32` missing values out of over 18,000 records. I chose an imputation strategy based on the **median**. This decision is justified by the previous Exploratory Data Analysis (EDA), where the boxplot revealed numerous outliers in the lower part of the distribution. The median is much more robust in the presence of outliers compared to the mean.

* **Categorical attribute (`imd_band`):** Had a higher number of missing values, namely `774`. Being a categorical variable (representing a band/class), mathematical operations like mean or median cannot be applied. Therefore, I used the **most frequent value** imputation strategy, replacing null values with the mode of the distribution.

| Attribute | Missing Values Count |
| ----- | ----- |
| `date_unregistration` | 15260 |
| `clicks_resource` | 5786 |
| `clicks_url` | 5593 |
| `imd_band` | 774 |
| `clicks_glossary` | 60 |
| `clicks_homepage` | 60 |
| `clicks_forumng` | 60 |
| `clicks_externalquiz` | 60 |
| `clicks_oucollaborate` | 60 |
| `clicks_htmlactivity` | 60 |
| `clicks_dataplus` | 60 |
| `clicks_dualpane` | 60 |
| `clicks_subpage` | 60 |
| `clicks_quiz` | 60 |
| `clicks_sharedsubpage` | 60 |
| `clicks_repeatactivity` | 60 |
| `clicks_ouwiki` | 60 |
| `clicks_questionnaire` | 60 |
| `clicks_oucontent` | 60 |
| `clicks_ouelluminate` | 60 |
| `clicks_freq_init` | 60 |
| `refs_oucontent` | 60 |
| `clicks_page` | 57 |
| `mean_score_early` | 32 |

*Table 3: Columns requiring imputation (containing missing values)*

### 2.2 Extreme Values (Outliers)

| Attribute | Outliers Count | Percentage (%) | Maximum Value |
| ----- | ----- | ----- | ----- |
| `clicks_page` | 3988 | 21.21 | 1034.865620 |
| `clicks_ouwiki` | 2629 | 13.98 | 372.000000 |
| `n_assessments_early` | 2086 | 11.09 | 6.000000 |
| `submission_rate_early` | 2086 | 11.09 | 1.000000 |
| `clicks_oucollaborate` | 2064 | 10.98 | 110.000000 |
| `clicks_quiz` | 1733 | 9.22 | 4535.000000 |
| `clicks_forumng` | 1464 | 7.79 | 6355.000000 |
| `refs_oucontent` | 1404 | 7.47 | 4816.530089 |
| `clicks_oucontent` | 1383 | 7.36 | 4914.000000 |
| `total_clicks_early` | 1292 | 6.87 | 12783.000000 |

*Table 4: Overview of outliers*

To identify and treat extreme values (outliers), I implemented the **Interquartile Range (IQR)** method. Initially, I generated a summary table calculating the number and percentage of outliers for all continuous numerical attributes, using standard limits ($Q1 - 1.5 \times IQR$ and $Q3 + 1.5 \times IQR$). This overview helped me observe which columns are most affected (for example, `clicks_page` with over 21% outliers).

For treatment, I selected the `total_clicks_early` attribute, whose strongly skewed distribution was already highlighted during visual exploration (boxplot). The process consisted of the following steps:

* **Identifying bounds:** Using the IQR method, I calculated the upper bound at `2118.88`.

* **Quantification:** I identified `1292` instances (approximately `6.87%` of the total) exceeding this limit, considered extreme values (with the initial maximum reaching `12783` clicks).

* **Treatment via imputation:** Since removing these rows would have resulted in losing nearly 7% of the dataset, I opted to replace them. Values exceeding the upper bound as well as those below the lower bound were replaced with the column's **median**. I chose the median because, unlike the mean, it is not distorted by the presence of outliers.

Post-imputation data verification confirms the effectiveness of the treatment: the maximum value of the `total_clicks_early` attribute was corrected, dropping from `12783` to `2117`.

### 2.3 Data Standardization

**Attribute selection:** I extracted all numeric columns, excluding the regression target variable, `final_coursework_score`. This resulted in a set of 29 input attributes.

**Justification for standardization:** Calculating descriptive statistics (minimum, maximum, mean, and range), I observed huge differences in magnitude between attributes. For example:

* The previously treated attribute, `total_clicks_early_fara_outliers`, had a range of `2117` (varying between 0 and 2117).

* Other attributes had extremely small ranges (e.g., `submission_rate_early` varies between 0 and 1).

Without standardization, attributes with large absolute values would completely dominate the cost function of optimization algorithms, drastically decreasing model performance and accuracy, as coefficients would try to compensate for the scale imbalance.

**Application and verification:** To solve this issue, I applied `StandardScaler` from the `scikit-learn` library to the entire set of selected numerical attributes. This method transforms the data so that each attribute has a mean of `0` and a standard deviation of `1`.

After applying the transformation, I re-checked the value ranges. As seen in the data, although the ranges vary slightly depending on each attribute's specific distribution (e.g., the minimum for `date_registration` became `-5.08` and the maximum `4.91`), all data is now brought into a comparable value space, eliminating the risk of quantitative bias introduced by different measurement scales.

As proof of the standardization process's effectiveness, the table below presents a sample of attributes with very different initial measurement scales and their minimum and maximum values before and after applying `StandardScaler`.

| Attribute | Min (Before) | Max (Before) | Min (After) | Max (After) |
| ----- | ----- | ----- | ----- | ----- |
| `studied_credits` | 30.00 | 430.00 | -1.36 | 9.43 |
| `date_registration` | -311.00 | 167.00 | -5.08 | 4.91 |
| `clicks_quiz` | 0.00 | 4535.00 | -0.56 | 21.72 |
| `total_clicks_early_fara_outliers` | 0.00 | 2117.00 | -1.31 | 3.25 |

*Table 5: Comparison of value ranges before and after standardization (excerpt)*

## 3. Machine Learning Experiments

### 3.1 Classification

#### 1. Data Preparation and Attribute Encoding

To ensure a fair evaluation and prevent **data leakage** from the validation set to the training set, I implemented a preprocessing `Pipeline` using `scikit-learn`. It "learns" the transformations (`fit`) exclusively on the training data and applies them (`transform`) uniformly to the validation data.

Since classification algorithms require numerical inputs, I applied the following encoding methods:

* **`LabelEncoder`:** Used strictly to encode the target variable (`final_result`), transforming text labels (`Distinction`, `Fail`, `Pass`, `Withdrawn`) into discrete values.

* **`OneHotEncoder`:** Applied to categorical predictor attributes. This approach prevents the algorithm from falsely inferring a mathematical ordering relationship between nominal categories (such as region or gender), transforming each category into a distinct binary column.

In parallel, numerical attributes were passed through the median imputation and standardization (`StandardScaler`) pipeline established in previous steps.

#### 2. Establishing the Baseline Model

To have a reference point for evaluating subsequent experiments, I trained a first classification model using a **Decision Tree Classifier** with default hyperparameters. On the validation set, this baseline model achieved an overall accuracy of `0.47`.

![Confusion Matrix - Baseline Decision Tree](images/matrice-confuzie-decision-tree.png)

Analyzing the classification report and confusion matrix, we can make the following observations:

* The effect of the class imbalance identified in the EDA stage is evident. The model performs best on the majority class `Pass` (F1-score: `0.60`).

* There are major difficulties separating the `Withdrawn` and `Fail` classes (F1-scores of `0.33` and `0.35`, respectively).

* The confusion matrix shows that the model tends to predict the `Pass` class too often (with numerous `Fail` or `Withdrawn` instances erroneously classified as such).

This behavior highlights the limitations of an unconstrained tree and the need to refine the model through ablation techniques and hyperparameter tuning.

#### 3. Step Logging (Ablation Methodology)

To improve baseline performance and understand hyperparameter influence, I ran a series of controlled experiments on the `DecisionTreeClassifier`. I varied three main parameters:

* `max_depth`: to control the maximum depth of the tree and prevent overfitting.

* `min_samples_leaf`: to force the model to create more general leaves (with more instances).

* `criterion`: the function measuring the quality of a split (`gini` vs. `entropy`).

The experiment results are summarized in Table 6, sorted descending by the **F1-macro** score. (*Legend: **Bold** indicates the best value for the respective metric on the test set.*)

| `max_depth` | `min_samples_leaf` | `criterion` | Acc Train | Acc Test | Precision (m) | Recall (m) | F1 (m) |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| 10 | 1 | entropy | 0.6483 | **0.5757** | 0.5431 | **0.4616** | **0.4816** |
| 10 | 20 | gini | 0.6300 | 0.5745 | 0.5394 | 0.4543 | 0.4731 |
| 5 | 1 | gini | 0.5842 | 0.5751 | **0.5660** | 0.4485 | 0.4720 |
| 10 | 5 | gini | 0.6466 | 0.5751 | 0.5397 | 0.4520 | 0.4707 |
| 10 | 1 | gini | 0.6586 | 0.5691 | 0.5298 | 0.4479 | 0.4661 |
| 15 | 1 | gini | 0.8032 | 0.5321 | 0.4698 | 0.4373 | 0.4474 |
| None | 1 | gini | 1.0000 | 0.4719 | 0.4196 | 0.4192 | 0.4193 |

*Table 6: Ablation Experiments for Decision Tree*

**Result Interpretation:**

1. **Severe overfitting in the baseline model:** The model with `max_depth=None` completely memorized the training set (Acc Train: `1.0000`), but failed massively on unseen data (F1: `0.4193`). The tree grew until every leaf became pure, capturing all the noise in the data.

2. **Effect of regularization (Depth):** Restricting the maximum depth to 10 (and even 5) acted as a strong regularization mechanism. Although training accuracy dropped, overall test performance increased significantly (a jump from `0.41` to `0.48` for F1-macro).

3. **Split criterion and generalization:** The best model obtained (first row) is restricted to depth 10, using the `entropy` criterion (information gain) instead of `gini`. Additionally, second place goes to a model enforcing a minimum of 20 instances per leaf (`min_samples_leaf=20`), demonstrating that stopping splits prematurely helps smooth out unnecessary data variations (noise).

4. **Impact of Class Imbalance:** As highlighted in EDA, the target variable distribution is heavily disproportionate: `Pass` dominates the dataset, while `Distinction` has much lower support. This dictates model behavior, making it biased toward predicting the majority class to quickly minimize error. Therefore, **Accuracy** offers a misleadingly optimistic picture (~57%), masked by the large volume of correct predictions for `Pass`. In reality, overall performance is much better reflected by the **F1-macro score** (~0.48 for the best model).

Thus, the best Decision Tree classification model was established at `max_depth=10`, using the `entropy` criterion.

#### 4. Improving Performance with Random Forest

To combat the limitations and instability of a single Decision Tree, I implemented an ensemble algorithm: **Random Forest**. Fixing the number of trees at 100 (`n_estimators=100`), I varied `max_depth` and `min_samples_leaf`.

| `max_depth` | `min_samples_leaf` | Acc Train | Acc Test | Precision (m) | Recall (m) | F1 (m) |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| None | 1 | 1.0000 | 0.5994 | 0.5914 | **0.4694** | **0.4959** |
| 15 | 1 | 0.8565 | 0.6028 | 0.6099 | 0.4611 | 0.4887 |
| 15 | 10 | 0.6864 | **0.6040** | **0.6221** | 0.4595 | 0.4882 |
| 15 | 5 | 0.7401 | 0.6009 | 0.6175 | 0.4572 | 0.4856 |
| 12 | 10 | 0.6626 | 0.5989 | 0.6157 | 0.4460 | 0.4717 |
| 12 | 5 | 0.6922 | 0.5955 | 0.6058 | 0.4450 | 0.4703 |
| 10 | 1 | 0.6748 | 0.5926 | 0.6110 | 0.4360 | 0.4599 |

*Table 7: Ablation Experiments for Random Forest*

#### 5. Result Interpretation and Final Model Selection

* **Superior performance:** Random Forest clearly outperforms the single Decision Tree, achieving the best overall values for both accuracy (~60%) and F1-macro score (~0.49).

* **Choosing the optimal configuration:** Although the unconstrained depth configuration (`max_depth=None`) reaches the best F1-macro (`0.4959`), it completely memorizes the training set (Acc Train = `1.0`). To ensure robust generalization and avoid extreme overfitting, the best model is the one with `max_depth=15` and `min_samples_leaf=10`. This configuration achieves the highest test accuracy (`0.6040`) and the best macro precision (`0.6221`), maintaining a very competitive F1-score (`0.4882`) without memorizing the data.

#### 6. Confusion Matrix Analysis (Optimized DT vs. Random Forest)

Comparing the matrix of the best Decision Tree (`depth=10`) with that of the Random Forest model (`depth=15, min_samples_leaf=10`), we observe how the ensemble mechanism stabilizes predictions while highlighting limitations imposed by data imbalance:

* **Superior performance on the majority class:** Random Forest identifies the `Pass` class much better (`2075` correct instances vs. `1887` for Decision Tree). This ability to capture dominant class patterns is the main reason overall accuracy rises to `60.4%`.

* **Mitigating severe errors (Noise):** The Decision Tree is visibly more unstable, tending to make extreme confusions—for example, it erroneously classified `120` `Pass` students as `Distinction`. Random Forest corrects this excellently, reducing these severe errors to just `43`, demonstrating that it is a much more robust model and less prone to memorizing exceptions (overfitting).

* **The absorption trade-off:** Being a more "cautious" model, Random Forest tends to bet on the majority class when encountering uncertain instances. The direct effect is that it absorbs more instances from minority classes into the `Pass` category (e.g., `384` `Distinction` students and `562` `Fail` students are predicted as `Pass`, higher numbers compared to the DT model).

![Confusion Matrix - Optimized Decision Tree](images/decision-tree-best.png)

![Confusion Matrix - Optimized Random Forest](images/random-forest-best.png)

#### 7. Final Comparative Table - Class-Level Performance

| Algorithm (Overall Acc.) | Class | Precision | Recall | F1-Score |
| ----- | ----- | ----- | ----- | ----- |
| **Decision Tree (0.58)** | Distinction | 0.56 | **0.35** | **0.43** |
| | Fail | 0.44 | **0.35** | 0.39 |
| | Pass | **0.62** | 0.84 | 0.71 |
| | Withdrawn | 0.56 | 0.30 | 0.39 |
| **Random Forest (0.60)** | Distinction | **0.71** | 0.27 | 0.39 |
| | Fail | **0.52** | 0.32 | **0.40** |
| | Pass | 0.61 | **0.92** | **0.73** |
| | Withdrawn | **0.65** | **0.33** | **0.44** |

*Table 8: Detailed class-level comparison of classification algorithms*

**Final Classification Conclusions:**
Random Forest bases its accuracy boost on an impressive Recall on the majority `Pass` class (`0.92` vs. `0.84` for DT), resulting in an F1-score of `0.73`. Besides slight improvements for `Fail` (F1 from `0.39` to `0.40`) and `Withdrawn` (F1 from `0.39` to `0.44`), there is a massive increase in precision when detecting `Distinction` (from `0.56` to `0.71`). However, the simple Decision Tree remains slightly better at finding minority instances of `Distinction` and `Fail` (marginally higher Recall: `0.35` in both cases vs. `0.27` and `0.32`). This confirms the trade-off: Random Forest is a more cautious model that absorbs some minority instances into the dominant class, but delivers much more precise and reliable predictions overall.

### 3.2 Regression

#### 1. Preprocessing and Baseline Model

For the regression task, the objective is to predict a continuous variable (the final grade). Before training, the dataset was cleaned of records missing the target label, and classification attributes (including the target class) were removed to prevent **data leakage**.

I created a preprocessing `Pipeline`:

* **Numerical attributes** were imputed with the median and standardized (`StandardScaler`). Standardization is crucial for linear algorithms and regularization so that penalties are applied uniformly.

* **Categorical attributes** were imputed with the most frequent value and encoded using `OneHotEncoder`.

I established a simple `LinearRegression` model as the **Baseline**. Initial performances were:

* **Train:** $MAE = 5.042$, $MSE = 50.012$, $R^2 = 0.824$

* **Test:** $MAE = 5.118$, $MSE = 51.925$, $R^2 = 0.805$

Train and Test performances are very close, indicating that the baseline model does not suffer from severe overfitting and generalizes well from the start.

#### 2. Ablation Experiments: Effect of Regularization (Ridge and Lasso)

I introduced regularization terms to penalize overly large coefficients, testing **Ridge (L2 penalty)** and **Lasso (L1 penalty)** by varying the `alpha` hyperparameter on a logarithmic scale (from `0.01` to `1000`).

*(Note: for MAE and MSE we want values as low as possible; for $R^2$ we want values as close to 1 as possible.)*

| Model | Alpha | MAE (Train) | MAE (Test) | MSE (Train) | MSE (Test) | $R^2$ (Test) |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| **Baseline** | - | 5.042 | 5.118 | 50.012 | 51.925 | 0.805 |
| **Ridge (L2)** | 0.01 | 5.044 | 5.123 | 50.052 | 51.976 | 0.805 |
| | 0.10 | 5.044 | 5.123 | 50.052 | 51.976 | 0.805 |
| | 1.00 | 5.044 | 5.123 | 50.052 | 51.977 | 0.805 |
| | 10.00 | 5.045 | 5.124 | 50.053 | 51.976 | 0.805 |
| | 100.00 | 5.049 | 5.130 | 50.094 | 51.974 | 0.805 |
| | 1000.00 | 5.170 | 5.257 | 51.613 | 53.190 | 0.800 |
| **Lasso (L1)** | 0.01 | 5.043 | **5.115** | 50.118 | 51.965 | **0.805** |
| | 0.10 | 5.082 | 5.129 | 51.133 | 52.677 | 0.802 |
| | 1.00 | 5.428 | 5.482 | 55.827 | 57.031 | 0.786 |
| | 10.00 | 9.848 | 9.723 | 155.194 | 147.600 | 0.446 |
| | 100.00 | 13.189 | 12.919 | 283.788 | 266.633 | -0.000 |
| | 1000.00 | 13.189 | 12.919 | 283.788 | 266.633 | -0.000 |

*Table 9: Comparison of regression models and regularizations*

#### 3. Result Interpretation and Final Model Selection

1. **Ridge (L2) Behavior:** Ridge proved extremely stable at slight and medium increases of $\alpha$. Because Ridge shrinks coefficients toward zero (without completely canceling them), it neither degraded performance nor brought a major gain over the baseline. Only at an extreme penalty ($\alpha=1000$) does the model begin to slightly underfit, increasing MAE to `5.257`.

2. **Lasso (L1) Behavior and Massive Underfitting:** Unlike Ridge, Lasso completely zeroes out coefficients of less important attributes (acting as a feature selector). As $\alpha$ increases, Lasso destroys model complexity too quickly. At $\alpha=10$, MAE nearly doubles (`9.723`). At $\alpha=100$ and above, the model completely collapses ($R^2 = 0.000$), reducing to predicting a constant (the mean of $y$).

3. **Optimal Model:** The best result across all linear experiments was obtained with **Lasso at a very small regularization value ($\alpha=0.01$)**. It achieved a test MAE of `5.115`, marginally outperforming the Baseline (`5.118`).

![MAE Error Curves for Ridge and Lasso](images/fig13_mae_curves_ridge_lasso.png)

![Train vs Test Overfitting Check for Ridge](images/fig14_mse_overfitting_ridge.png)

**Ridge Graph Analysis (MSE Evolution vs. Alpha):**

* **Stability and generalization ($\alpha < 10^2$):** For small and medium values, curves are flat and almost parallel. The small, constant gap between Train and Test error demonstrates that the baseline learns well and does not suffer from overfitting.

* **Emergence of underfitting ($\alpha > 10^2$):** Once the penalty becomes too aggressive, both Train and Test errors rise simultaneously and abruptly. The model becomes far too rigid, losing its ability to capture real data complexity.

#### 4. Refinement: Non-Linear Models (Decision Tree and Random Forest)

To investigate whether more complex non-linear relationships exist in the data, I trained tree-based algorithms: `DecisionTreeRegressor` and `RandomForestRegressor`, varying `max_depth` and `n_estimators`.

| Model | MAE (Train) | MAE (Val) | MSE (Val) | RMSE (Val) | $R^2$ (Val) |
| ----- | ----- | ----- | ----- | ----- | ----- |
| Linear Regression (baseline) | 5.04 | 5.12 | 51.93 | 7.21 | 0.8052 |
| Ridge ($\alpha = 0.01$) | 5.04 | 5.12 | 51.98 | 7.21 | 0.8051 |
| DT `max_depth=5` | 5.24 | 5.39 | 56.90 | 7.54 | 0.7866 |
| DT `max_depth=10` | 4.26 | 5.44 | 64.72 | 8.04 | 0.7572 |
| DT `max_depth=15` | 2.50 | 6.17 | 87.06 | 9.33 | 0.6734 |
| **RF `n=100, d=10`** | 4.19 | **5.03** | **51.71** | **7.19** | **0.8060** |
| RF `n=200, d=15` | 2.95 | 5.06 | 51.95 | 7.21 | 0.8051 |
| RF `n=300, d=None` | 1.85 | 5.09 | 52.11 | 7.22 | 0.8045 |

*Table 10: Final comparative table for regression algorithms*

**Final Regression Conclusions:**

1. **Decision Tree Instability (Extreme Overfitting):** Single `DecisionTreeRegressor` models demonstrate classic overfitting. As `max_depth` increases from 5 to 15, Train error drops dramatically (from `5.24` to `2.50`), while validation performance degrades severely: MAE climbs to `6.17` and $R^2$ drops to `0.6734`.

2. **Power of the Ensemble (Random Forest):** Switching to `RandomForestRegressor` largely resolves the high variance of single trees. Thanks to bagging, the best model obtained across the entire experiment was **Random Forest (`n=100, max_depth=10`)**, achieving an MAE of `5.03` and an $R^2$ of `0.8060` on validation data.

3. **Efficiency of the Linear Baseline:** Although Random Forest is the clear winner in raw performance, the difference compared to simple `LinearRegression` is tiny (MAE `5.03` vs. `5.12`). This suggests that the fundamental relationship between predictors and target is essentially linear. Complex algorithms yield very little extra performance at a considerably higher computational cost.

#### Visualizing Overfitting (Decision Tree vs. Random Forest)

![MSE Evolution on Train vs Test for Decision Tree and Random Forest](images/fig15_mse_overfitting_dt_rf.png)

* **Left Graph (Decision Tree):** A textbook example of overfitting. Up to `max_depth=7`, both Train and Test errors decrease. After this critical threshold, the curves diverge sharply: the model keeps lowering training error (memorizing the data), while test error explodes.

* **Right Graph (Random Forest):** Clearly demonstrates why the ensemble is superior. Although Train error keeps dropping as trees get deeper, Test error remains perfectly flat and stable. The averaging mechanism (bagging) blocks the negative effects of excessive depth, preventing error growth on unseen data.
