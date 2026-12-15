# Task 4: Binary Classification with Logistic Regression (Breast Cancer Wisconsin)

**Internship:** Elevate Labs – AI & ML Internship  
**Objective:** Build a binary classifier using logistic regression, evaluate with classification metrics and ROC-AUC, tune the decision threshold, and visualize the sigmoid function.

---

## Project Structure

```text
Task_4_Logistic_Regression/
├── data/
│   └── data.csv
├── outputs/
│   ├── threshold_tuning.csv
│   ├── 01_confusion_matrix_and_roc.png
│   ├── 02_threshold_tuning.png
│   └── 03_sigmoid_curve.png
├── requirements.txt
├── task4_logistic_regression.py
└── README.md
```

---

## Steps & Results

1. **Dataset Preparation:**
   - Loaded `data.csv` (`569` samples × `33` columns), dropped `id` and the empty trailing column `Unnamed: 32` (`0` missing values remaining).
   - Encoded `diagnosis`: `Benign (B) -> 0` (`357`, `62.7%`) and `Malignant (M) -> 1` (`212`, `37.3%`).
2. **Train-Test Split & Standardization:**
   - Stratified `80% / 20%` split (`455` train / `114` test, `random_state=42`).
   - Fit `StandardScaler` on training features only and transformed both train and test sets to prevent data leakage.
3. **Model Evaluation (Default Threshold = `0.50`):**
   - Confusion Matrix: `[[71, 1], [3, 39]]` (`TN=71`, `FP=1`, `FN=3`, `TP=39`)
   - **Accuracy:** `0.9649` (`96.49%`)
   - **Precision:** `0.9750`
   - **Recall:** `0.9286`
   - **F1-Score:** `0.9512`
   - **ROC-AUC:** `0.9960`
4. **Threshold Tuning & Sigmoid Function:**
   - Evaluated thresholds from `0.10` to `0.90` (step `0.05`).
   - Tuning the threshold to **`0.25`** (or `0.30`) improved **Recall** from `0.9286` to `0.9762` (cutting false negatives from `3` down to `1` without losing precision: `0.9762`), raising **F1-Score** to `0.9762` and **Accuracy** to `0.9825`.
   - **Sigmoid Function:** $\sigma(z) = \frac{1}{1 + e^{-z}}$ maps the linear log-odds score $z = w^T x + b$ smoothly into a probability $\in (0, 1)$, visualized against test predictions in `outputs/03_sigmoid_curve.png`.

---

## How to Run

```bash
pip install -r requirements.txt
python task4_logistic_regression.py
```

---

## Interview Questions & Answers

1. **How does logistic regression differ from linear regression?**
   - Linear regression predicts continuous unbounded values minimizing MSE. Logistic regression predicts class probabilities in $(0, 1)$ by passing a linear combination through the sigmoid function and minimizing log-loss (binary cross-entropy).

2. **What is the sigmoid function?**
   - $\sigma(z) = \frac{1}{1 + e^{-z}}$, an S-shaped curve mapping any real number $z \in (-\infty, +\infty)$ to $(0, 1)$, where $z = \log\left(\frac{p}{1 - p}\right)$ is the log-odds and $z = 0$ corresponds to $p = 0.5$.

3. **What is precision vs recall?**
   - **Precision** $= \frac{TP}{TP + FP}$: out of all predicted positives, how many are truly positive (controls false alarms).
   - **Recall (Sensitivity)** $= \frac{TP}{TP + FN}$: out of all actual positives, how many did the model catch (critical in medical diagnosis where missing a malignant case is costly).

4. **What is the ROC-AUC curve?**
   - The **ROC curve** plots True Positive Rate (Recall) against False Positive Rate across all classification thresholds. **AUC** (Area Under the Curve) summarizes overall separability across thresholds ($1.0$ is perfect, $0.5$ is random; our model achieved `0.9960`).

5. **What is the confusion matrix?**
   - A $2 \times 2$ table summarizing prediction outcomes against true labels: True Negatives ($TN$), False Positives ($FP$), False Negatives ($FN$), and True Positives ($TP$), from which accuracy, precision, recall, and specificity are derived.

6. **What happens if classes are imbalanced?**
   - Standard accuracy becomes misleading (predicting only the majority class yields high accuracy), and default `0.50` thresholding favors the majority class with poor minority recall. Remedies include `class_weight='balanced'`, resampling (SMOTE/undersampling), threshold tuning, and evaluating PR-AUC / F1.

7. **How do you choose the threshold?**
   - Based on domain error costs and validation metrics: lower the threshold (e.g., `0.25` in cancer screening) when False Negatives are more dangerous than False Positives, raise it when False Positives are expensive, or pick the point maximizing F1 / Youden's $J$ on a validation set.

8. **Can logistic regression be used for multi-class problems?**
   - Yes, using **Multinomial Logistic Regression** (replacing the sigmoid with the **Softmax** function and categorical cross-entropy loss) or **One-vs-Rest (OvR)** binary classifiers.
