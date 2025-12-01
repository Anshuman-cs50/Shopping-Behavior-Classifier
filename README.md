# Shopping Behavior Classifier

Command-line utility that trains a k-nearest neighbors classifier to predict
whether an online shopping session will generate revenue. The project uses
pandas for preprocessing and scikit-learn for modeling/evaluation.

### What this project demonstrates
- **End‑to‑end ML workflow**: reading raw CSV data, preprocessing, training, and
  evaluating a model from the command line.
- **Basic feature engineering**: converting categorical values such as `Month`
  and `VisitorType` into numerical features that a model can understand, and
  mapping boolean values to 0/1.
- **Model evaluation beyond accuracy**: printing both sensitivity (true
  positive rate) and specificity (true negative rate), which shows how well the
  model catches buyers vs non‑buyers.

The dataset (`shopping.csv`) is based on online shopping sessions. Each row
represents one user session with information about what pages they visited, how
long they spent, and whether they ended up making a purchase. This kind of
model can be used as a simple example of **conversion prediction** in
e‑commerce (predicting whether a session will result in revenue).

## Project Structure
- `shopping.py` — main script for data loading, training, and evaluation
- `shopping.csv` — sample dataset (UCI Online Shoppers Purchasing Intention)

## Requirements
- Python 3.9+
- pip packages: `pandas`, `scikit-learn`

Install dependencies:
```bash
pip install -r requirements.txt  # or pip install pandas scikit-learn
```

## How the model works (high level)
1. **Load data**: `shopping.py` reads the CSV into a pandas DataFrame.
2. **Encode features**:
   - `Month` is mapped from strings (`Jan`, `Feb`, …, `Dec`) to integers `0–11`.
   - `VisitorType` is mapped to `1` if the visitor is returning and `0`
     otherwise.
   - `Weekend` and `Revenue` are mapped from `True`/`False` to `1`/`0`.
3. **Split train/test**: the data is split into training and test sets using
   a fixed test size (`TEST_SIZE = 0.4`).
4. **Train model**: a **1‑nearest‑neighbor** classifier is fitted on the
   training data. For a new session, it looks at the most similar training
   session and copies its label.
5. **Evaluate**: predictions on the test set are compared to the true labels,
   and the script prints counts of correct/incorrect predictions plus
   sensitivity and specificity.

## Dataset Expectations
`shopping.py` expects a CSV with the columns specified in the docstring (e.g.
`Administrative`, `Administrative_Duration`, `ProductRelated`, `Month`,
`VisitorType`, `Weekend`, `Revenue`, etc.). Boolean columns should use
`True`/`False` values; categorical columns (`Month`, `VisitorType`) are
converted to numeric features inside the script.

## Usage
From the repository root:
```bash
python shopping.py shopping.csv
```

The script will:
1. Load and encode the dataset.
2. Split evidence/labels into train (60%) and test (40%).
3. Train a 1-nearest-neighbor classifier.
4. Print accuracy counts plus sensitivity and specificity.

Example output:
```
Correct: 4070
Incorrect: 862
True Positive Rate: 39.06%
True Negative Rate: 90.44%
```

## Modifying the Model
- Change `TEST_SIZE` in `shopping.py` to adjust the train/test ratio.
- Update `KNeighborsClassifier(n_neighbors=1)` for different `k` values or swap
  in another classifier from scikit-learn.
- Add more preprocessing (e.g. feature scaling, new derived features) in
  `load_data` if you want to experiment with model performance.

## Troubleshooting
- If you see `Usage: python shopping.py data`, ensure you passed a CSV path.
- Pandas may raise dtype warnings if columns are missing or mis-typed; confirm
  your CSV headers match the expected schema.
