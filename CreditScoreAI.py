import argparse
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

TRAIN_DATASET_PATH = "Datasets/credit_risk_dataset.csv"
VALIDATION_DATASET_PATH = "Datasets/credit_risk_validation.csv" 
TARGET_COLUMN = "loan_status"      # 0 = denied, 1 = approved

CATEGORICAL_COLUMNS = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file"
]

MODEL_NAME = "catboost_credit_model.cbm"

def trainAI():
    df_train=pd.read_csv(TRAIN_DATASET_PATH, sep=";")
    
    df_train["loan_int_rate"] = (
        df_train["loan_int_rate"]
        .astype(str)
        .str.replace(",", ".", regex=False)
        .astype(float)
    )

    df_train["loan_percent_income"] = (
        df_train["loan_percent_income"]
        .astype(str)
        .str.replace(",", ".", regex=False)
        .astype(float)
    )

    # completar com a mediana os valores que estao faltando
    median_loan_rate = df_train["loan_int_rate"].median()
    df_train["loan_int_rate"] = df_train["loan_int_rate"].fillna(median_loan_rate)

    df_train['person_emp_length'] = (
        df_train['person_emp_length']
        .replace("", np.nan)
        .astype(float)
        .fillna(-1)
    )

    print("Dataset shape:", df_train.shape)
    print(df_train.head())

    total_denied = (df_train["loan_status"] == 0).sum()
    mean_denied = (df_train["loan_status"] == 0).mean()
    total_approved = (df_train["loan_status"] == 1).sum()
    mean_approved = (df_train["loan_status"] == 1).mean()

    print("Denied: ", "total: ", total_denied, " avg: ", mean_denied)
    print("Approved: ",  "total: ", total_approved, " avg: ", mean_approved)

    X = df_train.drop(TARGET_COLUMN, axis=1)
    y = df_train[TARGET_COLUMN]
    
    cat_features_idx = [X.columns.get_loc(col) for col in CATEGORICAL_COLUMNS]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    train_pool = Pool(X_train, y_train, cat_features=cat_features_idx)
    test_pool = Pool(X_test, y_test, cat_features=cat_features_idx)

    model = CatBoostClassifier(
        iterations=1500,
        learning_rate=0.03,
        depth=6,
        loss_function="Logloss",
        eval_metric="AUC",
        verbose=100,
        class_weights=[1.5, 0.7],  # increase weight of class 0 (denied)
        random_seed=42
    )

    model.fit(train_pool, eval_set=test_pool)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\nAccuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    importances = model.get_feature_importance(train_pool)
    for name, imp in sorted(zip(X.columns, importances), key=lambda x: x[1], reverse=True):
        print(f"{name}: {imp:.2f}")

    model.save_model(MODEL_NAME)

    print("\nModel saved as 'catboost_credit_model.cbm'!")

    return

def testAI():
    df_validation=pd.read_csv(VALIDATION_DATASET_PATH, sep=";")

    df_validation["loan_int_rate"] = (
        df_validation["loan_int_rate"]
        .astype(str)
        .str.replace(",", ".", regex=False)
        .astype(float)
    )

    df_validation["loan_percent_income"] = (
        df_validation["loan_percent_income"]
        .astype(str)
        .str.replace(",", ".", regex=False)
        .astype(float)
    )

    df_validation['person_emp_length'] = (
        df_validation['person_emp_length']
        .astype(str)
        .str.replace(",", ".", regex=False)
        .astype(float)
    )

    df_validation['person_emp_length'] = (
        df_validation['person_emp_length']
        .replace("", np.nan)
        .astype(float)
        .fillna(-1)
    )

    # Convert to int (remove decimals)
    df_validation['person_emp_length'] = df_validation['person_emp_length'].astype(int)

    print(df_validation.head())

    model = CatBoostClassifier()
    model.load_model(MODEL_NAME)


    preds = model.predict(df_validation)
    probs = model.predict_proba(df_validation)[:, 1]

    df_validation["prediction"] = preds
    df_validation["approval_probability"] = probs

    print(df_validation[["prediction", "approval_probability"]].head())

    df_validation[["prediction", "approval_probability"]].to_csv(
        "credit_predictions.csv",
        index=False,
        encoding="utf-8"
    )

    total_denied = (df_validation["prediction"] == 0).sum()
    mean_denied = (df_validation["prediction"] == 0).mean()
    total_approved = (df_validation["prediction"] == 1).sum()
    mean_approved = (df_validation["prediction"] == 1).mean()

    print("Denied: ", "total: ", total_denied, " avg: ", mean_denied)
    print("Approved: ",  "total: ", total_approved, " avg: ", mean_approved)

    sum_denied_amount = df_validation.loc[df_validation["prediction"] == 0, "loan_amnt"].sum()
    print("Total loan amount denied:", sum_denied_amount)
    return

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run", choices=["train", "test"],
                        help="Choose which dataset to plot (train or test)", default="train")
    args=parser.parse_args()
    
    if args.run == "train":
        trainAI()
    elif args.run == "test":
        testAI()

if __name__ == "__main__":
    main()