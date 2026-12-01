import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from src.feature_engineering import ResumeJDFeatureExtractor

def main():
    os.makedirs("models", exist_ok=True)
    df = pd.read_csv("dataset/synthetic_dataset.csv")

    le = LabelEncoder()
    y = le.fit_transform(df["label"])

    train_df, test_df, y_train, y_test = train_test_split(
        df, y, test_size=0.20, random_state=42, stratify=y
    )

    extractor = ResumeJDFeatureExtractor(n_components=30)
    X_train = extractor.fit(train_df["resume_text"], train_df["job_description"]).transform(
        train_df["resume_text"], train_df["job_description"]
    )
    X_test = extractor.transform(test_df["resume_text"], test_df["job_description"])

    # Hyperparameter-tuned XGBoost
    xgb_base = XGBClassifier(eval_metric="mlogloss", random_state=42)
    xgb_search = RandomizedSearchCV(
        xgb_base,
        param_distributions={
            "n_estimators": (100, 150, 200),
            "max_depth": (3, 4, 6),
            "learning_rate": (0.05, 0.08, 0.12),
            "subsample": (0.8, 1.0)
        },
        n_iter=6, cv=3, scoring="f1_macro", random_state=42, n_jobs=-1
    )
    xgb_search.fit(X_train, y_train)
    best_xgb = xgb_search.best_estimator_

    models = {
        "Baseline_LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42))
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=2, random_state=42
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42
        ),
        "Tuned_XGBoost": best_xgb
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    best_model = None
    best_name = ""
    best_f1 = -1.0

    print("=== TUNED MODEL COMPARISON (5-Fold CV + Noisy Holdout Test Set) ===\n")
    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro")
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)

        test_acc = accuracy_score(y_test, preds)
        test_f1 = f1_score(y_test, preds, average="macro")
        test_auc = roc_auc_score(y_test, probs, multi_class="ovr", average="macro")

        results.append({
            "Model": name,
            "CV_Macro_F1": round(cv_scores.mean(), 4),
            "Test_Accuracy": round(test_acc, 4),
            "Test_Macro_F1": round(test_f1, 4),
            "Test_ROC_AUC": round(test_auc, 4)
        })

        if test_f1 > best_f1:
            best_f1 = test_f1
            best_model = model
            best_name = name

    results_df = pd.DataFrame(results).sort_values(by="Test_Macro_F1", ascending=False)
    print(results_df.to_string(index=False))
    results_df.to_csv("models/model_comparison.csv", index=False)

    # Save feature importance from Tuned XGBoost for interpretability
    fi_df = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": best_xgb.feature_importances_
    }).sort_values(by="Importance", ascending=False)
    fi_df.to_csv("models/feature_importance.csv", index=False)
    print("\nTop 5 Most Predictive Features:\n", fi_df.head(5).to_string(index=False))

    # Probability calibration for reliable 0-100 matching scores
    calibrated_model = CalibratedClassifierCV(best_model, cv=3, method="isotonic")
    calibrated_model.fit(X_train, y_train)

    joblib.dump(calibrated_model, "models/best_model.joblib")
    joblib.dump(extractor, "models/feature_extractor.joblib")
    joblib.dump(le, "models/label_encoder.joblib")

    test_df = test_df.copy()
    test_df["y_true"] = le.inverse_transform(y_test)
    test_df["y_pred"] = le.inverse_transform(calibrated_model.predict(X_test))
    test_df.to_csv("models/test_predictions.csv", index=False)

    print(f"\nSaved calibrated best model ({best_name}) and feature importance to 'models/'!")

if __name__ == "__main__":
    main()
