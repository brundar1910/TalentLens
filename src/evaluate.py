import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

def main():
    df = pd.read_csv("models/test_predictions.csv")
    labels = ["Suitable", "Partially Suitable", "Unsuitable"]

    print("=== DETAILED CLASSIFICATION REPORT (TEST SET) ===\n")
    print(classification_report(df["y_true"], df["y_pred"], labels=labels, digits=4))

    cm = confusion_matrix(df["y_true"], df["y_pred"], labels=labels)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title("Confusion Matrix - Best Model")
    plt.savefig("notebooks/plots/5_confusion_matrix.png", bbox_inches="tight")
    plt.close()
    print("Saved confusion matrix plot to 'notebooks/plots/5_confusion_matrix.png'.")

    # Error Analysis: inspect misclassified or borderline predictions
    errors = df[df["y_true"] != df["y_pred"]]
    print(f"\nTotal Test Misclassifications: {len(errors)} out of {len(df)}")
    if len(errors) > 0:
        print("\n=== SAMPLE MISCLASSIFIED CASES ===")
        for idx, row in errors.head(5).iterrows():
            print(f"\n[Case {idx}] True: {row['y_true']} | Predicted: {row['y_pred']}")
            print("Resume:", row["resume_text"].replace("\n", " | "))
            print("JD:", row["job_description"].replace("\n", " | "))
    else:
        print("\nNote: Zero misclassifications on this clean synthetic split—check borderline confidence cases in README!")

if __name__ == "__main__":
    main()
