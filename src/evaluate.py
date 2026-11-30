import json

from src.config import REPORT_DIR, MODEL_PATH, DT_MODEL_PATH, NB_MODEL_PATH
from src.data_pipeline import load_dataset
from src.model_io import load_bundle
from src.metrics import evaluate_model


def main():

    # 1. Load Edge-IIoTset dataset
    data = load_dataset()

    print("\n========== DATASET INFORMATION ==========")
    print("Data source:", data.source)
    print("Training samples:", len(data.y_train))
    print("Testing samples:", len(data.y_test))

    # 2. Define the three trained models
    models = {
        "Decision Tree": DT_MODEL_PATH,
        "Naive Bayes": NB_MODEL_PATH,
        "Federated Learning": MODEL_PATH
    }

    results = {}

    # 3. Evaluate each model
    for name, path in models.items():

        bundle = load_bundle(path)
        model = bundle["model"]

        metrics, probabilities = evaluate_model(
            model,
            data.X_test,
            data.y_test,
            data.types_test
        )

        results[name] = metrics

        print("\n" + "=" * 50)
        print("MODEL:", name)
        print("=" * 50)

        print(f"Accuracy:             {metrics['accuracy']:.4f}")
        print(f"Precision:            {metrics['precision']:.4f}")
        print(f"Recall:               {metrics['recall']:.4f}")
        print(f"F1-score:             {metrics['f1']:.4f}")
        print(f"ROC-AUC:              {metrics['roc_auc']:.4f}")
        print(f"False Positive Rate:  {metrics['false_positive_rate']:.4f}")

        print("\nConfusion Matrix:")
        print(metrics["confusion_matrix"])

        print("\nPer-Class Detection:")
        for traffic_type, score in metrics["per_class_detection"].items():
            print(f"{traffic_type}: {score * 100:.2f}%")

    # 4. Display final model comparison
    print("\n\n========== FINAL MODEL COMPARISON ==========")

    print(
        f"{'Model':22s}"
        f"{'Accuracy':12s}"
        f"{'Precision':12s}"
        f"{'Recall':12s}"
        f"{'F1-score':12s}"
    )

    print("-" * 70)

    for name, metrics in results.items():

        print(
            f"{name:22s}"
            f"{metrics['accuracy']:.4f}      "
            f"{metrics['precision']:.4f}      "
            f"{metrics['recall']:.4f}      "
            f"{metrics['f1']:.4f}"
        )

    # 5. Save evaluation results as JSON
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "evaluation_results.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\n========== REPORT SAVED ==========")
    print("Evaluation report:", report_path)


if __name__ == "__main__":
    main()