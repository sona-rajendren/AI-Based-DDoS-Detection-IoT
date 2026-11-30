import json
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path
from src.config import REPORT_DIR


def load_results():
    file_path = REPORT_DIR / "evaluation_results.json"

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def plot_confusion_matrices(results):

    for model_name, metrics in results.items():

        cm = np.array(metrics["confusion_matrix"])

        fig, ax = plt.subplots(figsize=(6, 5))

        image = ax.imshow(cm)

        ax.set_title(f"{model_name} - Confusion Matrix")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(["Normal", "DDoS"])
        ax.set_yticklabels(["Normal", "DDoS"])

        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=13
                )

        fig.colorbar(image, ax=ax)
        fig.tight_layout()

        filename = model_name.lower().replace(" ", "_")
        save_path = REPORT_DIR / f"{filename}_confusion_matrix.png"

        plt.savefig(save_path, dpi=300)
        plt.close()

        print("Saved:", save_path)


def plot_accuracy_comparison(results):

    names = list(results.keys())
    accuracy = [
        results[name]["accuracy"] * 100
        for name in names
    ]

    plt.figure(figsize=(8, 5))

    bars = plt.bar(names, accuracy)

    plt.title("Model Accuracy Comparison")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)

    for bar, value in zip(bars, accuracy):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.2f}%",
            ha="center"
        )

    plt.tight_layout()

    save_path = REPORT_DIR / "accuracy_comparison.png"
    plt.savefig(save_path, dpi=300)
    plt.close()

    print("Saved:", save_path)


def plot_metric_comparison(results):

    names = list(results.keys())

    metrics = ["precision", "recall", "f1"]

    x = np.arange(len(names))
    width = 0.25

    plt.figure(figsize=(9, 5))

    for i, metric in enumerate(metrics):

        values = [
            results[name][metric] * 100
            for name in names
        ]

        plt.bar(
            x + (i - 1) * width,
            values,
            width,
            label=metric.capitalize()
        )

    plt.title("Precision, Recall and F1-score Comparison")
    plt.ylabel("Score (%)")
    plt.xticks(x, names)
    plt.ylim(0, 100)
    plt.legend()

    plt.tight_layout()

    save_path = REPORT_DIR / "metric_comparison.png"
    plt.savefig(save_path, dpi=300)
    plt.close()

    print("Saved:", save_path)


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results = load_results()

    print("\nGenerating evaluation graphs...\n")

    plot_confusion_matrices(results)
    plot_accuracy_comparison(results)
    plot_metric_comparison(results)

    print("\nAll evaluation graphs generated successfully!")


if __name__ == "__main__":
    main()