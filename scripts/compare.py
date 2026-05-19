import pandas as pd

from common import load_json, save_json


def main():
    test_1_metrics = load_json("metrics/test_1_metrics.json")
    test_2_metrics = load_json("metrics/test_2_metrics.json")

    comparison = {
        "loss": {
            "model_after_train_1": test_1_metrics["loss"],
            "model_after_finetuning_on_train_2": test_2_metrics["loss"],
            "difference": test_2_metrics["loss"] - test_1_metrics["loss"],
        },
        "accuracy": {
            "model_after_train_1": test_1_metrics["accuracy"],
            "model_after_finetuning_on_train_2": test_2_metrics["accuracy"],
            "difference": test_2_metrics["accuracy"] - test_1_metrics["accuracy"],
        },
        "f1": {
            "model_after_train_1": test_1_metrics["f1"],
            "model_after_finetuning_on_train_2": test_2_metrics["f1"],
            "difference": test_2_metrics["f1"] - test_1_metrics["f1"],
        },
        "precision": {
            "model_after_train_1": test_1_metrics["precision"],
            "model_after_finetuning_on_train_2": test_2_metrics["precision"],
            "difference": test_2_metrics["precision"] - test_1_metrics["precision"],
        },
        "recall": {
            "model_after_train_1": test_1_metrics["recall"],
            "model_after_finetuning_on_train_2": test_2_metrics["recall"],
            "difference": test_2_metrics["recall"] - test_1_metrics["recall"],
        },
    }

    save_json(comparison, "metrics/comparison.json")

    comparison_df = pd.DataFrame(
        {
            "Metric": ["Loss", "Accuracy", "F1", "Precision", "Recall"],
            "Model after Train_1": [
                test_1_metrics["loss"],
                test_1_metrics["accuracy"],
                test_1_metrics["f1"],
                test_1_metrics["precision"],
                test_1_metrics["recall"],
            ],
            "Model after Fine-tuning on Train_2": [
                test_2_metrics["loss"],
                test_2_metrics["accuracy"],
                test_2_metrics["f1"],
                test_2_metrics["precision"],
                test_2_metrics["recall"],
            ],
        }
    )

    comparison_df["Difference"] = (
        comparison_df["Model after Fine-tuning on Train_2"]
        - comparison_df["Model after Train_1"]
    )

    comparison_df.to_csv("metrics/comparison.csv", index=False)

    print(comparison_df)


if __name__ == "__main__":
    main()
