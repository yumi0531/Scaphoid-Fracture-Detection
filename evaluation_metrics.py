# evaluation_metrics.py

def calculate_metrics(prediction_results):
    """
    計算 Accuracy, Precision, Recall

    Args:
        prediction_results (list of dict): 每個預測的結果，包括：
            - TP: True Positive
            - FP: False Positive
            - FN: False Negative
            - TN: True Negative (可選)

    Returns:
        dict: 包含 Accuracy, Precision, Recall 的字典
    """
    TP = sum(result.get('TP', 0) for result in prediction_results)
    FP = sum(result.get('FP', 0) for result in prediction_results)
    FN = sum(result.get('FN', 0) for result in prediction_results)
    TN = sum(result.get('TN', 0) for result in prediction_results)  # 如果沒有 TN，將視為 0

    # 計算 Accuracy
    Accuracy = (TP + TN) / (TP + FP + FN + TN) if (TP + FP + FN + TN) > 0 else 0

    # 計算 Precision
    Precision = TP / (TP + FP) if (TP + FP) > 0 else 0

    # 計算 Recall
    Recall = TP / (TP + FN) if (TP + FN) > 0 else 0

    metrics = {
        'Accuracy': Accuracy,
        'Precision': Precision,
        'Recall': Recall
    }

    print("-" * 50)
    print(f"Accuracy: {Accuracy:.2f}")
    print(f"Precision: {Precision:.2f}")
    print(f"Recall: {Recall:.2f}")
    print("-" * 50)

    return metrics