import math
from typing import Dict, Any, List, Tuple

STATE_TO_INT = {f"P{i}": i for i in range(9)}
INT_TO_STATE = {i: f"P{i}" for i in range(9)}

def calculate_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
    N = len(y_true)
    if N == 0:
        return {}

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    overall_accuracy = correct / N

    true_ints = [STATE_TO_INT.get(t, 0) for t in y_true]
    pred_ints = [STATE_TO_INT.get(p, 0) for p in y_pred]
    
    mae = float(sum(abs(t - p) for t, p in zip(true_ints, pred_ints)) / N)

    per_state_acc = {}
    for state_idx in range(9):
        st = f"P{state_idx}"
        total_st = sum(1 for t in y_true if t == st)
        correct_st = sum(1 for t, p in zip(y_true, y_pred) if t == st and p == st)
        acc_st = (correct_st / total_st) if total_st > 0 else 0.0
        per_state_acc[st] = {
            "accuracy": acc_st,
            "correct": correct_st,
            "total": total_st
        }

    cm = [[0]*9 for _ in range(9)]
    for t_int, p_int in zip(true_ints, pred_ints):
        cm[t_int][p_int] += 1

    return {
        "overall_accuracy": overall_accuracy,
        "mae": mae,
        "per_state_accuracy": per_state_acc,
        "confusion_matrix": cm,
        "total_samples": N
    }

def calculate_event_accuracy(results_list: List[Dict[str, Any]]) -> Dict[str, float]:
    event_states = {
        "Secure needle grasp": "P1",
        "Successful puncture": "P3",
        "Needle passed through tissue": "P4",
        "Receiving-instrument grasp": "P5",
        "Needle extraction": "P6"
    }

    event_acc = {}
    for event_name, st in event_states.items():
        sub_list = [r for r in results_list if r.get("progress_state") == st]
        if sub_list:
            correct = sum(1 for r in sub_list if r.get("predicted_state") == st)
            event_acc[event_name] = float(correct / len(sub_list))
        else:
            event_acc[event_name] = 0.0

    return event_acc

def identify_top_errors(cm: List[List[int]], top_k: int = 3) -> List[Tuple[str, str, int]]:
    errors = []
    for i in range(9):
        for j in range(9):
            if i != j and cm[i][j] > 0:
                errors.append((INT_TO_STATE[i], INT_TO_STATE[j], int(cm[i][j])))
    
    errors.sort(key=lambda x: x[2], reverse=True)
    return errors[:top_k]


if __name__ == "__main__":
    y_true = ["P0", "P1", "P2", "P3", "P4"]
    y_pred = ["P0", "P1", "P2", "P4", "P4"]
    m = calculate_metrics(y_true, y_pred)
    print("Evaluator test overall accuracy:", m["overall_accuracy"], "MAE:", m["mae"])

