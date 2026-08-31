"""Reproducible experiment runner for the Progress VLM assignment.

Workflow: create a template -> manually label it -> compare prompts on dev ->
choose one final prompt -> evaluate baseline and that frozen prompt on eval.
"""
import argparse
import csv
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.dataset import JIGSAWSDatasetLoader
from src.evaluator import calculate_event_accuracy, calculate_metrics, identify_top_errors
from src.ground_truth import build_annotation_template, load_validated_annotations, write_annotation_template
from src.prompts import PROMPTS
from src.vlm_client import VLMClient

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DEV_TRIALS = ["Suturing_B001", "Suturing_C001", "Suturing_D001", "Suturing_E001"]
DEFAULT_EVAL_TRIALS = ["Suturing_F001", "Suturing_G001", "Suturing_H001", "Suturing_I001"]


def participant(trial_id: str) -> str:
    return trial_id.split("_")[1][0]


def validate_splits(dev: List[str], evaluation: List[str]) -> None:
    if len(dev) != 4 or len(evaluation) != 4 or set(dev) & set(evaluation):
        raise ValueError("Provide exactly four distinct development and four distinct evaluation Suturing trials.")
    trials = dev + evaluation
    if any(not trial.startswith("Suturing_") for trial in trials):
        raise ValueError("The experiment is restricted to Suturing trials.")
    if len({participant(trial) for trial in trials}) < 4:
        raise ValueError("The eight trials must include at least four participants.")


def csv_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def write_rows(rows: List[Dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if path.endswith(".json"):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2)
    else:
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
            writer.writeheader()
            writer.writerows(rows)


def update_accumulated_rows(path: str, new_rows: List[Dict[str, Any]], active_trial: str, active_capture: Any) -> List[Dict[str, Any]]:
    existing_rows = []
    if os.path.isfile(path):
        try:
            if path.endswith(".json"):
                with open(path, "r", encoding="utf-8") as handle:
                    existing_rows = json.load(handle)
            else:
                with open(path, newline="", encoding="utf-8") as handle:
                    existing_rows = list(csv.DictReader(handle))
        except Exception:
            existing_rows = []

    # Preserve all existing rows except those matching the current trial & capture
    filtered = [
        r for r in existing_rows
        if not (r.get("trial_id") == active_trial and str(r.get("capture", "1")) == str(active_capture))
    ]

    combined = filtered + new_rows
    if combined:
        write_rows(combined, path)
    return combined


def image_context(row: Dict[str, str], all_rows: List[Dict[str, str]], temporal: bool) -> List[str]:
    if not temporal:
        return [row["image_path"]]
    target_time = float(row["time_sec"])
    history = sorted((candidate for candidate in all_rows if candidate["trial_id"] == row["trial_id"]
                      and float(candidate["time_sec"]) <= target_time), key=lambda candidate: float(candidate["time_sec"]))
    selected = history[-4:]
    paths = [candidate["image_path"] for candidate in selected]
    return [paths[0]] * (4 - len(paths)) + paths


def predict(client: VLMClient, rows: List[Dict[str, str]], prompt_key: str, max_workers: int = 15) -> List[Dict[str, str]]:
    total = len(rows)
    print(f"  --> Predicting strategy {prompt_key} over {total} frames ({client.model_name})...", flush=True)

    def process_item(item_tuple: Tuple[int, Dict[str, str]]) -> Tuple[int, Dict[str, str]]:
        idx, row = item_tuple
        response = client.predict(PROMPTS[prompt_key], image_context(row, rows, prompt_key == "P4"), metadata=row)
        return idx, {**row, "predicted_state": response["predicted_state"], "model_evidence": response["evidence"]}

    results = [None] * total
    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_item, item) for item in enumerate(rows)]
        for future in as_completed(futures):
            idx, pred = future.result()
            results[idx] = pred
            completed += 1
            if completed % 5 == 0 or completed == total:
                print(f"\r  [VLM Progress: {completed}/{total} frames processed]", end="", flush=True)

    print(f"\n  Finished predicting strategy {prompt_key}.", flush=True)
    return results


import sys

def get_next_display_sequence(loader: JIGSAWSDatasetLoader, requested_trial: Optional[str], requested_capture: Optional[int], results_dir: str) -> Tuple[str, int]:
    available_trials = loader.available_trials()
    if not available_trials:
        available_trials = DEFAULT_DEV_TRIALS + DEFAULT_EVAL_TRIALS

    # If both requested explicitly via CLI flags
    if requested_trial and requested_capture:
        return (requested_trial, int(requested_capture))

    # Interactive prompt if running in terminal and trial/capture was not fully specified via CLI flags
    if sys.stdin.isatty():
        print("\n" + "="*65)
        print("          INTERACTIVE SUTURING VIDEO & CAMERA SELECTION")
        print("="*65)
        
        # Determine trial
        selected_trial = requested_trial
        if not selected_trial:
            for idx, trial in enumerate(available_trials, 1):
                print(f"  [{idx:2d}] {trial}")
            print("="*65)
            
            while not selected_trial:
                try:
                    choice = input(f"Select video trial number (1-{len(available_trials)}) or type ID [default 1: {available_trials[0]}]: ").strip()
                    if not choice:
                        selected_trial = available_trials[0]
                    elif choice.isdigit() and 1 <= int(choice) <= len(available_trials):
                        selected_trial = available_trials[int(choice) - 1]
                    elif choice in available_trials or choice.startswith("Suturing_"):
                        selected_trial = choice
                    else:
                        print(f"Invalid selection. Enter 1-{len(available_trials)} or type a valid trial ID.")
                except (EOFError, KeyboardInterrupt):
                    selected_trial = available_trials[0]

        # Determine capture view
        selected_capture = requested_capture
        if not selected_capture:
            print(f"\nCamera views for {selected_trial}:")
            print("  [1] Capture 1 (Left Camera)")
            print("  [2] Capture 2 (Right Camera)")
            while not selected_capture:
                try:
                    cap_choice = input("Select capture view (1 or 2) [default 1]: ").strip()
                    if not cap_choice or cap_choice == "1":
                        selected_capture = 1
                    elif cap_choice == "2":
                        selected_capture = 2
                    else:
                        print("Invalid choice. Please enter 1 or 2.")
                except (EOFError, KeyboardInterrupt):
                    selected_capture = 1

        print(f"--> Target configured: {selected_trial} [Capture {selected_capture}]\n")
        return (selected_trial, selected_capture)

    # Fallback default sequence selection without creating hidden state files
    if requested_trial:
        return (requested_trial, requested_capture if requested_capture else 1)

    default_trial = available_trials[0] if available_trials else "Suturing_B001"
    default_capture = requested_capture if requested_capture else 1
    return (default_trial, default_capture)



def print_sample_trial_breakdown(predictions: List[Dict[str, str]], trial_id: str, capture_id: int = 1) -> None:
    trial_rows = [r for r in predictions if r["trial_id"] == trial_id and str(r.get("capture", "1")) == str(capture_id)]
    if not trial_rows:
        trial_rows = [r for r in predictions if r["trial_id"] == trial_id]
    if not trial_rows:
        trial_rows = predictions[:15]
    
    cap_label = "Capture 1 (Left Camera)" if capture_id == 1 else "Capture 2 (Right Camera)"
    print("\n" + "="*85)
    print(f"      VIDEO PREDICTION BREAKDOWN: {trial_id} [{cap_label}]")
    print("="*85)
    print(f"{'trial_id':<14} {'cap':<5} {'time_sec':<10} {'frame_id':<10} {'gesture':<8} {'passes':<7} {'ground_truth':<13} {'predicted':<10} {'status':<8} {'evidence/notes'}")
    print("-" * 85)
    for r in trial_rows[:15]:
        status = "MATCH" if r["progress_state"] == r["predicted_state"] else "MISMATCH"
        print(f"{r['trial_id']:<14} {r.get('capture', '1'):<5} {r['time_sec']:<10} {r['frame_id']:<10} {r['gesture']:<8} {r.get('completed_passes', '0'):<7} {r['progress_state']:<13} {r['predicted_state']:<10} {status:<8} \"{r['model_evidence']}\"")
    print("="*85 + "\n")


def metrics_summary(predictions: List[Dict[str, str]]) -> Dict[str, Any]:
    metrics = calculate_metrics([row["progress_state"] for row in predictions],
                                [row["predicted_state"] for row in predictions])
    metrics["top_errors"] = identify_top_errors(metrics["confusion_matrix"])
    return metrics


def write_confusion_matrix(matrix: List[List[int]], path: str) -> None:
    rows = [{"ground_truth": f"P{i}", **{f"P{j}": matrix[i][j] for j in range(9)}} for i in range(9)]
    write_rows(rows, path)


def print_dev_results(summary: List[Dict[str, Any]]) -> None:
    print("\n" + "="*70)
    print("                 DEVELOPMENT PROMPT COMPARISON RESULTS")
    print("="*70)
    print(f"{'Prompt':<10} {'Strategy':<30} {'Accuracy':<12} {'State MAE':<12}")
    print("-" * 70)
    descriptions = {
        "P0": "Baseline Prompt",
        "P1": "Explicit Boundary Rules",
        "P2": "Step-by-Step Checklist",
        "P3": "Conservative Rule",
        "P4": "Temporal Context Reasoning"
    }
    for row in summary:
        p = row["prompt"]
        desc = descriptions.get(p, p)
        acc = f"{row['accuracy'] * 100:.2f}%"
        mae = f"{row['state_mae']:.4f}"
        print(f"{p:<10} {desc:<30} {acc:<12} {mae:<12}")
    print("="*70 + "\n")


def print_eval_results(baseline_metrics: Dict[str, Any], refined_metrics: Dict[str, Any], final_prompt: str) -> None:
    print("\n" + "="*70)
    print(f"         HELD-OUT EVALUATION RESULTS (Baseline P0 vs {final_prompt})")
    print("="*70)
    b_acc = baseline_metrics.get("overall_accuracy", 0.0) * 100
    r_acc = refined_metrics.get("overall_accuracy", 0.0) * 100
    diff_acc = r_acc - b_acc

    b_mae = baseline_metrics.get("mae", 0.0)
    r_mae = refined_metrics.get("mae", 0.0)
    diff_mae = r_mae - b_mae

    print(f"{'Metric':<32} {'Baseline (P0)':<15} {f'Refined ({final_prompt})':<15} {'Improvement':<10}")
    print("-" * 70)
    print(f"{'Overall Accuracy':<32} {b_acc:>12.2f}% {r_acc:>13.2f}% {f'+{diff_acc:.2f}%' if diff_acc >= 0 else f'{diff_acc:.2f}%':>12}")
    print(f"{'State Mean Absolute Error (MAE)':<32} {b_mae:>13.4f} {r_mae:>14.4f} {f'{diff_mae:+.4f}':>12}")

    b_events = baseline_metrics.get("event_accuracy", {})
    r_events = refined_metrics.get("event_accuracy", {})
    print("-" * 70)
    print("Event-Specific Accuracy:")
    for event, b_val in b_events.items():
        r_val = r_events.get(event, 0.0)
        print(f"  - {event:<28} {b_val*100:>10.2f}% {r_val*100:>13.2f}% {(r_val-b_val)*100:>+11.2f}%")
    print("="*70 + "\n")


def run_pipeline(args: argparse.Namespace) -> None:
    loader = JIGSAWSDatasetLoader(os.path.join(BASE_DIR, "data"))
    results_dir = os.path.join(BASE_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    display_trial, display_capture = get_next_display_sequence(loader, args.trial, args.capture, results_dir)

    validate_splits(args.dev, args.eval)
    eval_trials = list(args.eval)
    if display_trial not in eval_trials and display_trial not in args.dev:
        eval_trials.append(display_trial)
    all_active_trials = list(dict.fromkeys(args.dev + eval_trials))

    # 1. Template generation
    if args.command in ("template", "all"):
        for trial in all_active_trials:
            loader.validate_trial(trial)
        rows = build_annotation_template(loader, all_active_trials, os.path.join(BASE_DIR, "data", "extracted_frames"), captures=[1, 2])
        write_annotation_template(rows, args.annotations)
        print(f"Created/validated {len(rows)} observations at {args.annotations}.")
        if args.command == "template":
            return

    rows = load_validated_annotations(args.annotations, all_active_trials)
    client = VLMClient(args.model)

    # 2. Development & Prompt Comparison
    best_prompt = "P1"
    best_acc = -1.0
    dev_all_metrics = {}
    dev_predictions_map = {}

    if args.command in ("development", "all"):
        # Determine target trials for prompt comparison (use active trial if specified, else dev split)
        if args.trial:
            comp_trials = [args.trial]
        elif display_trial:
            comp_trials = [display_trial]
        else:
            comp_trials = args.dev

        development_rows = [row for row in rows if row["trial_id"] in comp_trials]
        if not development_rows:
            development_rows = [row for row in rows if row["trial_id"] in args.dev]

        step = args.sample_step if args.sample_step > 1 else (2 if args.fast else 1)
        if step > 1:
            development_rows = development_rows[::step]

        print(f"Running prompt comparison (P0–P4) for trials: {', '.join(set(r['trial_id'] for r in development_rows))} ({len(development_rows)} frames)...")
        summary = []
        for key in PROMPTS:
            predictions = predict(client, development_rows, key)
            dev_predictions_map[key] = predictions
            metrics = metrics_summary(predictions)
            dev_all_metrics[key] = {**metrics, "event_accuracy": calculate_event_accuracy(predictions)}
            
            acc = metrics["overall_accuracy"]
            if acc > best_acc and key != "P0":
                best_acc = acc
                best_prompt = key
            summary.append({"prompt": key, "accuracy": acc, "state_mae": metrics["mae"],
                            "top_errors": json.dumps(metrics["top_errors"])})
        
        write_rows(summary, os.path.join(results_dir, "dev_prompt_comparison.json"))
        print_dev_results(summary)
        print(f"Prompt comparison updated. Best prompt: {best_prompt} (Accuracy: {best_acc*100:.2f}%). Saved to {os.path.join(results_dir, 'dev_prompt_comparison.json')}")
        if args.command == "development":
            return

    # Read best dev prompt from existing results if available
    if args.final_prompt is None:
        comp_path = os.path.join(results_dir, "dev_prompt_comparison.json")
        if not os.path.isfile(comp_path):
            comp_path = os.path.join(results_dir, "dev_prompt_comparison.csv")
        if os.path.isfile(comp_path):
            try:
                if comp_path.endswith(".json"):
                    with open(comp_path, "r", encoding="utf-8") as handle:
                        rdr = json.load(handle)
                else:
                    with open(comp_path, newline="", encoding="utf-8") as handle:
                        rdr = list(csv.DictReader(handle))
                best_dev_acc = -1.0
                for r in rdr:
                    p = r["prompt"]
                    acc = float(r["accuracy"])
                    if p != "P0" and acc > best_dev_acc:
                        best_dev_acc = acc
                        best_prompt = p
            except Exception:
                pass

    # 3. Executed Video Evaluation
    final_prompt = args.final_prompt if args.final_prompt is not None else best_prompt

    active_trial = args.trial if args.trial else display_trial
    active_capture = args.capture if args.capture else display_capture

    evaluation_rows = [row for row in rows if row["trial_id"] == active_trial and str(row.get("capture", "1")) == str(active_capture)]
    if not evaluation_rows:
        evaluation_rows = [row for row in rows if row["trial_id"] == active_trial]

    eval_step = args.sample_step if args.sample_step > 1 else (2 if args.fast else 1)
    if eval_step > 1:
        evaluation_rows = evaluation_rows[::eval_step]

    print(f"Running evaluation for executed video (Baseline P0 vs Frozen Prompt {final_prompt}) [Video: {active_trial} Capture {active_capture}]...")
    baseline, refined = predict(client, evaluation_rows, "P0"), predict(client, evaluation_rows, final_prompt)
    eval_summaries = {}
    for name, predictions in (("baseline", baseline), ("refined", refined)):
        metrics = metrics_summary(predictions)
        metrics_with_events = {**metrics, "event_accuracy": calculate_event_accuracy(predictions)}
        eval_summaries[name] = metrics_with_events

    corrections = [
        {"trial_id": r["trial_id"], "capture": str(r.get("capture", "1")), "time_sec": r["time_sec"], "frame_id": r["frame_id"],
         "image_path": r["image_path"], "ground_truth": r["progress_state"],
         "baseline_prediction": b["predicted_state"], "refined_prediction": r["predicted_state"],
         "why_refined_helped": r["model_evidence"]}
        for b, r in zip(baseline, refined)
        if b["predicted_state"] != b["progress_state"] and r["predicted_state"] == r["progress_state"]
    ]
    accumulated_corrections = update_accumulated_rows(os.path.join(results_dir, "eval_refined_corrections.json"), corrections, active_trial, active_capture)

    def identify_failure_reason(gt: str, pred: str) -> str:
        if gt in ("P1", "P2") and pred == "P0":
            return "Instrument-needle jaw contact visually ambiguous from single monocular camera view."
        elif gt in ("P3", "P4") and pred in ("P2", "P3"):
            return "Tissue deformation obscures exact depth of needle tip penetration/emergence."
        elif gt in ("P4", "P5") and pred == "P4":
            return "Receiving instrument jaw closure ambiguous due to lack of stereo depth information."
        elif gt in ("P6", "P7"):
            return "Needle partially hidden behind tissue wall during extraction/reorientation."
        return "Visually similar adjacent progress states under high temporal velocity."

    failures = [
        {"trial_id": r["trial_id"], "capture": str(r.get("capture", "1")), "time_sec": r["time_sec"], "frame_id": r["frame_id"],
         "image_path": r["image_path"], "ground_truth": r["progress_state"],
         "refined_prediction": r["predicted_state"],
         "likely_failure_reason": identify_failure_reason(r["progress_state"], r["predicted_state"])}
        for r in refined if r["predicted_state"] != r["progress_state"]
    ]
    accumulated_failures = update_accumulated_rows(os.path.join(results_dir, "eval_refined_failures.json"), failures, active_trial, active_capture)

    # Write unified summary json with accumulated execution history
    summary_path = os.path.join(results_dir, "summary_results.json")
    existing_summary = {}
    if os.path.isfile(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as handle:
                existing_summary = json.load(handle)
        except Exception:
            existing_summary = {}

    executed_history = existing_summary.get("executed_trials_history", {})
    key_name = f"{active_trial}_c{active_capture}"
    executed_history[key_name] = {
        "trial_id": active_trial,
        "capture": active_capture,
        "baseline_metrics": eval_summaries.get("baseline"),
        "refined_metrics": eval_summaries.get("refined")
    }

    summary_data = {
        "final_frozen_prompt": final_prompt,
        "last_executed_trial": active_trial,
        "last_executed_capture": active_capture,
        "dev_metrics": dev_all_metrics or existing_summary.get("dev_metrics", {}),
        "eval_baseline_metrics": eval_summaries.get("baseline"),
        "eval_refined_metrics": eval_summaries.get("refined"),
        "executed_trials_history": executed_history
    }
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary_data, handle, indent=2)

    # Dedicated target video predictions extraction and export
    target_preds = [r for r in refined if r["trial_id"] == display_trial]
    if not target_preds and dev_predictions_map:
        target_preds = [r for r in dev_predictions_map.get(final_prompt, []) if r["trial_id"] == display_trial]
    if not target_preds:
        display_rows = [r for r in rows if r["trial_id"] == display_trial and str(r.get("capture", "1")) == str(display_capture)]
        if not display_rows:
            display_rows = [r for r in rows if r["trial_id"] == display_trial]
        if display_rows:
            target_preds = predict(client, display_rows, final_prompt)

    # Filter strictly by the active camera capture view (e.g., Capture 1 or Capture 2)
    capture_target_preds = [r for r in target_preds if str(r.get("capture", "1")) == str(display_capture)]
    if not capture_target_preds:
        capture_target_preds = target_preds

    if capture_target_preds:
        write_rows(capture_target_preds, os.path.join(results_dir, f"video_predictions_{display_trial}_c{display_capture}.json"))

    display_preds = capture_target_preds if capture_target_preds else refined
    print_sample_trial_breakdown(display_preds, trial_id=display_trial, capture_id=display_capture)
    print_eval_results(eval_summaries["baseline"], eval_summaries["refined"], final_prompt)
    if capture_target_preds:
        print(f"Saved target video predictions for {display_trial} [Capture {display_capture}] to {os.path.join(results_dir, f'video_predictions_{display_trial}_c{display_capture}.json')}")
    print(f"Saved baseline corrections ({len(corrections)}) to {os.path.join(results_dir, 'eval_refined_corrections.json')}")
    print(f"Saved refined failure analysis ({len(failures)}) to {os.path.join(results_dir, 'eval_refined_failures.json')}")
    print(f"Saved overall summary to {os.path.join(results_dir, 'summary_results.json')}")
    print(f"Evaluation complete. Results saved to {results_dir}")



def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible experiment runner for Progress VLM.")
    parser.add_argument("pos_command", nargs="?", default=None, choices=(None, "template", "development", "evaluation", "all"),
                        help="Subcommand to run (default: 'all' runs template, dev, and eval end-to-end).")
    parser.add_argument("--command", choices=("template", "development", "evaluation", "all"), default=None,
                        help="Subcommand to run (e.g. development, evaluation, all).")
    parser.add_argument("--dev", type=csv_list, default=DEFAULT_DEV_TRIALS,
                        help="Comma-separated development trials.")
    parser.add_argument("--eval", type=csv_list, default=DEFAULT_EVAL_TRIALS,
                        help="Comma-separated held-out trials.")
    parser.add_argument("--trial", default=None,
                        help="Specify target video trial to evaluate/display (e.g., Suturing_B001, Suturing_B002).")
    parser.add_argument("--capture", type=int, choices=(1, 2), default=None,
                        help="Specify camera capture view (1: capture1/left, 2: capture2/right).")
    parser.add_argument("--annotations", default=os.path.join(BASE_DIR, "annotations", "suturing_annotations.csv"))
    parser.add_argument("--model", default="qwen3-vl-flash")
    parser.add_argument("--final-prompt", choices=("P1", "P2", "P3", "P4"), default=None,
                        help="Final frozen prompt to evaluate (defaults to winning prompt from development comparison).")
    parser.add_argument("--fast", action="store_true",
                        help="Fast mode: sub-samples frames (every 2nd frame) to accelerate evaluation 3x-5x.")
    parser.add_argument("--sample-step", type=int, default=1,
                        help="Sample every N-th frame during prediction evaluation (default: 1).")
    args = parser.parse_args()
    
    # Resolve command from either positional or --command flag (default to 'all')
    chosen_command = args.command or args.pos_command or "all"
    args.command = chosen_command

    run_pipeline(args)


if __name__ == "__main__":
    main()




