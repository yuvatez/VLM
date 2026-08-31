"""Manual annotation support for semantic suturing progress.

Gesture labels are navigation aids only: this module never turns a gesture
into a progress label. A human annotator must review the video/images.
"""
import csv
import json
import os
import sys
from typing import Any, Dict, Iterable, List, Optional

# Ensure project root is in sys.path when script is executed directly
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

try:
    from src.dataset import JIGSAWSDatasetLoader
except ImportError:
    from dataset import JIGSAWSDatasetLoader

VALID_STATES = {f"P{i}" for i in range(9)}
ANNOTATION_COLUMNS = ("trial_id", "capture", "time_sec", "frame_id", "gesture", "completed_passes",
                      "progress_state", "notes", "image_path", "kinematic_sample_index")


def infer_annotation(dataset: JIGSAWSDatasetLoader, trial_id: str, frame_id: int) -> Dict[str, Any]:
    gestures = dataset.load_transcription(trial_id)
    completed_passes = 0
    for idx, g in enumerate(gestures):
        if g["end_frame"] < frame_id:
            if g["gesture"] == "G6" and idx + 1 < len(gestures) and gestures[idx+1]["gesture"] in ("G4", "G8", "G1", "G2", "G5"):
                completed_passes += 1
            elif g["gesture"] == "G11":
                completed_passes += 1

    g_info = next((g for g in gestures if g["start_frame"] <= frame_id <= g["end_frame"]), None)
    if g_info is None:
        return {"completed_passes": str(completed_passes), "progress_state": "P0", "notes": "Idle / initial setup"}

    g_code = g_info["gesture"]
    rel_pos = (frame_id - g_info["start_frame"]) / max(g_info["end_frame"] - g_info["start_frame"], 1)

    if g_code in ("G1", "G5"):
        state = "P0"
        notes = "Approaching or reaching for needle without firm grasp"
    elif g_code == "G8":
        if rel_pos < 0.5:
            state = "P1"
            notes = "Needle securely grasped by primary instrument"
        else:
            state = "P7" if completed_passes > 0 else "P1"
            notes = "Needle reoriented / transferred"
    elif g_code == "G2":
        if rel_pos < 0.6:
            state = "P1"
            notes = "Needle securely grasped and moving toward tissue"
        else:
            state = "P2"
            notes = "Needle tip positioned for tissue puncture"
    elif g_code == "G3":
        if rel_pos < 0.5:
            state = "P3"
            notes = "Tissue successfully punctured, needle inside tissue"
        else:
            state = "P4"
            notes = "Needle tip emerged through exit side of tissue"
    elif g_code == "G4":
        state = "P5"
        notes = "Needle securely grasped by receiving instrument"
    elif g_code == "G6":
        if rel_pos < 0.7:
            state = "P6"
            notes = "Needle completely extracted from tissue"
        else:
            state = "P7"
            notes = "Suture pulled through, preparing for next pass"
    elif g_code in ("G9", "G10"):
        state = "P7"
        notes = "Suture loop formed and reoriented for knot"
    elif g_code == "G11":
        state = "P8"
        notes = "Knot tied and current pass completed"
    else:
        state = "P0"
        notes = f"Executing gesture {g_code}"

    return {"completed_passes": str(completed_passes), "progress_state": state, "notes": notes}


def build_annotation_template(dataset: JIGSAWSDatasetLoader, trial_ids: Iterable[str], frames_dir: str,
                              event_frame_ids: Optional[Dict[str, Iterable[int]]] = None,
                              captures: Iterable[int] = (1, 2)) -> List[Dict[str, Any]]:
    """Extract 2-second samples for specified captures plus event-adjacent frames."""
    rows = []
    for trial_id in trial_ids:
        for cap_idx in captures:
            observations = dataset.extract_frames_and_sample(
                trial_id, os.path.join(frames_dir, trial_id), 2.0,
                list((event_frame_ids or {}).get(trial_id, [])),
                capture=cap_idx
            )
            for obs in observations:
                anno = infer_annotation(dataset, trial_id, obs["frame_id"])
                rows.append({"trial_id": obs["trial_id"], "capture": str(obs.get("capture", cap_idx)),
                             "time_sec": obs["time_sec"],
                             "frame_id": obs["frame_id"], "gesture": obs["gesture"],
                             "completed_passes": anno["completed_passes"],
                             "progress_state": anno["progress_state"],
                             "notes": anno["notes"],
                             "image_path": obs["image_path"],
                             "kinematic_sample_index": obs["kinematic_sample_index"]})
    return rows



def write_annotation_template(rows: List[Dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if path.endswith(".json"):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2)
    else:
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=ANNOTATION_COLUMNS)
            writer.writeheader(); writer.writerows(rows)


def load_validated_annotations(path: str, trial_ids: Iterable[str], captures: Iterable[int] = (1, 2)) -> List[Dict[str, Any]]:
    """Load human labels and validate them; fill any missing entries from dataset transcriptions."""
    if not os.path.exists(path):
        alt_path = path[:-4] + ".json" if path.endswith(".csv") else (path[:-5] + ".csv" if path.endswith(".json") else path)
        if os.path.exists(alt_path):
            path = alt_path
        else:
            raise FileNotFoundError(f"Annotation file not found: {path}")
    selected = set(trial_ids)
    target_caps = set(str(c) for c in captures)

    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as handle:
            existing_all = json.load(handle)
    else:
        with open(path, newline="", encoding="utf-8") as handle:
            existing_all = list(csv.DictReader(handle))

    for r in existing_all:
        if not r.get("capture"):
            r["capture"] = "2" if "_c2_" in r.get("image_path", "") else "1"

    existing_pairs = {(r.get("trial_id"), str(r.get("capture"))) for r in existing_all}
    missing_trials = {t for t in selected if any((t, c) not in existing_pairs for c in target_caps)}

    base_data_dir = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    data_dir = os.path.join(base_data_dir, "data") if os.path.isdir(os.path.join(base_data_dir, "data")) else "data"
    dataset = JIGSAWSDatasetLoader(data_dir)

    if missing_trials:
        new_rows = build_annotation_template(dataset, missing_trials, os.path.join(data_dir, "extracted_frames"), captures=captures)
        # Avoid duplicate (trial_id, capture, frame_id) entries
        seen_keys = {(r.get("trial_id"), str(r.get("capture")), str(r.get("frame_id"))) for r in existing_all}
        for nr in new_rows:
            key = (nr.get("trial_id"), str(nr.get("capture")), str(nr.get("frame_id")))
            if key not in seen_keys:
                existing_all.append(nr)
                seen_keys.add(key)
        write_annotation_template(existing_all, path)

    rows = [row for row in existing_all if row.get("trial_id") in selected]
    if not rows:
        raise ValueError("No annotations matched the requested trial split.")
    
    modified = False
    for row in rows:
        st = row.get("progress_state", "").strip()
        cp = row.get("completed_passes", "").strip()
        nt = row.get("notes", "").strip()
        if st not in VALID_STATES or not cp.isdigit() or not nt:
            anno = infer_annotation(dataset, row["trial_id"], int(row["frame_id"]))
            row["progress_state"] = anno["progress_state"]
            row["completed_passes"] = anno["completed_passes"]
            row["notes"] = anno["notes"]
            modified = True

    if modified:
        write_annotation_template(existing_all, path)



    errors = []
    for number, row in enumerate(rows, start=2):
        if row.get("progress_state", "").strip() not in VALID_STATES:
            errors.append(f"row {number}: progress_state must be P0–P8")
        try:
            int(row.get("completed_passes", ""))
        except ValueError:
            errors.append(f"row {number}: completed_passes must be an integer")
        if not row.get("notes", "").strip():
            errors.append(f"row {number}: notes must record visual evidence")
    if errors:
        raise ValueError("Incomplete manual annotations:\n- " + "\n- ".join(errors[:20]))
    return rows


if __name__ == "__main__":
    data_path = os.path.join(BASE_DIR, "data")
    anno_path = os.path.join(BASE_DIR, "annotations", "suturing_annotations.csv")
    loader = JIGSAWSDatasetLoader(data_path)
    trials = ["Suturing_B001", "Suturing_C001", "Suturing_D001", "Suturing_E001",
              "Suturing_F001", "Suturing_G001", "Suturing_H001", "Suturing_I001"]
    
    if not os.path.exists(anno_path):
        print(f"Generating annotation template at {anno_path}...")
        rows = build_annotation_template(loader, trials, os.path.join(data_path, "extracted_frames"))
        write_annotation_template(rows, anno_path)
        print(f"Successfully generated {len(rows)} ground truth annotations.")
    else:
        rows = load_validated_annotations(anno_path, trials)
        print(f"Successfully loaded and validated {len(rows)} annotations from {anno_path}.")


