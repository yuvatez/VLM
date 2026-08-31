"""Synchronized JIGSAWS Suturing data loader."""
import os
from typing import Any, Dict, Iterable, List

try:
    import cv2
except ImportError:
    cv2 = None

GESTURE_DESCRIPTIONS = {
    "G1": "Reaching for needle", "G2": "Positioning needle", "G3": "Pushing needle through tissue",
    "G4": "Transferring needle", "G5": "Moving to centre", "G6": "Pulling suture",
    "G8": "Orienting needle", "G9": "Pulling suture", "G10": "Looping suture", "G11": "Tying knot",
}


class JIGSAWSDatasetLoader:
    """Restricts this experiment to the Suturing task as required by the brief."""
    def __init__(self, base_data_dir: str = "data"):
        self.base_data_dir = base_data_dir

    @property
    def task_dir(self) -> str:
        return os.path.join(self.base_data_dir, "Suturing")

    def _path(self, trial_id: str, *parts: str) -> str:
        if not trial_id.startswith("Suturing_"):
            raise ValueError(f"Only Suturing trials are permitted, got {trial_id!r}")
        return os.path.join(self.task_dir, *parts)

    def available_trials(self) -> List[str]:
        directory = os.path.join(self.task_dir, "transcriptions")
        if not os.path.isdir(directory):
            return []
        return sorted(os.path.splitext(name)[0] for name in os.listdir(directory)
                      if name.startswith("Suturing_") and name.endswith(".txt"))

    def validate_trial(self, trial_id: str) -> None:
        paths = [self._path(trial_id, "transcriptions", f"{trial_id}.txt"),
                 self._path(trial_id, "kinematics", "AllGestures", f"{trial_id}.txt")]
        video_a = self._path(trial_id, "video", f"{trial_id}_capture1.avi")
        video_b = self._path(trial_id, "video", f"{trial_id}_capture2.avi")
        missing = [path for path in paths if not os.path.isfile(path)]
        if not os.path.isfile(video_a) and not os.path.isfile(video_b):
            missing.append(f"{video_a} or {video_b}")
        if missing:
            raise FileNotFoundError("Missing Suturing data: " + "; ".join(missing))

    def load_transcription(self, trial_id: str) -> List[Dict[str, Any]]:
        with open(self._path(trial_id, "transcriptions", f"{trial_id}.txt"), encoding="utf-8") as handle:
            return [{"start_frame": int(p[0]), "end_frame": int(p[1]), "gesture": p[2],
                     "description": GESTURE_DESCRIPTIONS.get(p[2], "Unknown")}
                    for line in handle if (p := line.split()) and len(p) >= 3]

    def load_kinematics(self, trial_id: str) -> List[List[float]]:
        with open(self._path(trial_id, "kinematics", "AllGestures", f"{trial_id}.txt"), encoding="utf-8") as handle:
            return [[float(v) for v in line.split()] for line in handle if line.strip()]

    @staticmethod
    def get_gesture_at_frame(frame_id: int, gestures: List[Dict[str, Any]]) -> str:
        return next((g["gesture"] for g in gestures if g["start_frame"] <= frame_id <= g["end_frame"]), "G0_idle")

    def extract_frames_and_sample(self, trial_id: str, output_img_dir: str, sample_rate_sec: float = 2.0,
                                  extra_frame_ids: Iterable[int] = (), capture: int = 1) -> List[Dict[str, Any]]:
        if cv2 is None:
            raise RuntimeError("opencv-python is required to extract video frames.")
        self.validate_trial(trial_id)
        video = self._path(trial_id, "video", f"{trial_id}_capture{capture}.avi")
        if not os.path.isfile(video):
            alt_cap = 2 if capture == 1 else 1
            video = self._path(trial_id, "video", f"{trial_id}_capture{alt_cap}.avi")
        cap = cv2.VideoCapture(video)
        fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or total <= 0:
            cap.release(); raise ValueError(f"Unreadable video: {video}")
        gestures, kinematics = self.load_transcription(trial_id), self.load_kinematics(trial_id)
        if not kinematics:
            cap.release(); raise ValueError(f"Empty kinematics file for {trial_id}")
        frames = set(range(0, total, max(1, round(fps * sample_rate_sec))))
        frames.update(frame for frame in extra_frame_ids if 0 <= frame < total)
        os.makedirs(output_img_dir, exist_ok=True)
        observations = []
        for frame_id in sorted(frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            okay, frame = cap.read()
            if not okay:
                continue
            image_path = os.path.join(output_img_dir, f"{trial_id}_c{capture}_frame_{frame_id:05d}.png")
            cv2.imwrite(image_path, frame)
            kin = min(round(frame_id * (len(kinematics) - 1) / max(total - 1, 1)), len(kinematics) - 1)
            observations.append({"trial_id": trial_id, "capture": capture, "time_sec": round(frame_id / fps, 3),
                                 "frame_id": frame_id, "gesture": self.get_gesture_at_frame(frame_id, gestures),
                                 "image_path": image_path, "kinematic_sample_index": kin})
        cap.release()
        return observations



if __name__ == "__main__":
    base_data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    loader = JIGSAWSDatasetLoader(base_data)
    trials = loader.available_trials()
    print(f"JIGSAWSDatasetLoader initialized. Found {len(trials)} Suturing trials: {trials[:5]}...")

