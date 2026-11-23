"""Read-only monitor for the isolated no-hand/hand curriculum experiment."""
import argparse
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def snapshot(folder):
    status = read_json(folder / "status.json")
    result = {"status": status, "completed_stages": {}}
    if status:
        result["seconds_since_status_update"] = round(
            time.time()-(folder/"status.json").stat().st_mtime, 1)
        history = folder / status.get("stage", "") / "history.jsonl"
        try:
            lines = history.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            lines = []
        for line in reversed(lines):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "validation" in record:
                result["latest_validation"] = {
                    key: record[key] for key in
                    ("epoch", "validation", "no_hand_validation") if key in record}
                break
        candidates = []
        for line in lines:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "validation" in record:
                candidates.append(record)
        if candidates:
            best = min(candidates, key=lambda row: row["validation"]["nmse"])
            result["best_observed_validation"] = {
                "epoch": best["epoch"],
                "nmse": best["validation"]["nmse"],
                "eta_mean": best["validation"]["eta_mean"],
            }
    for stage in ("no_hand", "hand", "control"):
        summary = read_json(folder / stage / "summary.json")
        if summary:
            result["completed_stages"][stage] = summary
    results = read_json(folder / "results.json")
    if results:
        result["results"] = results
    return result


def compact(current):
    """Keep repeated monitoring output small without changing experiment files."""
    result = dict(current)
    if result.get("status"):
        result["status"] = {
            key: value for key, value in result["status"].items()
            if key not in ("validation", "no_hand_validation")
        }
    result["completed_stages"] = {
        stage: {key: summary[key] for key in
                ("best_epoch", "stop_epoch", "updates") if key in summary}
        for stage, summary in current["completed_stages"].items()
    }
    if (result.get("status") or {}).get("state") == "completed":
        result["status"] = {
            key: value for key, value in result["status"].items()
            if key != "results"
        }
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"outputs/hand_residual_curriculum_v1")
    parser.add_argument("--seconds", type=float, default=45)
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    if args.seconds < 0 or not 0 < args.interval <= 30:
        raise ValueError("Invalid observation duration/interval")
    end = time.monotonic()+args.seconds
    last_phase = None
    while True:
        current = snapshot(args.output_dir)
        if args.compact:
            current = compact(current)
        status = current["status"] or {}
        phase = (status.get("state"), status.get("stage"))
        if last_phase is not None and phase != last_phase:
            print(json.dumps({"phase_change": current}, ensure_ascii=False), flush=True)
        last_phase = phase
        if status.get("state") in ("failed", "completed") or time.monotonic() >= end:
            print(json.dumps(current, ensure_ascii=False), flush=True)
            return
        time.sleep(min(args.interval, max(0, end-time.monotonic())))


if __name__ == "__main__":
    main()
