"""Run a local, reproducible Lipla CPU baseline on authorized images only.

Manifest JSON: [{"id":"synthetic-001","image":"images/001.png","expected":
{"area":"品川","class_number":"300","kana":"あ","number":1234}}].
For no-plate controls use "expected": null. One expected plate per image.
Reports include recognized plate text: keep them local and review before sharing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

FIELDS = ("area", "class_number", "kana", "number")
BACKENDS = {
    "ctc": {"ocr_backend": "openocrv2", "ocr_mode": "ctc"},
    "ar": {"ocr_backend": "openocrv2", "ocr_mode": "ar"},
    "ppocrv6": {"ocr_backend": "ppocrv6"},
}


def load_cases(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Manifest must be a nonempty list")
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError("Each case needs a string id")
        if row["id"] in ids or not row["id"]:
            raise ValueError("Case IDs must be unique and nonempty")
        ids.add(row["id"])
        if not isinstance(row.get("image"), str) or "expected" not in row:
            raise ValueError("Each case needs image and expected")
        label = row["expected"]
        if label is not None:
            if not isinstance(label, dict) or set(label) != set(FIELDS):
                raise ValueError("Expected label must contain exactly four fields")
            for key in FIELDS[:-1]:
                if not isinstance(label[key], str) or not label[key]:
                    raise ValueError(f"Invalid label for {key}")
            if type(label["number"]) is not int or not 1 <= label["number"] <= 9999:
                raise ValueError("Expected number must be an integer from 1 to 9999")
        image = path.parent / row["image"]
        if not image.is_file():
            raise FileNotFoundError(image)
        yield row["id"], image, label


def serialize(result):
    return {
        **{field: getattr(result, field) for field in FIELDS},
        "confidence": {field: float(getattr(result, field + "_score")) for field in FIELDS},
        "detection_score": float(result.score),
    }


def evaluate(expected, predictions):
    if expected is None:
        return {"status": "true_negative" if not predictions else "false_positive"}
    if not predictions:
        return {"status": "no_returned_result", "field_matches": dict.fromkeys(FIELDS, False)}
    first = predictions[0]
    matches = {field: first[field] == expected[field] for field in FIELDS}
    status = "exact" if len(predictions) == 1 and all(matches.values()) else (
        "multiple_results" if len(predictions) > 1 else "field_mismatch"
    )
    return {"status": status, "field_matches": matches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=BACKENDS, default="ctc")
    parser.add_argument("--revision", required=True, help="Pinned Lipla model revision")
    parser.add_argument("--ocr-revision", required=True, help="Pinned OCR model revision")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--allow-download", action="store_true",
                        help="Enable only after model licenses/provenance are checked")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--ocr-det-size", type=int, default=384)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    cases = list(load_cases(args.manifest))
    from importlib.metadata import version
    from lipla import Recognizer
    begin = time.perf_counter()
    recognizer = Recognizer(
        **BACKENDS[args.backend], providers=["CPUExecutionProvider"],
        revision=args.revision, ocr_revision=args.ocr_revision,
        cache_dir=args.cache_dir, local_files_only=not args.allow_download,
        ocr_det_size=args.ocr_det_size,
    )
    init_ms = (time.perf_counter() - begin) * 1000
    begin = time.perf_counter()
    recognizer(cases[0][1])
    warmup_ms = (time.perf_counter() - begin) * 1000
    rows = []
    for case_id, image, expected in cases:
        for run in range(args.repeat):
            begin = time.perf_counter()
            results = recognizer(image)
            elapsed = (time.perf_counter() - begin) * 1000
            predictions = [serialize(result) for result in results]
            rows.append({"case_id": case_id, "run": run + 1, "elapsed_ms": elapsed,
                         "expected": expected, "predictions": predictions,
                         "returned_results": len(predictions), **evaluate(expected, predictions)})
    positives = [r for r in rows if r["expected"] is not None]
    negatives = [r for r in rows if r["expected"] is None]
    counts = {name: sum(r["status"] == name for r in rows) for name in
              ("exact", "field_mismatch", "multiple_results", "no_returned_result",
               "true_negative", "false_positive")}
    report = {
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "lipla-jp": version("lipla-jp"), "onnxruntime": version("onnxruntime")},
        "backend": args.backend, "model_revision": args.revision,
        "ocr_revision": args.ocr_revision, "ocr_det_size": args.ocr_det_size,
        "provider": "CPUExecutionProvider", "init_ms": init_ms, "warmup_ms": warmup_ms,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "summary": {"positive_trials": len(positives), "negative_trials": len(negatives),
                    "counts": counts,
                    "full_exact_rate": counts["exact"] / len(positives) if positives else None,
                    "field_rates": {field: sum(r["field_matches"][field] for r in positives) / len(positives)
                                    if positives else None for field in FIELDS},
                    "warm_median_ms": statistics.median(r["elapsed_ms"] for r in rows)},
        "rows": rows,
        "note": "No returned result may be detector failure or recognizer filtering; not raw detector recall.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
