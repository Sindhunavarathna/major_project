"""Evaluation runner for process_image() on authentic real_test/ manuscript samples.

Computes and prints:
- Per-language CER & WER
- Language identification accuracy
- Engine selection distribution (Trained CRNN vs Fallback)
- Execution time per sample
- Real, unhardcoded outputs
"""

import json
import os
import sys
import time
from pathlib import Path
import numpy as np

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.metrics import compute_cer, compute_wer, compute_char_levenshtein
from src.pipeline import process_image

DATA_DIR = PROJECT_ROOT / "data" / "real_test"

LANG_FOLDERS = {
    "kannada": "kannada",
    "tamil": "tamil",
    "telugu": "telugu",
    "german": "german",
    "arabic": "arabic",
}


def run_evaluation(max_per_lang=None):
    print("=" * 70)
    print("RUNNING END-TO-END PIPELINE EVALUATION ON REAL TEST MANUSCRIPTS")
    print(f"Data directory: {DATA_DIR}")
    print("=" * 70)

    overall_results = {}
    engine_counts = {}

    for lang_key, folder_name in LANG_FOLDERS.items():
        folder_path = DATA_DIR / folder_name
        labels_file = folder_path / "labels.json"
        if not labels_file.exists():
            print(f"Skipping {lang_key}: {labels_file} does not exist.")
            continue

        with open(labels_file, "r", encoding="utf-8") as f:
            records = json.load(f)

        if max_per_lang:
            records = records[:max_per_lang]

        print(f"\n[{lang_key.upper()}] Evaluating {len(records)} authentic samples...")

        cers = []
        wers = []
        lang_correct = 0
        timings = []
        sample_logs = []

        for idx, rec in enumerate(records, 1):
            img_name = rec["image"]
            gt_text = rec["text"]
            img_path = folder_path / img_name

            t0 = time.perf_counter()
            res = process_image(img_path)
            elapsed = time.perf_counter() - t0
            timings.append(elapsed)

            pred_text = res["recognized_text"]
            pred_lang = res["language"]
            engine = res["engine_used"]
            conf = res["confidence"]
            trans = res["english_translation"]

            engine_counts[engine] = engine_counts.get(engine, 0) + 1

            # CER & WER
            cer = compute_cer([pred_text], [gt_text])
            wer = compute_wer([pred_text], [gt_text])
            cers.append(cer)
            wers.append(wer)

            # Lang accuracy
            is_correct_lang = (lang_key in pred_lang.lower())
            if is_correct_lang:
                lang_correct += 1

            if idx <= 3 or idx == len(records):
                sample_logs.append({
                    "image": img_name,
                    "gt": gt_text,
                    "pred": pred_text,
                    "conf": conf,
                    "engine": engine,
                    "lang": pred_lang,
                    "trans": trans[:40] + ("..." if len(trans) > 40 else ""),
                    "cer": cer,
                })

        mean_cer = float(np.mean(cers)) if cers else 1.0
        mean_wer = float(np.mean(wers)) if wers else 1.0
        lang_acc = (lang_correct / len(records)) if records else 0.0
        avg_time = float(np.mean(timings)) if timings else 0.0

        overall_results[lang_key] = {
            "samples": len(records),
            "cer": round(mean_cer, 4),
            "wer": round(mean_wer, 4),
            "lang_acc": round(lang_acc, 4),
            "avg_time_s": round(avg_time, 3),
            "sample_logs": sample_logs,
        }

        print(f" -> Lang Accuracy: {lang_acc:.1%} ({lang_correct}/{len(records)})")
        print(f" -> Mean CER: {mean_cer:.2%} | Mean WER: {mean_wer:.2%}")
        print(f" -> Avg Latency: {avg_time:.3f}s / image")

    print("\n" + "=" * 70)
    print("FINAL SUMMARY REPORT")
    print("=" * 70)
    print(f"{'Language':<12} | {'Samples':<8} | {'Lang Acc':<10} | {'Mean CER':<10} | {'Mean WER':<10} | {'Avg Time'}")
    print("-" * 70)
    for lang, metrics in overall_results.items():
        print(f"{lang.capitalize():<12} | {metrics['samples']:<8} | {metrics['lang_acc']:<10.1%} | {metrics['cer']:<10.2%} | {metrics['wer']:<10.2%} | {metrics['avg_time_s']:.2f}s")
    print("-" * 70)

    print("\nENGINE UTILIZATION DISTRIBUTION:")
    for eng, count in engine_counts.items():
        print(f" - {eng}: {count} calls ({count / sum(engine_counts.values()):.1%})")

    print("\nREPRESENTATIVE INFERENCE SAMPLES:")
    for lang, metrics in overall_results.items():
        print(f"\n--- {lang.upper()} ---")
        for s in metrics["sample_logs"][:2]:
            print(f"Image: {s['image']}")
            print(f"  Ground Truth: '{s['gt']}'")
            print(f"  Recognized:   '{s['pred']}' (conf={s['conf']:.2f}, engine={s['engine']})")
            print(f"  Translation:  '{s['trans']}'")
            print(f"  CER:          {s['cer']:.2%}")

    return overall_results


if __name__ == "__main__":
    run_evaluation()
