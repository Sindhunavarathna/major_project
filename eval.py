"""Command-line interface for running the full project evaluation suite."""

import argparse
import sys
from src.eval.evaluate import run_full_evaluation


def main():
    parser = argparse.ArgumentParser(description="Evaluate Manuscript OCR & Translation on Real Test Set")
    parser.add_argument("--data_dir", type=str, default="data/real_test", help="Path to real test samples directory")
    parser.add_argument("--output_dir", type=str, default="reports", help="Directory where reports are saved")
    parser.add_argument("--device", type=str, default="cpu", help="Device for evaluation ('cpu' or 'cuda')")
    args, unknown = parser.parse_known_args()

    print("===============================================================")
    print("  Evaluating Manuscript OCR & Translation Pipeline")
    print(f"  Real test data: {args.data_dir}")
    print(f"  Reports output: {args.output_dir}")
    print(f"  Device:         {args.device}")
    print("===============================================================\n")

    summary = run_full_evaluation(real_test_dir=args.data_dir, output_dir=args.output_dir, device=args.device)

    lang_acc = summary["language_identification"]["accuracy"]
    print(f"\n[✓] Language ID Accuracy: {lang_acc * 100:.2f}%")
    print("\n[✓] OCR Performance by Language on Genuine Test Samples:")
    for lang, metrics in summary["per_language_ocr"].items():
        print(f"    - {lang.capitalize():<10} | Samples: {metrics['samples_count']:<3} | CER: {metrics['cer']:.4f} | WER: {metrics['wer']:.4f} | {metrics['ms_per_sample']:.1f}ms/line")

    print(f"\n[✓] Reports successfully exported to '{args.output_dir}/evaluation_report.md'")


if __name__ == "__main__":
    main()
