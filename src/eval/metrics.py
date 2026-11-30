"""Evaluation metrics: CER, WER, Confusion Matrix, and Ablation formatting."""

from typing import Dict, List, Tuple, Any


def compute_char_levenshtein(s1: str, s2: str) -> int:
    """Compute character-level Levenshtein edit distance."""
    if len(s1) < len(s2):
        return compute_char_levenshtein(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def compute_word_levenshtein(w1: List[str], w2: List[str]) -> int:
    """Compute word-level Levenshtein edit distance."""
    if len(w1) < len(w2):
        return compute_word_levenshtein(w2, w1)
    if len(w2) == 0:
        return len(w1)

    previous_row = list(range(len(w2) + 1))
    for i, item1 in enumerate(w1):
        current_row = [i + 1]
        for j, item2 in enumerate(w2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (item1 != item2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def compute_cer(predictions: List[str], references: List[str]) -> float:
    """Character Error Rate = total edit distance / total reference characters."""
    total_chars = 0
    total_edits = 0
    for pred, ref in zip(predictions, references):
        total_edits += compute_char_levenshtein(pred, ref)
        total_chars += max(1, len(ref))
    return total_edits / float(total_chars) if total_chars > 0 else 0.0


def compute_wer(predictions: List[str], references: List[str]) -> float:
    """Word Error Rate = total word edit distance / total reference words."""
    total_words = 0
    total_edits = 0
    for pred, ref in zip(predictions, references):
        pred_words = pred.strip().split()
        ref_words = ref.strip().split()
        total_edits += compute_word_levenshtein(pred_words, ref_words)
        total_words += max(1, len(ref_words))
    return total_edits / float(total_words) if total_words > 0 else 0.0


def compute_confusion_matrix(
    y_true: List[str],
    y_pred: List[str],
    labels: List[str],
) -> Dict[str, Dict[str, int]]:
    """Compute confusion matrix mapping true_label -> {pred_label: count}."""
    matrix = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred):
        if t in matrix and p in matrix[t]:
            matrix[t][p] += 1
        elif t in matrix:
            # Pred not in labels, map to other or ignore
            pass
    return matrix


def format_confusion_matrix_markdown(matrix: Dict[str, Dict[str, int]], labels: List[str]) -> str:
    """Render confusion matrix as GitHub Flavored Markdown table."""
    headers = ["True \\ Pred"] + labels
    header_line = "| " + " | ".join(headers) + " |"
    separator = "| " + " | ".join(["---"] * len(headers)) + " |"
    rows = []
    for t in labels:
        row = [f"**{t}**"] + [str(matrix[t].get(p, 0)) for p in labels]
        rows.append("| " + " | ".join(row) + " |")
    return "\n".join([header_line, separator] + rows)


def format_ablation_markdown(records: List[Dict[str, Any]]) -> str:
    """Format ablation study results as a Markdown table.

    Each record should contain:
    - 'configuration': str (e.g. 'Raw CRNN+CTC', '+ Lexicon', '+ Char n-gram LM')
    - 'cer': float
    - 'wer': float
    - 'runtime_ms': float
    """
    headers = ["Configuration", "Mean CER", "Mean WER", "Latency (ms)"]
    header_line = "| " + " | ".join(headers) + " |"
    separator = "| " + " | ".join(["---"] * len(headers)) + " |"
    rows = []
    for rec in records:
        cer_str = f"{rec.get('cer', 0.0):.4f}"
        wer_str = f"{rec.get('wer', 0.0):.4f}"
        ms_str = f"{rec.get('runtime_ms', 0.0):.1f} ms"
        row = [rec.get("configuration", "N/A"), cer_str, wer_str, ms_str]
        rows.append("| " + " | ".join(row) + " |")
    return "\n".join([header_line, separator] + rows)
