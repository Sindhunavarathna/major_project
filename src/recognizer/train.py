"""Colab-ready PyTorch training script for CRNN handwriting recognizers.

Supports:
- Shared Indic (Kannada, Tamil, Telugu), Arabic (RTL), and German
- Mixed precision training (torch.cuda.amp) on GPU
- Early stopping on validation Character Error Rate (CER)
- Checkpointing, metrics logging, and model export
"""

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import ConcatDataset, DataLoader

import config as project_config  # noqa: F401 - verifies root config.py resolution
from src.data.loader import get_dataset_splits
from src.recognizer.charsets import (
    OCRCharset,
    build_arabic_charset,
    build_german_charset,
    build_indic_charset,
)
from src.recognizer.model import CRNN
from src.utils import get_logger

LOGGER = get_logger("recognizer_train")


def compute_levenshtein(s1: str, s2: str) -> int:
    """Compute character-level Levenshtein edit distance."""
    if len(s1) < len(s2):
        return compute_levenshtein(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def compute_cer_wer(predictions: List[str], references: List[str]) -> Tuple[float, float]:
    """Compute average Character Error Rate (CER) and Word Error Rate (WER)."""
    total_chars = 0
    total_char_edits = 0
    total_words = 0
    total_word_edits = 0

    for pred, ref in zip(predictions, references):
        # CER
        char_dist = compute_levenshtein(pred, ref)
        total_char_edits += char_dist
        total_chars += max(1, len(ref))

        # WER
        pred_words = pred.split()
        ref_words = ref.split()
        word_dist = compute_levenshtein(" ".join(pred_words), " ".join(ref_words))
        total_word_edits += word_dist
        total_words += max(1, len(ref_words))

    cer = total_char_edits / float(total_chars) if total_chars > 0 else 0.0
    wer = total_word_edits / float(total_words) if total_words > 0 else 0.0
    return round(cer, 4), round(wer, 4)


def collate_crnn(batch, charset: OCRCharset):
    """Collate batch into (B, 1, 32, W) with CTC targets and lengths."""
    tensors, texts, langs = zip(*batch)
    # Normalize each tensor to (1, 32, W) and pad to max batch width
    norm_tensors = []
    max_w = max(t.shape[-1] for t in tensors)
    for t in tensors:
        if t.dim() == 4:
            t = t.squeeze(0)
        if t.shape[-1] < max_w:
            pad_w = max_w - t.shape[-1]
            t = torch.nn.functional.pad(t, (0, pad_w), value=1.0)
        norm_tensors.append(t)
    batch_tensors = torch.stack(norm_tensors, dim=0)  # (B, 1, 32, max_w)

    targets: List[int] = []
    target_lengths: List[int] = []
    for txt in texts:
        encoded = charset.encode(txt)
        if not encoded:
            encoded = [charset.BLANK_INDEX]
        targets.extend(encoded)
        target_lengths.append(len(encoded))

    targets_tensor = torch.tensor(targets, dtype=torch.long)
    target_lengths_tensor = torch.tensor(target_lengths, dtype=torch.long)
    return batch_tensors, targets_tensor, target_lengths_tensor, texts, langs


def train_recognizer(
    mode: str = "indic",
    config_path: str = "configs/recognizer_config.yaml",
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    resume_path: Optional[str] = None,
    n_train: Optional[int] = None,
    n_val: Optional[int] = None,
    save_every_epoch: bool = True,
) -> Dict[str, float]:
    """Train CRNN model with CTC loss, per-epoch checkpointing, and validation CER early stopping."""
    cfg_file = Path(config_path)
    if not cfg_file.is_absolute():
        cfg_file = PROJECT_ROOT / cfg_file
    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    common_cfg = cfg.get("common", {})
    mode_cfg = cfg.get(mode, {})
    save_dir = common_cfg.get("save_dir", "models/recognizers")
    os.makedirs(save_dir, exist_ok=True)

    # 1. Select Charset
    if mode == "indic":
        charset = build_indic_charset()
        charset_file = os.path.join(save_dir, "indic_charset.json")
    elif mode == "arabic":
        charset = build_arabic_charset()
        charset_file = os.path.join(save_dir, "arabic_charset.json")
    else:  # german
        charset = build_german_charset()
        charset_file = os.path.join(save_dir, "german_charset.json")

    charset.save(charset_file)
    LOGGER.info("Initialized %s charset with %d tokens (%s)", mode, len(charset), charset_file)

    # 2. Build Datasets (train/val on synthetic only; real_test never touched)
    languages = mode_cfg.get("languages", ["kannada"] if mode == "indic" else [mode])
    samples_train_per_lang = n_train if n_train is not None else (800 if mode == "indic" else 1200)
    samples_val_per_lang = n_val if n_val is not None else (120 if mode == "indic" else 200)

    train_datasets = []
    val_datasets = []
    for idx, lang_name in enumerate(languages):
        tr_ds, va_ds, _ = get_dataset_splits(
            language=lang_name,
            n_synthetic_train=samples_train_per_lang,
            n_synthetic_val=samples_val_per_lang,
            seed=42 + idx * 100,
        )
        train_datasets.append(tr_ds)
        val_datasets.append(va_ds)

    train_ds = ConcatDataset(train_datasets) if len(train_datasets) > 1 else train_datasets[0]
    val_ds = ConcatDataset(val_datasets) if len(val_datasets) > 1 else val_datasets[0]

    n_epochs = epochs if epochs is not None else mode_cfg.get("epochs", 25)
    b_size = batch_size if batch_size is not None else mode_cfg.get("batch_size", 32)
    learning_rate = lr if lr is not None else mode_cfg.get("lr", 0.0005)
    is_rtl = mode_cfg.get("is_rtl", False)
    checkpoint_name = mode_cfg.get("checkpoint_name", f"best_{mode}_crnn.pth")
    checkpoint_path = os.path.join(save_dir, checkpoint_name)
    last_ckpt_path = os.path.join(save_dir, f"last_{mode}_crnn.pth")

    train_loader = DataLoader(
        train_ds,
        batch_size=b_size,
        shuffle=True,
        collate_fn=lambda b: collate_crnn(b, charset),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=b_size,
        shuffle=False,
        collate_fn=lambda b: collate_crnn(b, charset),
    )

    # 3. Model, Criterion, Optimizer
    device_obj = torch.device(device)
    model = CRNN(
        num_classes=len(charset),
        hidden_size=common_cfg.get("hidden_size", 256),
        num_layers=common_cfg.get("num_layers", 2),
        dropout=common_cfg.get("dropout", 0.3),
        is_rtl=is_rtl,
    ).to(device_obj)

    ctc_loss = nn.CTCLoss(blank=charset.BLANK_INDEX, zero_infinity=True)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    use_amp = (device_obj.type == "cuda" and common_cfg.get("amp_enabled", True))
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_val_cer = float("inf")
    start_epoch = 1

    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device_obj)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 1) + 1
        best_val_cer = ckpt.get("best_val_cer", float("inf"))
        LOGGER.info("Resumed training from %s at epoch %d", resume_path, start_epoch)

    patience = common_cfg.get("patience", 5)
    epochs_no_improve = 0

    LOGGER.info(
        "Starting %s training (%d train, %d val samples) for %d epochs on %s...",
        mode.upper(), len(train_ds), len(val_ds), n_epochs, device,
    )
    for epoch in range(start_epoch, n_epochs + 1):
        model.train()
        train_loss = 0.0
        t0 = time.time()

        for batch_imgs, targets, target_lens, _, _ in train_loader:
            batch_imgs = batch_imgs.to(device_obj)
            targets = targets.to(device_obj)
            target_lens = target_lens.to(device_obj)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device_obj.type, enabled=use_amp):
                log_probs = model(batch_imgs)  # (T, B, num_classes)
                T, B, _ = log_probs.size()
                input_lengths = torch.full(size=(B,), fill_value=T, dtype=torch.long, device=device_obj)
                loss = ctc_loss(log_probs, targets, input_lengths, target_lens)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * B

        avg_train_loss = train_loss / float(len(train_ds))

        # Validation Step
        model.eval()
        val_preds: List[str] = []
        val_refs: List[str] = []
        per_lang_preds: Dict[str, List[str]] = {}
        per_lang_refs: Dict[str, List[str]] = {}
        with torch.no_grad():
            for batch_imgs, _, _, refs, langs in val_loader:
                batch_imgs = batch_imgs.to(device_obj)
                log_probs = model(batch_imgs)
                probs = torch.exp(log_probs)  # (T, B, C)
                max_indices = torch.argmax(probs, dim=-1).permute(1, 0).cpu().tolist()  # (B, T)
                for seq, ref, lg in zip(max_indices, refs, langs):
                    decoded = charset.decode(seq, collapse_repeats=True, remove_blanks=True)
                    val_preds.append(decoded)
                    val_refs.append(ref)
                    per_lang_preds.setdefault(lg, []).append(decoded)
                    per_lang_refs.setdefault(lg, []).append(ref)

        val_cer, val_wer = compute_cer_wer(val_preds, val_refs)
        elapsed = time.time() - t0
        lang_summary = " | ".join(
            f"{lg}: CER={compute_cer_wer(per_lang_preds[lg], per_lang_refs[lg])[0]*100:.1f}%"
            for lg in sorted(per_lang_preds)
        )
        LOGGER.info(
            "Epoch [%02d/%02d] (%.1fs) - Train Loss: %.4f | Val CER: %.2f%% | Val WER: %.2f%% (%s)",
            epoch,
            n_epochs,
            elapsed,
            avg_train_loss,
            val_cer * 100,
            val_wer * 100,
            lang_summary,
        )

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_cer": min(best_val_cer, val_cer),
            "val_cer": val_cer,
            "val_wer": val_wer,
            "charset_name": charset.name,
            "is_rtl": is_rtl,
            "mode": mode,
        }

        # Always save latest checkpoint every epoch
        torch.save(ckpt_payload, last_ckpt_path)
        if save_every_epoch:
            epoch_ckpt_path = os.path.join(save_dir, f"epoch_{epoch:02d}_{mode}_crnn.pth")
            torch.save(ckpt_payload, epoch_ckpt_path)
            LOGGER.info("  --> Saved epoch %d checkpoint to %s", epoch, epoch_ckpt_path)

        if val_cer <= best_val_cer:
            best_val_cer = val_cer
            epochs_no_improve = 0
            torch.save(ckpt_payload, checkpoint_path)
            LOGGER.info("  --> Saved new best %s checkpoint (CER: %.2f%%) to %s", mode, best_val_cer * 100, checkpoint_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                LOGGER.info("Early stopping triggered after %d epochs without CER improvement.", patience)
                break

    return {
        "mode": mode,
        "best_val_cer": best_val_cer,
        "checkpoint_path": checkpoint_path,
        "last_checkpoint_path": last_ckpt_path,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train custom CRNN handwriting recognizers")
    parser.add_argument("--mode", type=str, default="indic", choices=["indic", "arabic", "german"], help="Recognizer mode")
    parser.add_argument("--config", type=str, default="configs/recognizer_config.yaml", help="Path to config YAML")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--n-train", type=int, default=None, help="Synthetic training samples per language")
    parser.add_argument("--n-val", type=int, default=None, help="Synthetic validation samples per language")
    parser.add_argument("--save-every-epoch", action="store_true", default=True, help="Save a checkpoint every epoch")
    parser.add_argument("--no-save-every-epoch", dest="save_every_epoch", action="store_false")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint resume path")
    args = parser.parse_args()

    train_recognizer(
        mode=args.mode,
        config_path=args.config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        resume_path=args.resume,
        n_train=args.n_train,
        n_val=args.n_val,
        save_every_epoch=args.save_every_epoch,
    )
