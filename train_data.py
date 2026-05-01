from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from core.loss_metrics import SemanticAnchorLoss
from core.processor import RSALogic
from core.semantic_targets import ClsTargetEncoder
from data_loader import MultiSourceInstructionLoader


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RSA (Encoder+Decoder) on Alpaca with CLS targets")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-batches-per-epoch", type=int, default=200, help="Cap steps per epoch for faster runs")
    parser.add_argument("--beta-cosine", type=float, default=0.25, help="Weight for cosine reconstruction loss")
    parser.add_argument("--backbone", type=str, default="roberta-base")
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/rsa_latest.pt")
    parser.add_argument("--history", type=str, default="data/train_history.jsonl")
    parser.add_argument("--report", type=str, default="data/train_report.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_grad_enabled(True)

    rsa = RSALogic(
        latent_dim=args.latent_dim,
        max_seq_len=args.max_seq_len,
        device=device,
        backbone_model=args.backbone,
    )
    rsa.set_mode("train")

    target_encoder = ClsTargetEncoder(model_name=args.backbone, device=device)
    if target_encoder.hidden_size != rsa.token_dim:
        raise ValueError("Target hidden size must match RSADecoder output_dim/token_dim.")

    loss_fn = SemanticAnchorLoss()
    optimizer = torch.optim.AdamW(rsa.trainable_parameters(), lr=args.lr, weight_decay=args.weight_decay)

    loader = MultiSourceInstructionLoader(batch_size=args.batch_size)

    history_path = Path(args.history)
    if history_path.exists():
        history_path.unlink()

    global_step = 0
    last_metrics: dict[str, float] | None = None

    for epoch in range(1, args.epochs + 1):
        running_loss = 0.0
        running_cos = 0.0
        batches = 0

        for batch_idx, batch in enumerate(loader.iter_batches_by_label("alpaca")):
            if batch_idx >= args.max_batches_per_epoch:
                break

            texts = batch.instructions
            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                target = target_encoder.encode(texts, max_length=args.max_seq_len).detach()

            anchor, recon = rsa.forward_reconstruction_from_texts(texts)

            loss_mse = loss_fn.mse_reconstruction_loss(recon, target)
            loss_cos = loss_fn.cosine_intent_loss(recon, target)
            loss = loss_mse + args.beta_cosine * loss_cos
            loss.backward()

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(rsa.trainable_parameters(), args.grad_clip)

            optimizer.step()

            with torch.no_grad():
                cos = F.cosine_similarity(recon, target, dim=-1).mean().item()

            global_step += 1
            batches += 1
            running_loss += float(loss.detach().cpu().item())
            running_cos += float(cos)

            last_metrics = {
                "epoch": float(epoch),
                "step": float(global_step),
                "loss_total": float(loss.detach().cpu().item()),
                "loss_mse": float(loss_mse.detach().cpu().item()),
                "loss_cosine": float(loss_cos.detach().cpu().item()),
                "cosine_recon_target": float(cos),
            }
            _append_jsonl(history_path, last_metrics)

        avg_loss = running_loss / max(batches, 1)
        avg_cos = running_cos / max(batches, 1)
        print(f"[epoch {epoch}] avg_loss={avg_loss:.6f} avg_cos={avg_cos:.6f} batches={batches}")

    ckpt_path = Path(args.checkpoint)
    saved = rsa.save_checkpoint(ckpt_path)

    report = {
        "checkpoint": str(saved.resolve()),
        "history": str(history_path.resolve()),
        "device": device,
        "backbone": args.backbone,
        "latent_dim": args.latent_dim,
        "max_seq_len": args.max_seq_len,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "max_batches_per_epoch": args.max_batches_per_epoch,
        "beta_cosine": args.beta_cosine,
        "final_step_metrics": last_metrics or {},
    }

    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 72)
    print("RSA Training Complete")
    print("=" * 72)
    print(f"checkpoint : {saved.resolve()}")
    print(f"history    : {history_path.resolve()}")
    print(f"report     : {out.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    main()
