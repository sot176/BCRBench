"""Training entry point for risk-prediction models (accelerate-based)."""

import os
import logging
from typing import Any, Optional
import torch
import wandb
from accelerate import Accelerator
from torch.utils.data import DataLoader

from utils import create_logger
from models.model_factory import get_model
from .train_utils import train_one_epoch, evaluate, get_param_groups, linear_warmup, load_checkpoint, \
    save_checkpoint
from config.config import cfg
from utils import loss_factory, MeanVarianceLoss, ProbOrdiLoss


def train_val(
    args: Any,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    path_logger: str,
    path_model: str,
    accelerator: Accelerator,
) -> None:
    """
    Main training loop with validation, checkpointing, and early stopping.

    Handles distributed training with mixed precision, learning rate scheduling, checkpoint management,
    and integration with Weights & Biases (WandB) for experiment tracking.

    Args:
        args: Training configuration arguments containing model, dataset, learning rate, epochs,
              scheduler settings, and other training hyperparameters.
        train_loader: PyTorch DataLoader for training split.
        valid_loader: PyTorch DataLoader for validation split.
        path_logger: Path to save training log file.
        path_model: Path to save final trained model weights.
        accelerator: Hugging Face Accelerator instance for distributed training and mixed precision.

    Returns:
        None. Saves checkpoints and final model to disk, logs metrics to WandB.

    Raises:
        FileNotFoundError: If checkpoint or model paths are invalid.
        RuntimeError: If model loading or training fails.
    """
    # Initialize logger
    logger: Optional[logging.Logger] = create_logger(path_logger) if accelerator.is_main_process else None
    if accelerator.is_main_process:
        logger.info(f"Number Training Epochs: {args.num_epochs}")

    # load the MammoRegNet checkpoint used by the registration-based models
    # (ImgFeatAlign, LMV-Net, FlexLMV-Net)
    path_saved_reg_model = (cfg["paths"]["csaw_path_saved_reg_model"]
                            if args.dataset == "CSAW"
                            else cfg["paths"]["embed_path_saved_reg_model"]
                            )
    if accelerator.is_main_process:
        logger.info(f"Path reg model: {path_saved_reg_model}")
    
    # --- Model, Optimizer, and Scheduler Setup ---
    # load the risk prediction model (e.g. OA-BreaCR, Mirai, ImgFeatAlign, LMV-Net, VMRA-MaR, etc.)
    model_risk = get_model(
        args.model,
        args=args,
        path_saved_reg_model=path_saved_reg_model,
    )

    total_params = sum(p.numel() for p in model_risk.parameters())
    trainable_params = sum(p.numel() for p in model_risk.parameters() if p.requires_grad)

    if accelerator.is_main_process:
        logger.info(f"Risk prediction model:\n{model_risk}")
        logger.info(f"Total parameters:     {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,}")
        logger.info(f"Total params (M):     {total_params / 1e6:.2f} M")

    # Set up optimizer with parameter groups for differential learning rates (lower LR for pretrained encoder, higher LR for new modules)
    param_groups = get_param_groups(args, model_risk, base_lr=args.learning_rate)

    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    warmup_steps = args.warmup_steps #5000  # Number of warm-up steps
    warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
                                                         lr_lambda=lambda step: linear_warmup(step, warmup_steps))
    
    # Optional validation-based scheduler
    scheduler = None
    if args.use_scheduler:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=args.lr_decay,
                                                               patience=args.patience_lr_scheduler,min_lr=1e-7, verbose=True)

        if accelerator.is_main_process:
            logger.info(f"Scheduler configured: {type(scheduler).__name__}")

    # --- Prepare with Accelerator ---
    model_risk, optimizer, train_loader, valid_loader, scheduler, warmup_scheduler  = accelerator.prepare(
        model_risk, optimizer, train_loader, valid_loader, scheduler, warmup_scheduler
    )

    # --- WandB Initialization ---
    if accelerator.is_main_process:
        wandb.init(project="Breast_Cancer_Risk_Prediction", config={
            "Optimizer": "AdamW", "architecture": args.model, "dataset": args.dataset,
            "epochs": args.num_epochs, "learning_rate": args.learning_rate, "Weight_decay": args.weight_decay,
        })
        wandb.define_metric("epoch", hidden=True)
        for metric in ["Training Risk Loss", "Training C-index", "Validation Risk Loss", "Validation C-index","Learning Rate",
                       "Train Year 1 AUC", "Train Year 2 AUC", "Train Year 3 AUC", "Train Year 4 AUC", "Train Year 5 AUC",  "Val Year 1 AUC", "Val Year 2 AUC", "Val Year 3 AUC", "Val Year 4 AUC", "Val Year 5 AUC"]:
            wandb.define_metric(metric, step_metric="epoch")

    start_epoch = 0
    global_step = 0
    best_c_index = 0.0
    patience_counter = 0

    # --- Optional Checkpoint Resumption ---
    if args.resume_from is not None:
        start_epoch, global_step, best_c_index = load_checkpoint(
            args.resume_from,
            model_risk,
            optimizer,
            scheduler,
            warmup_scheduler,
            accelerator,
        )
        patience_counter = 0 

        if accelerator.is_main_process:
            logger.info(f"Resumed from {args.resume_from} at epoch {start_epoch}")

    # WandB (resume-safe)
    if accelerator.is_main_process:
        wandb.init(
            project="Breast_Cancer_Risk_Prediction",
            resume="allow",
            id=args.wandb_id if hasattr(args, "wandb_id") else None,
            config=vars(args),
        )
    if args.model == "OA-BreaCR":
        criterion_POE = ProbOrdiLoss(distance=args.distance, alpha_coeff=args.alpha_coeff,
                                 beta_coeff=args.beta_coeff, margin=args.margin,
                                 main_loss_type='cls', criterion='l1',
                                 start_label=args.start_label)
        criterion_MV = MeanVarianceLoss(
            cumpet_ce_loss=False, start_label=args.start_label
        )
    else:
        criterion_POE = None
        criterion_MV = None

    loss_fn = loss_factory(args, criterion_POE=criterion_POE, criterion_MV=criterion_MV)

    # --------------------------------------------------
    # Loop over epochs
    # --------------------------------------------------
    for epoch in range(start_epoch, args.num_epochs):
        # --- Training ---
        avg_train_loss, train_c_index, auc_results_train = train_one_epoch(model_risk, train_loader, optimizer, accelerator,  warmup_scheduler, global_step, warmup_steps, loss_fn )

        # --- Validation ---
        val_risk_loss, val_c_index, auc_results = evaluate(model_risk, valid_loader, accelerator, loss_fn )

        # --- Logging, Checkpointing, and Early Stopping (on main process) ---
        if accelerator.is_main_process:
            if accelerator.is_main_process:
                print_msg = f"##### Epoch: {epoch} ##### | Training Loss: {avg_train_loss:.4f}, Training C-index: {train_c_index:.4f} | Validation Loss: {val_risk_loss:.4f}, Validation C-index: {val_c_index:.4f}"
                logger.info(print_msg)
                print(print_msg)

            # Log to WandB
            wandb.log({
                "epoch": epoch,
                "Training Risk Loss": avg_train_loss,
                "Training C-index": train_c_index,
                "Validation Risk Loss": val_risk_loss,
                "Validation C-index": val_c_index,
            })
            for year, auc in auc_results_train.items():
                logger.info(f"Train Year {year + 1}: AUC = {auc:.6f}")
                wandb.log({f"Train Year {year + 1} AUC": auc, "epoch": epoch})

            for year, auc in auc_results.items():
                logger.info(f"Val Year {year + 1}: AUC = {auc:.6f}")
                wandb.log({f"Val Year {year + 1} AUC": auc, "epoch": epoch})

            # Scheduler step
            if scheduler and global_step >= warmup_steps:
                scheduler.step(val_c_index)

            # Checkpoint and Early Stopping Logic
            unwrapped_model = accelerator.unwrap_model(model_risk)
            if epoch % 10 == 0:
                save_checkpoint(
                    accelerator, model_risk, optimizer, scheduler,
                    warmup_scheduler, epoch, global_step, best_c_index,
                    os.path.join(args.results_dir, f"checkpoint_{epoch:04d}.pth")
                )
            # Save best model based on validation C-index
            if val_c_index > best_c_index:
                best_c_index = val_c_index
                patience_counter = 0
                save_checkpoint(
                    accelerator, model_risk, optimizer, scheduler,
                    warmup_scheduler, epoch, global_step, best_c_index,
                    os.path.join(args.results_dir,
                                 f"best_model_risk_prediction_id-{args.id_training}.pth")
                )
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    logger.info("Early stopping triggered.")
                    accelerator.save(unwrapped_model.state_dict(), os.path.join(args.results_dir,
                                                                                f"early_stopping_risk_prediction_id-{args.id_training}.pth"))
                    break  # Exit loop

        # Synchronize processes before next epoch
        accelerator.wait_for_everyone()
        global_step += len(train_loader)

    # --- Final Model Saving and WandB Artifact Logging ---
    if accelerator.is_main_process:
        logger.info("Saving final model ...")
        unwrapped_model = accelerator.unwrap_model(model_risk)
        accelerator.save(unwrapped_model.state_dict(), path_model)

        artifact = wandb.Artifact("model", type="model")
        artifact.add_file(path_model)
        wandb.log_artifact(artifact)
        wandb.finish()