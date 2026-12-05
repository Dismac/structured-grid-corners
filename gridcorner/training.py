from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import ChessboardDataset, collate_samples, load_records, move_batch, records_from_manifest, split_records
from .evaluation import evaluate_model
from .losses import compute_loss
from .model import GridCornerNet, ModelConfig
from .runtime import capture_rng, restore_rng, save_checkpoint, save_json, seed_everything, select_device


def validate_checkpoint_compatibility(requested, loaded, args, payload):
    if (requested.coarse_head, requested.refinement_head) != (loaded.coarse_head, loaded.refinement_head):
        raise ValueError('Checkpoint architecture differs from requested coarse/refinement heads; use matching code/config, not an old run for the new heatmap model')
    if args.resume and requested.to_dict()!=loaded.to_dict():
        raise ValueError('Resume model configuration differs; board switches and decoder parameters must match the checkpoint')
    if args.resume and (payload.get('inference_only') or 'optimizer_state_dict' not in payload):
        raise ValueError('An initialization/inference checkpoint cannot resume training; use --init-checkpoint and a new output directory')
    if requested.board_aware!=loaded.board_aware:
        migration=getattr(args,'init_checkpoint',None) and requested.board_aware and not loaded.board_aware
        if not migration:
            raise ValueError('Board architecture differs; use --init-checkpoint for explicit v0.3 to v0.4 initialization')
    if requested.line_aware!=loaded.line_aware:
        if not (getattr(args,'init_checkpoint',None) and requested.line_aware and not loaded.line_aware):
            raise ValueError('Line architecture differs; use --init-checkpoint for explicit line_r2 migration')
    for switch in ('topology_aware','evidence_aware'):
        if getattr(requested,switch)!=getattr(loaded,switch):
            if not (args.init_checkpoint and getattr(requested,switch) and not getattr(loaded,switch)):
                raise ValueError(f'{switch} differs; use explicit initialization to add a head')
    if args.resume and loaded.coarse_head == 'heatmap_grid':
        for field in ('coarse_warmup_epochs', 'teacher_epochs','degradation_probability'):
            if payload.get('args', {}).get(field,0 if field=='degradation_probability' else None) != getattr(args, field,0):
                raise ValueError(f'Resume curriculum differs: {field}; use the original training config')
        if (loaded.topology_aware or loaded.evidence_aware) and payload.get('args',{}).get('new_lr_multiplier')!=getattr(args,'new_lr_multiplier',500.):
            raise ValueError('Resume new-head learning rate multiplier differs from checkpoint')
        if (loaded.topology_aware or loaded.evidence_aware):
            for field in ('lr','weight_decay'):
                if payload.get('args',{}).get(field)!=getattr(args,field,None):
                    raise ValueError(f'Resume optimizer {field} differs; use --init-checkpoint for a new training policy')


def initialize_weights(model,payload):
    """Strict shared-weight transfer; only known new board modules may miss."""
    loaded=ModelConfig.from_dict(payload['model_config'])
    additions={
        'board_aware':('board_mask_head.','board_candidate_scorer.','board_observation_embedding.'),
        'line_aware':('line_prior_head.','line_prior_projection.'),
        'topology_aware':('topology_head.',),
        'evidence_aware':('evidence_head.',)
    }
    prefixes=tuple(prefix for switch,names in additions.items()
                   if getattr(model.config,switch) and not getattr(loaded,switch) for prefix in names)
    expected={key for key in model.state_dict() if key.startswith(prefixes)}
    result=model.load_state_dict(payload['model_state_dict'],strict=False)
    if result.unexpected_keys or set(result.missing_keys)!=expected:
        raise ValueError(f'Unexpected initialization mismatch: {result}')
    migration=None
    if expected:
        migration=('v0.4_to_v0.6' if model.config.topology_aware or model.config.evidence_aware
                   else 'v0.4_r1_to_line_r2' if loaded.board_aware else 'v0.3_to_v0.4')
    return {'migration':migration,'new_tensors':sorted(expected),
            'shared_tensors_loaded':len(payload['model_state_dict'])}


def make_optimizer(model, lr, new_lr_multiplier=500., weight_decay=1e-4):
    groups={'inherited':[], 'new_heads':[]}
    for name,param in model.named_parameters():
        key='new_heads' if name.startswith(('topology_head.','evidence_head.')) else 'inherited'
        groups[key].append(param)
    groups=[dict(name=key,params=params,lr=lr*(new_lr_multiplier if key=='new_heads' else 1))
            for key,params in groups.items() if params]
    return torch.optim.AdamW(groups,lr=lr,weight_decay=weight_decay)


def optimizer_summary(optimizer):
    return [{'name':g.get('name',f'group_{i}'),'lr':g['lr'],
             'parameter_tensors':len(g['params']),'parameters':sum(p.numel() for p in g['params'])}
            for i,g in enumerate(optimizer.param_groups)]


def parse_args():
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--config")
    known, _ = preliminary.parse_known_args()
    parser = argparse.ArgumentParser(description="Train a single-image grid-aware chessboard corner detector")
    parser.add_argument("--config")
    parser.add_argument("--data-roots", nargs="+",
                        help="One or more annotated dataset directories or annotation files; nested datasets are discovered automatically")
    parser.add_argument("--out-dir", default="runs/topology_evidence_v06")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument('--new-lr-multiplier',type=float,default=500.)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1109)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--allow-single-session-split", action="store_true")
    parser.add_argument("--teacher-epochs", type=int, default=20)
    parser.add_argument("--coarse-warmup-epochs", type=int, default=2)
    parser.add_argument("--geometry-weight", type=float, default=0.2)
    parser.add_argument("--backbone-max-side", type=int, default=1280)
    parser.add_argument("--token-dim", type=int, default=64)
    parser.add_argument("--feature-channels", type=int, default=32)
    parser.add_argument("--coarse-head", choices=("heatmap_grid", "grid_match", "legacy"), default="heatmap_grid")
    parser.add_argument("--heatmap-sigma", type=float, default=1.)
    parser.add_argument("--heatmap-peak-threshold", type=float, default=.05)
    parser.add_argument("--heatmap-max-peaks", type=int, default=256)
    parser.add_argument("--heatmap-seed-cells", type=int, default=24)
    parser.add_argument("--heatmap-fit-iterations", type=int, default=3)
    parser.add_argument("--heatmap-min-support", type=float, default=.25)
    parser.add_argument("--heatmap-roi-loss-weight", type=float, default=.1)
    parser.add_argument("--grid-update-cell-limit", type=float, default=.25)
    parser.add_argument("--coarse-roi-size", type=int, default=32)
    parser.add_argument("--coarse-roi-max-size", type=int, default=64)
    parser.add_argument("--coarse-samples-per-cell", type=int, default=4)
    parser.add_argument("--coarse-roi-samples-per-bin", type=int, default=2)
    parser.add_argument("--coarse-roi-margin", type=float, default=.1)
    parser.add_argument("--coarse-match-layers", type=int, default=2)
    parser.add_argument("--coarse-match-topk", type=int, default=3)
    parser.add_argument("--coarse-fit-iterations", type=int, default=2)
    parser.add_argument("--refinement-head", choices=("geometry", "mlp"), default="geometry")
    parser.add_argument("--refinement-prior-min", type=float, default=.001)
    parser.add_argument("--refinement-prior-max", type=float, default=.25)
    parser.add_argument("--refinement-prior-init", type=float, default=.02)
    parser.add_argument("--refinement-gradient-scale", type=float, default=.05)
    parser.add_argument("--refinement-collinear-weight", type=float, default=.1)
    parser.add_argument("--refinement-step-weight", type=float, default=.05)
    parser.add_argument("--refinement-weight-sigma", type=float, default=1.5)
    parser.add_argument("--refinement-weight-loss", type=float, default=.05)
    parser.add_argument("--refinement-prior-loss", type=float, default=.01)
    parser.add_argument("--reflection-probability", type=float, default=0.25)
    parser.add_argument('--edge-dropout-probability',type=float,default=.25)
    parser.add_argument('--degradation-probability',type=float,default=0.)
    for name,field in ModelConfig.__dataclass_fields__.items():
        if not name.startswith(('board_','line_','topology_','evidence_')):continue
        flag='--'+name.replace('_','-')
        if isinstance(field.default,bool):
            parser.add_argument(flag,action=argparse.BooleanOptionalAction,default=field.default)
        else:
            parser.add_argument(flag,type=type(field.default),default=field.default)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--steps-per-epoch", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--resume")
    parser.add_argument("--init-checkpoint")
    parser.add_argument("--split-manifest", help="Use a fixed train/val record manifest shared by comparison runs")
    parser.add_argument("--log-every", type=int, default=20)
    if known.config:
        configuration = json.loads(Path(known.config).read_text())
        valid = {action.dest for action in parser._actions}
        unknown = set(configuration) - valid
        if unknown:
            parser.error(f"Unknown config fields: {sorted(unknown)}")
        parser.set_defaults(**configuration)
    args = parser.parse_args()
    if not args.data_roots:
        parser.error("--data-roots is required, directly or in --config")
    if min(args.epochs, args.batch_size, args.grad_accum_steps) < 1:
        parser.error("epochs, batch-size and grad-accum-steps must be positive")
    if args.new_lr_multiplier<=0:
        parser.error('new-lr-multiplier must be positive')
    if args.coarse_warmup_epochs < 0 or args.teacher_epochs < 0:
        parser.error('coarse-warmup-epochs and teacher-epochs must be nonnegative')
    if args.resume and args.init_checkpoint:
        explicit_init=any(arg=='--init-checkpoint' or arg.startswith('--init-checkpoint=') for arg in sys.argv[1:])
        explicit_resume=any(arg=='--resume' or arg.startswith('--resume=') for arg in sys.argv[1:])
        if explicit_init and not explicit_resume:
            args.resume=None
        elif explicit_resume and not explicit_init:
            args.init_checkpoint=None
        else:
            parser.error("Choose --resume or --init-checkpoint")
    if not 0 <= args.edge_dropout_probability <= 1:
        parser.error('edge-dropout-probability must be in [0,1]')
    if not 0 <= args.degradation_probability <= 1:
        parser.error('degradation-probability must be in [0,1]')
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.cpu_threads)
    seed_everything(args.seed)
    device = select_device(args.device)
    out_dir = Path(args.out_dir).expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not args.resume:
        raise RuntimeError(f"Output directory is not empty: {out_dir}; choose a new run or --resume")
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(args.data_roots)
    if args.split_manifest:
        manifest = json.loads(Path(args.split_manifest).read_text())
        train_records, val_records = records_from_manifest(records, manifest)
        split_mode = manifest["mode"]
    else:
        train_records, val_records, split_mode = split_records(records, args.val_ratio, args.seed, args.allow_single_session_split)
        manifest = {
            "mode": split_mode, "seed": args.seed,
            "train": [record["record_key"] for record in train_records],
            "val": [record["record_key"] for record in val_records], "data_roots": args.data_roots,
        }
    model_fields = ("backbone_max_side", "feature_channels", "token_dim", "coarse_head", "coarse_roi_size",
                    "coarse_roi_max_size", "coarse_samples_per_cell", "coarse_roi_samples_per_bin", "coarse_roi_margin",
                    "coarse_match_layers", "coarse_match_topk", "coarse_fit_iterations", "refinement_head",
                    "refinement_prior_min", "refinement_prior_max", "refinement_prior_init", "refinement_gradient_scale",
                    "refinement_collinear_weight", "refinement_step_weight", "refinement_weight_sigma",
                    "refinement_weight_loss", "refinement_prior_loss", "heatmap_sigma", "heatmap_peak_threshold",
                    "heatmap_max_peaks", "heatmap_seed_cells", "heatmap_fit_iterations", "heatmap_min_support",
                    "heatmap_roi_loss_weight", "grid_update_cell_limit")
    model_fields+=tuple(name for name in ModelConfig.__dataclass_fields__ if name.startswith(('board_','line_','topology_','evidence_')))
    config = ModelConfig(**{name: getattr(args, name) for name in model_fields})
    payload = None
    if args.resume or args.init_checkpoint:
        payload = torch.load(args.resume or args.init_checkpoint, map_location="cpu", weights_only=True)
        loaded_config = ModelConfig.from_dict(payload["model_config"])
        validate_checkpoint_compatibility(config, loaded_config, args, payload)
        if args.resume:config = loaded_config
    if args.resume:
        old_manifest = payload["split_manifest"]
        if old_manifest["train"] != manifest["train"] or old_manifest["val"] != manifest["val"]:
            raise ValueError("Resume split differs from checkpoint; use the original roots, seed and val-ratio")
    model = GridCornerNet(config).to(device)
    if payload:
        initialization=initialize_weights(model,payload)
        initialization['checkpoint']=args.resume or args.init_checkpoint
        save_json(out_dir/('resume_load.json' if args.resume else 'initialization.json'),initialization)
    optimizer = make_optimizer(model,args.lr,args.new_lr_multiplier,args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    use_amp = args.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    start_epoch, best_metric, history = 1, float("inf"), []
    if args.resume:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        scheduler.load_state_dict(payload["scheduler_state_dict"])
        if args.epochs > payload["args"]["epochs"]:
            scheduler.T_max = args.epochs
        scaler.load_state_dict(payload["scaler_state_dict"])
        start_epoch = payload["epoch"] + 1
        best_metric = payload["best_metric"]
        history = payload["history"]
        restore_rng(payload.get("rng_state"))
    train_dataset = ChessboardDataset(train_records, args.augment, args.reflection_probability,args.edge_dropout_probability,args.degradation_probability)
    val_dataset = ChessboardDataset(val_records)
    loader_generator = torch.Generator()
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        collate_fn=collate_samples, pin_memory=device.type == "cuda", generator=loader_generator,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        collate_fn=collate_samples, pin_memory=device.type == "cuda",
    )
    save_json(out_dir / "train_config.json", vars(args))
    save_json(out_dir / "model_config.json", config.to_dict())
    save_json(out_dir / "split_manifest.json", manifest)
    save_json(out_dir / 'optimizer_groups.json',optimizer_summary(optimizer))
    environment = {
        "torch": torch.__version__, "device": str(device), "cuda_runtime": torch.version.cuda,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "coarse_head": config.coarse_head,
        "refinement_head": config.refinement_head,
        'board_aware':config.board_aware,
        'line_aware':config.line_aware,
        'board_origin_search':config.board_origin_search,
        'topology_aware':config.topology_aware,
        'evidence_aware':config.evidence_aware,
        'optimizer_groups':optimizer_summary(optimizer),
        "train_images": len(train_records), "val_images": len(val_records), "split_mode": split_mode,
    }
    if device.type == "cuda":
        environment["gpu"] = torch.cuda.get_device_name(device)
    save_json(out_dir / "environment.json", environment)
    print(json.dumps(environment, ensure_ascii=False), flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.monotonic()
        model.train()
        loader_generator.manual_seed(args.seed + epoch)
        warmup = args.coarse_warmup_epochs if config.coarse_head == 'heatmap_grid' else 0
        coarse_only = epoch <= warmup
        teacher_probability = max(0.0, 1 - max(0, epoch-warmup-1)/args.teacher_epochs) if args.teacher_epochs > 0 else 0.0
        optimizer.zero_grad(set_to_none=True)
        learning_rates_used={g.get('name',f'group_{i}'):g['lr'] for i,g in enumerate(optimizer.param_groups)}
        total_steps = min(len(train_loader), args.steps_per_epoch) if args.steps_per_epoch else len(train_loader)
        totals = {}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for step_index, batch in enumerate(train_loader):
            if step_index >= total_steps:
                break
            batch = move_batch(batch, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                output = model(batch["images"], batch["specs"], batch["image_sizes"], batch, teacher_probability)
            with torch.autocast(device_type=device.type, enabled=False):
                losses = compute_loss(output, batch, args.geometry_weight, coarse_only=coarse_only)
            if not bool(torch.isfinite(losses["loss"])):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step_index}")
            group_start = (step_index // args.grad_accum_steps) * args.grad_accum_steps
            group_size = min(args.grad_accum_steps, total_steps - group_start)
            scaler.scale(losses["loss"] / group_size).backward()
            if (step_index + 1) % args.grad_accum_steps == 0 or step_index + 1 == total_steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach())
            if args.log_every and ((step_index + 1) % args.log_every == 0 or step_index + 1 == total_steps):
                print(json.dumps({"phase": "train", "epoch": epoch, "step": step_index + 1,
                                  "steps": total_steps, "loss": float(losses["loss"].detach())}), flush=True)
        scheduler.step()
        metrics, _ = evaluate_model(model, val_loader, device, args.max_val_batches)
        record = {
            "epoch": epoch, "teacher_probability": teacher_probability, "coarse_only": coarse_only,
            'pipeline_revision':'topology_evidence_v06' if (config.topology_aware or config.evidence_aware) else 'origin_grid_r3' if config.board_origin_search else 'line_grid_r2' if config.line_aware else 'board_grid_r1' if config.board_aware else 'historical',
            "lr": optimizer.param_groups[0]["lr"], "seconds": time.monotonic() - started,
            'learning_rates_used':learning_rates_used,
            'learning_rates_next':{g.get('name',f'group_{i}'):g['lr'] for i,g in enumerate(optimizer.param_groups)},
            "train": {name: value / max(total_steps, 1) for name, value in totals.items()}, "val": metrics,
        }
        if device.type == "cuda":
            record["peak_cuda_memory_mib"] = torch.cuda.max_memory_allocated(device) / 1024 ** 2
        history.append(record)
        is_best = metrics["mean_corner_error_px"] < best_metric
        best_metric = min(best_metric, metrics["mean_corner_error_px"])
        checkpoint = {
            "format_version": 9 if (config.topology_aware or config.evidence_aware) else 7 if config.board_origin_search else 6 if config.line_aware else 5 if config.board_aware else 4 if config.coarse_head == 'heatmap_grid' else 3,
            "pipeline_revision": 'topology_evidence_v06' if (config.topology_aware or config.evidence_aware) else 'origin_grid_r3' if config.board_origin_search else 'line_grid_r2' if config.line_aware else 'board_grid_r1' if config.board_aware else 'heatmap_grid_r1' if config.coarse_head == 'heatmap_grid' else 'historical',
            "epoch": epoch, "model_config": config.to_dict(),
            
            "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "scaler_state_dict": scaler.state_dict(),
            "best_metric": best_metric, "metrics": metrics, "args": vars(args),
            "split_manifest": manifest, "history": history, "rng_state": capture_rng(),
            'decoder_transition':None if payload is None else payload.get('decoder_transition'),
        }
        save_checkpoint(out_dir / "last.pt", checkpoint)
        if is_best:
            save_checkpoint(out_dir / "best.pt", checkpoint)
        save_json(out_dir / "history.json", history)
        print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
