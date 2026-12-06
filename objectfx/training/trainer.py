import os
import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, ConcatDataset, DistributedSampler
from diffusers import FluxPipeline
from peft import LoraConfig, get_peft_model

from objectfx.models.objectfx_model import ObjectFXModel
from objectfx.models.flux_transformer import patch_flux_transformer, register_sda_processors
from objectfx.data.dataset import ObjectFXDataset
from objectfx.training.losses import ObjectFXLoss
from objectfx.training.train_step import train_step
from objectfx.training.visual_log import save_visual_log


def setup_ddp(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def broadcast_lora_params(pipe):
    if not (dist.is_available() and dist.is_initialized()):
        return
    for p in pipe.transformer.parameters():
        if p.requires_grad:
            dist.broadcast(p.data, src=0)


def build_dataloader(config, rank, world_size):
    datasets = []
    for path in config["manifest_paths"]:
        if path and os.path.exists(path):
            ds   = ObjectFXDataset(path, size=config.get("size", 512))
            name = os.path.basename(os.path.dirname(path))
            if rank == 0:
                print(f"  {name:<20s}: {len(ds):>6d} samples", flush=True)
            datasets.append(ds)
        else:
            if rank == 0:
                print(f"  MISSING: {path}", flush=True)

    assert datasets, "No valid manifests found."
    dataset = ConcatDataset(datasets)
    if rank == 0:
        print(f"  {'Total':<20s}: {len(dataset):>6d} samples", flush=True)

    sampler = DistributedSampler(
        dataset,
        num_replicas = world_size,
        rank         = rank,
        shuffle      = True,
        drop_last    = True,
    )
    loader = DataLoader(
        dataset,
        batch_size  = config.get("batch_size", 1),
        sampler     = sampler,
        num_workers = config.get("num_workers", 2),
        pin_memory  = True,
        drop_last   = True,
    )
    return loader, sampler


def find_latest_checkpoint(save_dir):
    latest = os.path.join(save_dir, "latest.txt")
    if os.path.exists(latest):
        with open(latest) as f:
            name = f.read().strip()
        path = os.path.join(save_dir, name)
        if os.path.exists(path):
            return path
    if not os.path.exists(save_dir):
        return None
    ckpts = sorted([d for d in os.listdir(save_dir)
                    if d.startswith("step_") and os.path.isdir(os.path.join(save_dir, d))])
    return os.path.join(save_dir, ckpts[-1]) if ckpts else None


def save_checkpoint(pipe, model, optimizer, step, save_dir):
    ckpt     = os.path.join(save_dir, f"step_{step:08d}")
    lora_dir = os.path.join(ckpt, "lora_weights")
    os.makedirs(lora_dir, exist_ok=True)
    pipe.transformer.save_pretrained(lora_dir)
    raw = model.module if hasattr(model, "module") else model
    torch.save({
        "global_step": step,
        "model":       raw.state_dict(),
        "optimizer":   optimizer.state_dict(),
    }, os.path.join(ckpt, "aux.pt"))
    with open(os.path.join(save_dir, "latest.txt"), "w") as f:
        f.write(f"step_{step:08d}\n")
    print(f"  checkpoint saved -> step_{step:08d}", flush=True)


def train(rank, config, world_size):
    setup_ddp(rank, world_size)
    device  = torch.device(f"cuda:{rank}")
    dtype   = torch.bfloat16
    is_main = rank == 0

   
    if is_main:
        print(f"\n[1/5] Loading FLUX.1-dev...", flush=True)

    pipe = FluxPipeline.from_pretrained(config["flux_path"], torch_dtype=dtype)
    for comp in pipe.components.values():
        if hasattr(comp, "parameters"):
            for p in comp.parameters():
                p.requires_grad_(False)

    lora_cfg = LoraConfig(
        r              = config["lora_rank"],
        lora_alpha     = config["lora_alpha"],
        target_modules = ["to_q", "to_k", "to_v", "to_out.0",
                          "add_q_proj", "add_k_proj", "add_v_proj"],
        lora_dropout   = 0.0,
        bias           = "none",
    )
    pipe.transformer = get_peft_model(pipe.transformer, lora_cfg)
    pipe.transformer.to(device)
    pipe.vae.to(device)
    pipe.text_encoder.to("cpu")
    pipe.text_encoder_2.to("cpu")
    pipe.transformer.enable_gradient_checkpointing()
    pipe.transformer.train()

    patch_flux_transformer(pipe.transformer)
    register_sda_processors(pipe.transformer, N_img=1024)

    if is_main:
        lora_p = sum(p.numel() for p in pipe.transformer.parameters() if p.requires_grad)
        print(f"[2/5] LoRA attached — {lora_p/1e6:.2f}M trainable params", flush=True)

    
    broadcast_lora_params(pipe)
    dist.barrier()
    if is_main:
        print(f"      LoRA weights broadcast to all ranks", flush=True)

   
    if is_main:
        print(f"[3/5] Building ObjectFX modules...", flush=True)

    objectfx_model = ObjectFXModel().to(device, dtype)
    objectfx_model.train()

    if is_main:
        total, parts = objectfx_model.param_count()
        print(f"      Total : {total/1e6:.2f}M params", flush=True)
        for k, v in parts.items():
            print(f"        {k:<15s}: {v/1e6:.3f}M", flush=True)
        print(f"      SDA lambda : {objectfx_model.sda.suppression_strength.item():.2f} (learnable)", flush=True)

    model = DDP(
        objectfx_model,
        device_ids             = [rank],
        output_device          = rank,
        find_unused_parameters = False,
        broadcast_buffers      = False,
    )

   
    optimizer = torch.optim.AdamW(
        [p for p in pipe.transformer.parameters() if p.requires_grad]
        + list(model.parameters()),
        lr           = config["lr"],
        weight_decay = config["weight_decay"],
    )
    loss_fn = ObjectFXLoss(
        lambda_obj    = config["lambda_obj"],
        lambda_effect = config["lambda_effect"],
        lambda_bg     = config["lambda_bg"],
        lambda_field  = config["lambda_field"],
        lambda_bpf    = config["lambda_bpf"],
        use_bpf       = config["use_bpf"],
        bpf_every_n   = config["bpf_every"],
    ).to(device)

    
    if is_main:
        print(f"[4/5] Loading datasets...", flush=True)

    loader, sampler = build_dataloader(config, rank, world_size)
    save_dir        = config["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    
    global_step = 0
    ckpt_path   = find_latest_checkpoint(save_dir)
    if ckpt_path:
        dist.barrier()
        aux = torch.load(os.path.join(ckpt_path, "aux.pt"), map_location="cpu")
        raw = model.module if hasattr(model, "module") else model
        raw.load_state_dict(aux["model"])
        optimizer.load_state_dict(aux["optimizer"])
        global_step = aux["global_step"]
        dist.barrier()
        if is_main:
            print(f"      Resumed from step {global_step}", flush=True)

   
    if is_main:
        print(f"[5/5] Training started", flush=True)
        print(f"{'='*65}", flush=True)
        print(f"  max_steps  : {config['max_steps']:,}", flush=True)
        print(f"  log_every  : {config['log_every']} steps", flush=True)
        print(f"  save_every : {config['save_every']} steps", flush=True)
        print(f"  batch/GPU  : {config['batch_size']}", flush=True)
        print(f"  lr         : {config['lr']}", flush=True)
        print(f"  warmup output every 5 steps until first log_every.", flush=True)
        print(f"{'='*65}\n", flush=True)

    
    t_start      = time.time()
    recent_total = []
    epoch        = 0
    losses       = {"total": 0.0, "ral": 0.0, "fpl": 0.0, "bpf": 0.0}

    while global_step < config["max_steps"]:
        sampler.set_epoch(epoch)
        epoch += 1

        for batch in loader:
            if global_step >= config["max_steps"]:
                break

            try:
                losses = train_step(
                    batch        = batch,
                    pipe         = pipe,
                    model        = model.module,
                    loss_fn      = loss_fn,
                    optimizer    = optimizer,
                    device       = device,
                    dtype        = dtype,
                    global_step  = global_step,
                    bpf_every_n  = config["bpf_every"],
                    text_seq_len = 512,
                    grad_clip    = config["grad_clip"],
                )
            except Exception as e:
                import traceback
                print(f"[rank {rank}] ERROR at step {global_step}: {e}", flush=True)
                traceback.print_exc()
                if is_main:
                    save_checkpoint(pipe, model, optimizer, global_step, save_dir)
                dist.destroy_process_group()
                raise

            recent_total.append(losses["total"])
            if len(recent_total) > 100:
                recent_total.pop(0)

            if is_main and global_step < config["log_every"] and global_step % 5 == 0:
                elapsed   = time.time() - t_start
                sps       = (global_step + 1) / elapsed if elapsed > 0 else 0
                eta_first = (config["log_every"] - global_step - 1) / sps if sps > 0 else 0
                print(
                    f"  warmup {global_step:4d}/{config['log_every']}  "
                    f"loss={losses['total']:.4f}  "
                    f"sps={sps:.3f}  "
                    f"first_log_in~{eta_first/60:.1f}min",
                    flush=True,
                )

            if is_main and global_step % config["log_every"] == 0 and global_step > 0:
                elapsed   = time.time() - t_start
                sps       = (global_step + 1) / elapsed if elapsed > 0 else 0
                remaining = (config["max_steps"] - global_step - 1) / sps if sps > 0 else 0
                hrs       = int(remaining // 3600)
                mins      = int((remaining % 3600) // 60)
                mem0      = torch.cuda.memory_reserved(0) / 1024**3
                mem1      = torch.cuda.memory_reserved(1) / 1024**3 if torch.cuda.device_count() > 1 else 0
                avg       = sum(recent_total) / len(recent_total)
                lr_now    = optimizer.param_groups[0]["lr"]
                parts     = "  ".join(f"{k}={v:.4f}" for k, v in losses.items() if k != "total")
                print(
                    f"step {global_step:7d}/{config['max_steps']}  "
                    f"total={losses['total']:.4f}(avg={avg:.4f})  "
                    f"{parts}  "
                    f"lr={lr_now:.2e}  "
                    f"mem={mem0:.1f}|{mem1:.1f}GB  "
                    f"sps={sps:.3f}  "
                    f"eta={hrs}h{mins:02d}m",
                    flush=True,
                )

            if global_step % config["save_every"] == 0 and global_step > 0:
                dist.barrier()
                if is_main:
                    save_checkpoint(pipe, model, optimizer, global_step, save_dir)
                    save_visual_log(
                        global_step, pipe, model.module,
                        {p.split("/")[-3]: p for p in config["manifest_paths"]},
                        save_dir, device, dtype,
                    )
                dist.barrier()

            global_step += 1

    dist.barrier()
    if is_main:
        save_checkpoint(pipe, model, optimizer, global_step, save_dir)
        print(f"Training complete. {global_step:,} steps.", flush=True)

    dist.destroy_process_group()
