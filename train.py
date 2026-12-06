import os
import torch
import torch.multiprocessing as mp
import argparse
import yaml

from objectfx.training.trainer import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    config = {
        "flux_path":      cfg["model"]["flux_path"],
        "lora_rank":      int(cfg["model"].get("lora_rank",   16)),
        "lora_alpha":     int(cfg["model"].get("lora_alpha",  16)),
        "manifest_paths": cfg["data"]["manifest_paths"],
        "size":           int(cfg["data"].get("size",        512)),
        "batch_size":     int(cfg["data"].get("batch_size",    1)),
        "num_workers":    int(cfg["data"].get("num_workers",   2)),
        "max_steps":      int(cfg["training"].get("max_steps",  200000)),
        "lr":             float(cfg["training"].get("lr",        1e-4)),
        "weight_decay":   float(cfg["training"].get("weight_decay", 0.01)),
        "grad_clip":      float(cfg["training"].get("grad_clip",    1.0)),
        "bpf_every":      int(cfg["training"].get("bpf_every",      5)),
        "log_every":      int(cfg["training"].get("log_every",     100)),
        "save_every":     int(cfg["training"].get("save_every",    5000)),
        "lambda_obj":     float(cfg["loss"].get("lambda_obj",    2.0)),
        "lambda_effect":  float(cfg["loss"].get("lambda_effect", 1.5)),
        "lambda_bg":      float(cfg["loss"].get("lambda_bg",     0.1)),
        "lambda_field":   float(cfg["loss"].get("lambda_field",  1.0)),
        "lambda_bpf":     float(cfg["loss"].get("lambda_bpf",    0.2)),
        "use_bpf":        bool(cfg["loss"].get("use_bpf",       True)),
        "save_dir":       cfg["output"]["save_dir"],
    }

    world_size = torch.cuda.device_count()
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"

    mp.spawn(train, args=(config, world_size), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
