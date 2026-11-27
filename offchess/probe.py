"""Measure synthetic ChessNet optimizer steps, not game-data training throughput."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as functional

from .encoding import META_DIM, N_ACTIONS
from .model import ChessNet


def _model_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        settings = json.load(stream)
    if isinstance(settings, dict):
        settings = settings.get("model_config", settings.get("model", settings))
    if not isinstance(settings, dict):
        raise ValueError("expected a JSON object with ChessNet settings")
    config = {key: settings[key] for key in ("d", "layers", "heads", "dropout") if key in settings}
    if settings and not config:
        raise ValueError("no ChessNet settings found; expected d, layers, heads or dropout")
    return config


def _process_peak_rss_bytes():
    if sys.platform not in ("linux", "darwin"):
        return None
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak * 1024 if sys.platform == "linux" else peak


def _probe(args):
    if args.batch_size < 1 or args.steps < 1 or args.warmup < 0:
        raise ValueError("--batch-size and --steps must be positive; --warmup must be nonnegative")
    if args.threads is not None:
        if args.threads < 1:
            raise ValueError("--threads must be positive")
        torch.set_num_threads(args.threads)

    device = torch.device(args.device)
    cuda_available = torch.cuda.is_available()
    gpu = None
    if device.type == "cuda":
        if not cuda_available:
            raise ValueError(f"{device} requested but CUDA is unavailable; use --device cpu for a CPU probe")
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {index} does not exist among the visible devices")
        torch.cuda.set_device(index)
        device = torch.device("cuda", index)
        gpu = torch.cuda.get_device_properties(device)
    elif device.type != "cpu":
        raise ValueError("--device must be cpu, cuda, or cuda:<index>")
    bf16_supported = torch.cuda.is_bf16_supported() if gpu is not None else False
    if args.precision == "bf16" and not bf16_supported:
        raise ValueError("BF16 requested without a BF16-capable CUDA device; use --precision fp32")
    use_bf16 = bf16_supported and args.precision != "fp32"

    config = _model_config(args.config)
    torch.manual_seed(0)
    model = ChessNet(**config).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    size = args.batch_size
    squares = torch.randint(13, (size, 64), device=device)
    metadata = torch.rand((size, META_DIM), device=device)
    offsets = torch.randint(N_ACTIONS, (size, 1), device=device)
    candidates = (offsets + torch.arange(32, device=device)) % N_ACTIONS
    chosen_slots = torch.randint(candidates.size(1), (size,), device=device)
    outcomes = torch.randint(3, (size,), device=device)
    values = outcomes.float() - 1
    remaining = torch.randint(1, 161, (size,), device=device).float().log1p()
    replies = torch.randint(N_ACTIONS, (size,), device=device)
    material = torch.randn((size, 3), device=device)

    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            output = model(squares, metadata)
            loss = (
                functional.cross_entropy(output["logits"].gather(1, candidates).float(), chosen_slots)
                + functional.cross_entropy(output["wdl"].float(), outcomes)
                + functional.mse_loss(output["value"].float(), values)
                + functional.mse_loss(output["remaining"].float(), remaining)
                + functional.cross_entropy(output["reply"].float(), replies)
                + functional.mse_loss(output["material"].float(), material)
            )
        loss.backward()
        optimizer.step()
        return loss.detach()

    for _ in range(args.warmup):
        step()
    if gpu is not None:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(args.steps):
        last_loss = step()
    if gpu is not None:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    loss_value = last_loss.item()
    if not math.isfinite(loss_value):
        raise RuntimeError("non-finite synthetic loss; no throughput result")
    positions = size * args.steps
    return {
        "synthetic": True,
        "workload": "Fixed device-resident synthetic tensors, six heads, backward and AdamW; not real training.",
        "device": str(device),
        "torch_version": str(torch.__version__),
        "cuda_build_version": torch.version.cuda,
        "cuda_available": cuda_available,
        "gpu_model": gpu.name if gpu is not None else None,
        "gpu_total_memory_bytes": gpu.total_memory if gpu is not None else None,
        "compute_capability": f"{gpu.major}.{gpu.minor}" if gpu is not None else None,
        "cuda_bf16_supported": bf16_supported if gpu is not None else None,
        "precision": "bf16-autocast" if use_bf16 else "fp32",
        "model_config": config,
        "threads": torch.get_num_threads(),
        "batch_size": size,
        "warmup_steps": args.warmup,
        "timed_steps": args.steps,
        "positions": positions,
        "elapsed_seconds": elapsed,
        "positions_per_second": positions / elapsed,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if gpu is not None else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if gpu is not None else None,
        "process_lifetime_peak_rss_bytes": _process_peak_rss_bytes(),
        "last_synthetic_loss": loss_value,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pro6000.json"), help="Local model architecture JSON")
    parser.add_argument("--device", default="cuda", help="cpu, cuda, or cuda:<index>; never falls back")
    parser.add_argument("--batch-size", type=int, default=8, help="Fixed batch size; no capacity search")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--threads", type=int, help="PyTorch intra-op threads")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto",
                        help="auto uses BF16 autocast on supported CUDA devices, FP32 elsewhere")
    args = parser.parse_args(argv)
    try:
        report = _probe(args)
    except (MemoryError, OSError, RuntimeError, TypeError, ValueError) as exc:
        message = str(exc)
        if (isinstance(exc, (MemoryError, torch.cuda.OutOfMemoryError))
                or "out of memory" in message.lower() or "can't allocate memory" in message.lower()):
            message = (f"OOM on {args.device} at --batch-size {args.batch_size}. Reduce --batch-size, "
                       f"free device memory, or use a smaller model config. No fallback was tested. {message}")
        parser.exit(1, f"{parser.prog}: {message}\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
