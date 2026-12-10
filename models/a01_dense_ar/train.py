"""Train one a01_dense_ar run. Locally:

uv run python -m models.a01_dense_ar.train --preset dev --max-steps 200

Reuse --run-name to resume an unfinished run from its latest.pt.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from dotenv import load_dotenv
from torch import Tensor, nn
from torch.nn import functional as F

from language.common.config import add_config_flags, config_overrides, with_overrides
from language.common.data import Dataset, TokenArray, load_data, sample_windows
from language.common.training import (
    append_metrics,
    build_optimizer,
    build_scheduler,
    get_rng_state,
    pick_device,
    save_atomic,
    set_rng_state,
    start_wandb,
    truncate_metrics,
)
from models.a01_dense_ar.config import Config, load_config
from models.a01_dense_ar.model import DenseOscillatorLM, perturbation_growth

PROMPTS = {"tinyshakespeare": "ROMEO:\n", "tinystories": "Once upon a time"}


def take(ids: Tensor | TokenArray, index: Tensor) -> Tensor:
    return ids[index] if isinstance(ids, TokenArray) else ids[index.to(ids.device)]


def sequence_loss(logits: Tensor, targets: Tensor, burn_in: int) -> Tensor:
    return F.cross_entropy(
        logits[:, burn_in:].flatten(0, 1).float(), targets[:, burn_in:].flatten()
    )


@torch.no_grad()
def evaluate(
    model: DenseOscillatorLM,
    ids: Tensor | TokenArray,
    config: Config,
    steps_per_token: int | None = None,
) -> float:
    generator = torch.Generator().manual_seed(1234)  # same windows every eval
    total = 0.0
    for _ in range(config.eval_batches):
        x, y = sample_windows(ids, config.batch_size, config.seq_len, generator)
        logits, _ = model(x, steps_per_token=steps_per_token)
        total += sequence_loss(logits, y, config.burn_in).item()
    return total / config.eval_batches


@torch.no_grad()
def memory_metrics(
    model: DenseOscillatorLM,
    ids: Tensor | TokenArray,
    vocab_size: int,
    n_targets: int = 1024,
    warm: int = 64,
    short: int = 16,
    long: int = 64,
    seed: int = 4321,
) -> dict[str, float]:
    """Does context beyond `short` tokens help, and does a token `long` back matter?

    Each target first gets `warm` tokens of unrelated text so its phases start in a
    typical state; targets, warm-up text and start phases are identical every eval.
    """
    g = torch.Generator().manual_seed(seed)
    targets = torch.randint(long, len(ids), (n_targets,), generator=g)
    warm_starts = torch.randint(0, len(ids) - warm, (n_targets,), generator=g)
    replacement = torch.randint(0, vocab_size, (n_targets,), generator=g)
    n = model.config.n_oscillators
    init = (torch.rand(n_targets, n, generator=g) * 2 * math.pi).to(model.omega.device)

    def windows(starts: Tensor, length: int) -> Tensor:
        return take(ids, starts.unsqueeze(1) + torch.arange(length))

    _, warm_theta = model(windows(warm_starts, warm), init)

    def final_logprobs(context: Tensor) -> Tensor:
        logits, _ = model(context, warm_theta)
        return F.log_softmax(logits[:, -1].float(), dim=-1)

    y = take(ids, targets).unsqueeze(1)
    short_lp = final_logprobs(windows(targets - short, short))
    long_context = windows(targets - long, long)
    long_lp = final_logprobs(long_context)
    edited = long_context.clone()
    edited[:, 0] = replacement.to(edited.device)  # the token exactly `long` back
    edited_lp = final_logprobs(edited)

    short_loss = -short_lp.gather(1, y).mean().item()
    long_loss = -long_lp.gather(1, y).mean().item()
    far_kl = (long_lp.exp() * (long_lp - edited_lp)).sum(dim=-1).mean().item()
    return {
        f"loss_ctx{short}": short_loss,
        f"loss_ctx{long}": long_loss,
        "context_gain": short_loss - long_loss,  # > 0: tokens beyond `short` help
        "far_influence_kl": far_kl,  # > 0: a token `long` back still matters
    }


def sample_text(
    model: DenseOscillatorLM,
    data: Dataset,
    config: Config,
    device: torch.device,
    length: int = 300,
) -> str:
    # Prefill burn_in real tokens first, so generation starts from a warmed-up state.
    text = PROMPTS[config.dataset]
    warmup = take(data.val, torch.arange(config.burn_in))
    start = torch.tensor(data.tokenizer.encode(text), dtype=torch.long, device=device)
    prompt = torch.cat([warmup.to(device), start]).unsqueeze(0)
    generated = model.generate(prompt, length)
    return text + data.tokenizer.decode(generated[0].tolist())


def new_interval() -> dict[str, float]:
    keys = ("loss", "grad_norm", "grad_norm_max", "steps")
    return {k: 0.0 for k in (*keys, "grad_norm_dynamics", "grad_norm_readout")}


def train(config: Config, args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    data = load_data(config, Path(args.data_dir), device)
    vocab_size = data.tokenizer.vocab_size

    model = DenseOscillatorLM(config, vocab_size).to(device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    groups = {
        "dynamics": [p for p in model.dynamics_parameters() if p.requires_grad],
        "readout": list(model.readout.parameters()),
    }
    trainable = [p for group in groups.values() for p in group]
    generator = torch.Generator().manual_seed(args.seed)

    bigram_bpc = data.bits_per_char(data.bigram_nats)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"device={device} params={n_params:,} vocab={vocab_size} "
        f"bigram={bigram_bpc:.3f} bits/char",
        flush=True,
    )

    run_dir = Path(args.runs_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(config.model_dump_json(indent=2))
    latest_path = run_dir / "latest.pt"
    metrics_path = run_dir / "metrics.jsonl"

    start_step, elapsed, best_val = 0, 0.0, math.inf
    if latest_path.exists():
        state = torch.load(latest_path, map_location="cpu", weights_only=False)
        if state["config"] != config.model_dump():
            raise ValueError(f"{latest_path} was saved with a different config.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        generator.set_state(state["generator"])
        set_rng_state(state["rng"], device)
        start_step, elapsed, best_val = (
            state["step"],
            state["elapsed"],
            state["best_val"],
        )
        truncate_metrics(metrics_path, start_step)
        print(f"resumed {args.run_name} from step {start_step}", flush=True)
    else:
        metrics_path.unlink(missing_ok=True)

    wandb_run = start_wandb(
        config,
        run_dir,
        args.wandb_project,
        args.wandb_group,
        {"arch": "a01_dense_ar", "preset": args.preset, "seed": args.seed},
    )

    last_step = config.stop_after or config.max_steps
    start = time.time() - elapsed
    interval = new_interval()
    for step in range(start_step + 1, last_step + 1):
        x, y = sample_windows(data.train, config.batch_size, config.seq_len, generator)
        logits, _ = model(x)
        loss = sequence_loss(logits, y, config.burn_in)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Pre-clip norms per group, for logging and for the clip itself.
        norms = {
            name: nn.utils.get_total_norm([p.grad for p in group if p.grad is not None])
            for name, group in groups.items()
            if group
        }
        if config.separate_clip:
            for name, norm in norms.items():
                nn.utils.clip_grads_with_norm_(groups[name], config.grad_clip, norm)
            grad_norm = torch.stack(list(norms.values())).norm()
        else:
            grad_norm = nn.utils.clip_grad_norm_(trainable, config.grad_clip)
        if not (loss.isfinite() and grad_norm.isfinite()):
            raise RuntimeError(f"Non-finite loss or gradient at step {step}.")
        optimizer.step()
        scheduler.step()
        interval["loss"] += loss.item()
        interval["grad_norm"] += grad_norm.item()
        interval["grad_norm_max"] = max(interval["grad_norm_max"], grad_norm.item())
        for name, norm in norms.items():
            interval[f"grad_norm_{name}"] += norm.item()
        interval["steps"] += 1

        if step % config.eval_every != 0 and step != last_step:
            continue

        model.eval()
        val_loss = evaluate(model, data.val, config)
        record = {
            "step": step,
            "train_loss": interval["loss"] / interval["steps"],
            "grad_norm": interval["grad_norm"] / interval["steps"],
            "grad_norm_max": interval["grad_norm_max"],
            "grad_norm_dynamics": interval["grad_norm_dynamics"] / interval["steps"],
            "grad_norm_readout": interval["grad_norm_readout"] / interval["steps"],
            "val_loss": val_loss,
            "val_bits_per_char": data.bits_per_char(val_loss),
            "bigram_bits_per_char": bigram_bpc,
            "perturbation_growth": perturbation_growth(model, x),
            **memory_metrics(model, data.val, vocab_size),
            "seconds": time.time() - start,
        }
        model.train()
        interval = new_interval()
        if val_loss < best_val:
            best_val = val_loss
            best = {
                "model": model.state_dict(),
                "config": config.model_dump(),
                "tokenizer": data.tokenizer.state(),
            }
            save_atomic(best, run_dir / "best.pt")
        print(json.dumps(record), flush=True)
        append_metrics(metrics_path, record)
        if wandb_run is not None:
            wandb_run.log({k: v for k, v in record.items() if k != "step"}, step=step)
        state = {
            "step": step,
            "elapsed": time.time() - start,
            "best_val": best_val,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "generator": generator.get_state(),
            "rng": get_rng_state(device),
            "config": config.model_dump(),
        }
        save_atomic(state, latest_path)

    # Final checks: is the loss an Euler artefact (10x finer steps), and a sample.
    model.eval()
    val_loss = evaluate(model, data.val, config)
    fine_loss = evaluate(model, data.val, config, config.steps_per_token * 10)
    summary = {
        "final_val_bits_per_char": data.bits_per_char(val_loss),
        "final_val_bits_per_char_10x_steps": data.bits_per_char(fine_loss),
        "best_val_bits_per_char": data.bits_per_char(best_val),
        "bigram_bits_per_char": bigram_bpc,
        "sample": sample_text(model, data, config, device),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if wandb_run is not None:
        wandb_run.summary.update(summary)
        wandb_run.finish()


def parse_args() -> tuple[Config, argparse.Namespace]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("dev", "base"), default="dev")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument(
        "--run-name", default=None, help="Reuse this name to resume an unfinished run."
    )
    add_config_flags(parser, Config)
    args = parser.parse_args()
    args.run_name = args.run_name or (
        f"a01-{args.preset}-{time.strftime('%Y%m%d-%H%M%S')}"
    )
    config = with_overrides(load_config(args.preset), config_overrides(args, Config))
    return config, args


if __name__ == "__main__":
    load_dotenv()
    train(*parse_args())
