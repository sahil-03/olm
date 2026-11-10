import argparse
import json
import math
import time
from pathlib import Path

import torch
from dotenv import load_dotenv
from torch import Tensor, nn
from torch.nn import functional as F

from language.autoregressive.config import Config, load_config
from language.autoregressive.diagnostics import memory_metrics, perturbation_growth
from language.autoregressive.model import OscillatorLM
from language.common.config import add_config_flags, config_overrides, with_overrides
from language.common.data import Dataset, load_dataset, sample_windows
from language.common.training import (
    append_metrics,
    bigram_nats,
    build_optimizer,
    build_scheduler,
    get_rng_state,
    pick_device,
    save_atomic,
    set_rng_state,
    start_wandb,
    truncate_metrics,
)


def sequence_loss(logits: Tensor, targets: Tensor, burn_in: int) -> Tensor:
    return F.cross_entropy(
        logits[:, burn_in:].flatten(0, 1), targets[:, burn_in:].flatten()
    )


@torch.no_grad()
def evaluate(
    model: OscillatorLM,
    ids: Tensor,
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


def sample_text(
    model: OscillatorLM, data: Dataset, config: Config, device: torch.device
) -> str:
    # Prefill at least burn_in real tokens, so generation starts from a warmed-up state.
    text = "\n\nROMEO:\n"
    warmup = data.val[: config.burn_in]
    start = torch.tensor(data.tokenizer.encode(text), dtype=torch.long, device=device)
    prompt = torch.cat([warmup, start]).unsqueeze(0)
    generated = model.generate(prompt, 500)
    return text + data.tokenizer.decode(generated[0].tolist())


def train(config: Config, args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    data = load_dataset(args.data, device)
    if args.overfit_one_batch:
        config = config.model_copy(update={"decay_per_step": 0.0})

    vocab_size = data.tokenizer.vocab_size
    model = OscillatorLM(config, vocab_size).to(device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    trainable = [p for p in model.parameters() if p.requires_grad]
    generator = torch.Generator().manual_seed(args.seed)

    bigram = bigram_nats(data.train, data.val, vocab_size)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} params={n_params:,} bigram={bigram:.3f} nats/token")

    run_name = args.run_name or f"{args.preset}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = args.runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(config.model_dump_json(indent=2))
    latest_path = run_dir / "latest.pt"
    metrics_path = run_dir / "metrics.jsonl"

    start_step = 0
    elapsed = 0.0
    best_val = math.inf
    if latest_path.exists() and not args.overfit_one_batch:
        state = torch.load(latest_path, map_location="cpu")
        if state["config"] != config.model_dump():
            raise ValueError(f"{latest_path} was saved with a different config.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        generator.set_state(state["generator"])
        set_rng_state(state["rng"], device)
        start_step = state["step"]
        elapsed = state["elapsed"]
        best_val = state["best_val"]
        truncate_metrics(metrics_path, start_step)
        print(f"resumed {run_name} from step {start_step}", flush=True)

    wandb_run = start_wandb(
        config,
        run_dir,
        args.wandb_project,
        args.wandb_group,
        {
            "preset": args.preset,
            "seed": args.seed,
            "device": str(device),
            "overfit_one_batch": args.overfit_one_batch,
        },
    )

    # Overfit mode fixes the batch and start phases, so it tests only gradient flow.
    fixed_batch = None
    fixed_theta = None
    if args.overfit_one_batch:
        fixed_batch = sample_windows(
            data.train, config.batch_size, config.seq_len, generator
        )
        fixed_theta = model.initial_phases(config.batch_size)

    if not start_step:
        metrics_path.unlink(missing_ok=True)
    start = time.time() - elapsed
    interval_loss = 0.0
    interval_grad_norm = 0.0
    interval_grad_norm_max = 0.0
    interval_steps = 0
    for step in range(start_step + 1, config.max_steps + 1):
        if fixed_batch is not None:
            x, y = fixed_batch
        else:
            x, y = sample_windows(
                data.train, config.batch_size, config.seq_len, generator
            )
        logits, _ = model(x, fixed_theta)
        loss = sequence_loss(logits, y, config.burn_in)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(trainable, config.grad_clip)
        if not (loss.isfinite() and grad_norm.isfinite()):
            raise RuntimeError(f"Non-finite loss or gradient at step {step}.")
        optimizer.step()
        scheduler.step()
        interval_loss += loss.item()
        interval_grad_norm += grad_norm.item()
        interval_grad_norm_max = max(interval_grad_norm_max, grad_norm.item())
        interval_steps += 1

        if step % config.eval_every != 0 and step != config.max_steps:
            continue

        record = {
            "step": step,
            "train_loss": interval_loss / interval_steps,
            "grad_norm": interval_grad_norm / interval_steps,
            "grad_norm_max": interval_grad_norm_max,
            "bigram": bigram,
            "seconds": time.time() - start,
        }
        interval_loss = 0.0
        interval_grad_norm = 0.0
        interval_grad_norm_max = 0.0
        interval_steps = 0
        if not args.overfit_one_batch:
            model.eval()
            val_loss = evaluate(model, data.val, config)
            record["val_loss"] = val_loss
            record["val_bits_per_char"] = data.bits_per_char(val_loss)
            record["perturbation_growth"] = perturbation_growth(model, x)
            record.update(memory_metrics(model, data.val))
            model.train()
            if val_loss < best_val:
                best_val = val_loss
                checkpoint = {
                    "model": model.state_dict(),
                    "config": config.model_dump(),
                    "tokenizer": data.tokenizer.state(),
                }
                save_atomic(checkpoint, run_dir / "best.pt")
        print(json.dumps(record), flush=True)
        append_metrics(metrics_path, record)
        if wandb_run is not None:
            metrics = {k: v for k, v in record.items() if k != "step"}
            wandb_run.log(metrics, step=step)
        if not args.overfit_one_batch:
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

    if not args.overfit_one_batch:
        model.eval()
        val_loss = evaluate(model, data.val, config)
        fine_steps = config.steps_per_token * 10
        fine_val_loss = evaluate(model, data.val, config, steps_per_token=fine_steps)
        print(
            f"final val: S={val_loss:.3f} 10xS={fine_val_loss:.3f} "
            f"best={best_val:.3f} bigram={bigram:.3f}"
        )
        sample = sample_text(model, data, config, device)
        print(sample)
        if wandb_run is not None:
            wandb_run.summary.update(
                {
                    "final_val_loss": val_loss,
                    "final_val_loss_10x_steps": fine_val_loss,
                    "best_val_loss": best_val,
                    "sample": sample,
                }
            )

    if wandb_run is not None:
        wandb_run.finish()


def parse_args() -> tuple[Config, argparse.Namespace]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("dev", "baseline", "full"), default="dev")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data", type=Path, default=Path("data/tinyshakespeare.txt"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overfit-one-batch", action="store_true")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument(
        "--run-name", default=None, help="Reuse this name to resume an unfinished run."
    )
    add_config_flags(parser, Config)

    args = parser.parse_args()
    config = with_overrides(load_config(args.preset), config_overrides(args, Config))
    return config, args


def main() -> None:
    load_dotenv()
    config, args = parse_args()
    train(config, args)


if __name__ == "__main__":
    main()
