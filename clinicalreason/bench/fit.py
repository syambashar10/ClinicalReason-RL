"""Run answer-constrained post-training arms from the same initialization."""

import argparse
import json
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.nn import functional as F

from ..policy import objective, relative
from .adapter import Adapter, dpo_loss, export

METHODS = (
    "base",
    "sft",
    "continued",
    "dpo",
    "ppo",
    "grpo",
    "grpo_no_kl",
    "grpo_uniform",
)


def optimize(acc, model, opt, loss):
    opt.zero_grad()
    acc.backward(loss)
    acc.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()


def update(acc, model, opt, cache, method, seed, steps, batch):
    u, z, y = [cache[k].to(acc.device) for k in ("u", "z", "label")]
    n = cache["n_train"]
    split = n // 2
    rng = torch.Generator(device=acc.device).manual_seed(
        seed + acc.process_index * 10000
    )
    action_rng = torch.Generator(device=acc.device).manual_seed(
        200000 + seed + acc.process_index * 10000
    )
    trace = []
    if method == "base":
        return trace
    for _ in range(steps):
        i = torch.randint(split, (batch,), device=acc.device, generator=rng)
        lp, v = model(u[i], z[i])
        loss = F.nll_loss(lp, y[i]) + 0 * v.sum()
        optimize(acc, model, opt, loss)
        trace.append(loss.item())
    if method == "sft":
        return trace
    with torch.no_grad():
        ref = acc.unwrap_model(model)(u[:n], z[:n])[0].detach()
    for _ in range(steps):
        i = torch.randint(split, n, (batch,), device=acc.device, generator=rng)
        if method == "grpo_uniform":
            pools = [torch.where(y[split:n] == k)[0] + split for k in range(4)]
            if batch % 4 or any(len(p) == 0 for p in pools):
                raise ValueError(
                    "balanced sampling needs all labels and a batch divisible by four"
                )
            i = torch.cat(
                [
                    pool[
                        torch.randint(
                            len(pool), (batch // 4,), device=acc.device, generator=rng
                        )
                    ]
                    for pool in pools
                ]
            )
        label = y[i]
        if method in ("ppo", "grpo", "grpo_no_kl", "grpo_uniform"):
            with torch.no_grad():
                old, baseline = acc.unwrap_model(model)(u[i], z[i])
                actions = torch.multinomial(
                    old.exp(), 8, replacement=True, generator=action_rng
                )
                reward = (actions == label[:, None]).float()
                adv = reward - baseline if method == "ppo" else relative(reward)
        for _ in range(2):
            lp, v = model(u[i], z[i])
            if method == "continued":
                loss = F.nll_loss(lp, label)
            elif method == "dpo":
                loss = dpo_loss(lp, ref[i], label)
            else:
                kl = 0 if method == "grpo_no_kl" else 0.04
                loss = objective(lp, old, ref[i], actions, adv, beta=kl)
                if method == "ppo":
                    loss = loss + 0.5 * (v - reward).square().mean()
            optimize(acc, model, opt, loss + 0 * v.sum())
            trace.append(loss.item())
    return trace


@torch.no_grad()
def score(net, cache, device):
    n = cache["n_train"]
    m = cache["n_test"]
    lp, _ = net(cache["u"][n:].to(device), cache["z"][n:].to(device))
    probs = lp.exp().cpu()
    if not torch.isfinite(probs).all():
        raise ValueError("non-finite scores")
    return [
        {
            "id": cache["ids"][i + n],
            "source": cache["source"][i + n],
            "gold": int(cache["label"][i + n]),
            "prob": probs[i].tolist(),
            "rotated": probs[i + m].roll(1).tolist(),
        }
        for i in range(m)
    ]


def run(args):
    torch.set_num_threads(1)
    cache = torch.load(args.cache, map_location="cpu", weights_only=True)
    acc = Accelerator(cpu=args.cpu)
    if acc.distributed_type.name == "DEEPSPEED":
        acc.state.deepspeed_plugin.deepspeed_config[
            "train_micro_batch_size_per_gpu"
        ] = args.batch
    if acc.distributed_type.name == "DEEPSPEED" and (
        args.method == "all" or len(args.seeds) > 1
    ):
        raise ValueError("Launch a single method and seed per DeepSpeed process group.")
    params = {k: v for k, v in cache.items() if isinstance(v, (int, str, float))}
    params.update(
        lr=args.lr,
        steps=args.steps,
        rank=args.rank,
        local_batch=args.batch,
        workers=acc.num_processes,
        torch=str(torch.__version__),
    )
    if acc.is_main_process and args.tracking:
        import mlflow

        mlflow.set_tracking_uri(args.tracking)
        mlflow.set_experiment(
            "clinicalreason-" + cache["model"] + ("-nf4" if cache["nf4"] else "-bf16")
        )
    for seed in args.seeds:
        for method in METHODS if args.method == "all" else (args.method,):
            set_seed(seed)
            net = Adapter(cache, args.rank)
            optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr)
            model, opt = acc.prepare(net, optimizer)
            losses = update(
                acc, model, opt, cache, method, seed, args.steps, args.batch
            )
            acc.wait_for_everyone()
            if acc.is_main_process:
                raw = acc.unwrap_model(model)
                rows = score(raw, cache, acc.device)
                out = args.out / str(seed) / method
                out.mkdir(exist_ok=True, parents=True)
                config = dict(params, method=method, seed=seed)
                (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
                (out / "predictions.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows)
                )
                (out / "loss.json").write_text(json.dumps(losses) + "\n")
                if method != "base":
                    export(raw, cache, out)
                accuracy = sum(
                    r["gold"] == r["prob"].index(max(r["prob"])) for r in rows
                ) / len(rows)
                print(seed, method, accuracy, flush=True)
                if args.tracking:
                    with mlflow.start_run(run_name=f"{seed}-{method}"):
                        mlflow.log_params(config)
                        mlflow.log_metric("accuracy", accuracy)
                        for source in ("medqa", "medmcqa"):
                            group = [r for r in rows if r["source"] == source]
                            mlflow.log_metric(
                                "accuracy_" + source,
                                sum(
                                    r["gold"] == r["prob"].index(max(r["prob"]))
                                    for r in group
                                )
                                / len(group),
                            )
                        mlflow.log_artifact(str(out / "loss.json"))
                        mlflow.log_artifact(str(out / "predictions.jsonl"))
            acc.wait_for_everyone()
            acc.free_memory()
    acc.end_training()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("runs/qwen.pt"))
    p.add_argument("--out", type=Path, default=Path("runs/qwen"))
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 43])
    p.add_argument("--method", choices=["all", *METHODS], default="all")
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--tracking", help="MLflow URI, e.g. sqlite:///runs/tracking.db")
    p.add_argument("--cpu", action="store_true")
    run(p.parse_args())
