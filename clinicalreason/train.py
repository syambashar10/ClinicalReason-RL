import argparse
import csv
import json
import os
from copy import deepcopy
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .policy import Policy, objective, relative
from .task import N, features, fit_reward, simulated_pairs, split, target, verify


def step(model, opt, loss):
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()


def wrap(model):
    return DistributedDataParallel(model) if dist.is_initialized() else model


def supervised(x, steps, corpus=None):
    if corpus is None:
        net = Policy().to(x.device)
    else:
        from .language import ReferralLM

        net = ReferralLM().to(x.device)
        lm = wrap(net)
        opt = torch.optim.AdamW(lm.parameters(), lr=0.005)
        for _ in range(100):
            idx = torch.randint(len(corpus), (64,), device=x.device)
            step(lm, opt, lm(corpus[idx], pretrain=True))
        del lm
    model = wrap(net)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    level, field = target(x)
    for _ in range(steps):
        i = torch.randint(len(x), (64,), device=x.device)
        lp, v = model(x[i])
        loss = torch.nn.functional.nll_loss(lp, level[i] * N + field[i])
        step(model, opt, loss + 0 * v.sum())
    return net


def continued_sft(base, x, steps):
    net = deepcopy(base)
    model = wrap(net)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0006)
    level, field = target(x)
    for _ in range(steps * 3):
        i = torch.randint(len(x), (48,), device=x.device)
        lp, v = model(x[i])
        step(
            model,
            opt,
            torch.nn.functional.nll_loss(lp, level[i] * N + field[i]) + 0 * v.sum(),
        )
    return net, []


def needs_history(x):
    now = x[:, 1::2]
    return target(x).values > now.masked_fill(now == 3, -1).max(1).values


def improve(base, x, method, weight, steps):
    net = deepcopy(base)
    model = wrap(net)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0006)
    history = []
    if method == "balanced":
        mask = needs_history(x)
        pools = [x[mask], x[~mask]]
    for iteration in range(steps):
        if method == "balanced":
            batch = torch.cat(
                [
                    pool[torch.randint(len(pool), (24,), device=x.device)]
                    for pool in pools
                ]
            )
        else:
            batch = x[torch.randint(len(x), (48,), device=x.device)]
        with torch.no_grad():
            ref, _ = base(batch)
            old, baseline = net(batch)
            actions = torch.multinomial(old.exp(), 8, replacement=True)
            f = features(batch, actions)
            if method == "route_only":
                reward = f[..., 0]
            elif method == "preference":
                reward = f @ weight
            else:
                reward = verify(batch, actions).float()
            adv = reward - baseline if method == "ppo" else relative(reward)
        for _ in range(3):
            lp, value = model(batch)
            loss = objective(lp, old, ref, actions, adv)
            if method == "ppo":
                loss = loss + 0.5 * (value - reward).square().mean()
            else:
                loss = loss + 0 * value.sum()
            step(model, opt, loss)
        history.append([iteration, reward.mean().item(), adv.abs().mean().item()])
    return net, history


@torch.no_grad()
def evaluate(net, x):
    lp, _ = net(x)
    action = lp.argmax(1, keepdim=True)
    route, cited, under, blank = features(x, action).squeeze(1).unbind(1)
    joint = route * cited
    valid = verify(x, torch.arange(N * 3, device=x.device).expand(len(x), -1))
    metrics = {
        "joint": joint,
        "route": route,
        "supported": cited,
        "under": under,
        "blank": blank,
        "valid_mass": (lp.exp() * valid).sum(1),
    }
    for k in range(3):
        metrics[f"joint_{k}"] = joint[target(x).values == k]
    rise = needs_history(x)
    metrics["rise"] = joint[rise]
    metrics["other"] = joint[~rise]
    return {
        name: round(v.mean().item(), 6) for name, v in metrics.items()
    }, action.flatten().tolist()


def run(args):
    rank = int(os.getenv("RANK", "0"))
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(int(os.getenv("LOCAL_RANK", "0")))
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    torch.set_num_threads(1)
    out = Path(args.out)
    if not rank:
        out.mkdir(exist_ok=True, parents=True)
    demos, rollouts, test = split()
    torch.manual_seed(600)
    if args.preferences:
        from .review import load_pairs

        delta, y = load_pairs(args.preferences)
    else:
        delta, y = simulated_pairs(rollouts, 8)
    weight = fit_reward(delta, y).to(device)
    demos, rollouts, test = [x.to(device) for x in (demos, rollouts, test)]
    if not rank:
        config = dict(
            vars(args),
            torch=str(torch.__version__),
            world_size=int(os.getenv("WORLD_SIZE", "1")),
            weights=weight.tolist(),
            pairs=y.numel(),
        )
        (out / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    for seed in args.seeds:
        torch.manual_seed(seed + rank * 10000)
        base = supervised(demos, args.sft, rollouts if args.language else None)
        rows = []
        for method in (
            "sft",
            "continued",
            "ppo",
            "grpo",
            "route_only",
            "preference",
            "balanced",
        ):
            torch.manual_seed(seed + rank * 10000 + 1000)
            if method == "sft":
                net, hist = base, []
            elif method == "continued":
                net, hist = continued_sft(base, demos, args.steps)
            else:
                net, hist = improve(base, rollouts, method, weight, args.steps)
            if not rank:
                metrics, actions = evaluate(net, test)
                print(seed, method, metrics["joint"], metrics["route"], flush=True)
                rows.append(dict(seed=seed, method=method, **metrics))
                if args.save:
                    torch.save(net.state_dict(), out / f"{seed}-{method}.pt")
                with (out / f"{seed}-{method}.csv").open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["iteration", "mean_reward", "mean_abs_advantage"])
                    writer.writerows(hist)
                (out / f"{seed}-{method}.json").write_text(json.dumps(actions) + "\n")
        if not rank:
            with (out / f"scores-{seed}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 43, 67, 91])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--sft", type=int, default=35)
    parser.add_argument("--out", default="runs/main")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--language", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--preferences")
    run(parser.parse_args())
