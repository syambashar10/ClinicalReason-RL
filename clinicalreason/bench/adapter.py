"""Rank-r updates to the last decoder block's MLP down projection."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Adapter(nn.Module):
    def __init__(self, cache, rank=8):
        super().__init__()
        self.a = nn.Linear(cache["u"].shape[1], rank, bias=False)
        self.b = nn.Linear(rank, cache["z"].shape[1], bias=False)
        nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.b.weight)
        self.value = nn.Linear(cache["z"].shape[1], 1)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)
        self.eps = cache["eps"]
        self.register_buffer("norm", cache["norm"].float())
        self.register_buffer("head", cache["head"].float())

    def forward(self, u, z):
        updated = z.float() + 2 * self.b(self.a(u.float()))
        h = updated * torch.rsqrt(updated.square().mean(-1, keepdim=True) + self.eps)
        logits = F.linear(h * self.norm, self.head)
        return logits.log_softmax(-1), self.value(h.detach())


def export(net, cache, folder):
    from peft import LoraConfig
    from safetensors.torch import save_file

    from .data import MODELS

    repo, rev = MODELS[cache["model"]]
    layer = cache["layer"]
    rank = net.a.out_features
    config = LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        target_modules=["down_proj"],
        layers_to_transform=[layer],
        task_type="CAUSAL_LM",
        base_model_name_or_path=repo,
        revision=rev,
        inference_mode=True,
    )
    config.save_pretrained(folder)
    prefix = f"base_model.model.model.layers.{layer}.mlp.down_proj."
    save_file(
        {
            prefix + "lora_A.weight": net.a.weight.detach().float().cpu().contiguous(),
            prefix + "lora_B.weight": net.b.weight.detach().float().cpu().contiguous(),
        },
        str(folder / "adapter_model.safetensors"),
        metadata={"format": "pt"},
    )


def dpo_loss(lp, ref, y, beta=0.2):
    # Hard negatives are fixed before the first policy update.
    wrong = ref.scatter(1, y[:, None], -torch.inf).argmax(1, keepdim=True)
    delta = lp - ref
    margin = delta.gather(1, y[:, None]) - delta.gather(1, wrong)
    return -F.logsigmoid(beta * margin).mean()
