import torch
from torch import nn

from .task import N


class Policy(nn.Module):
    """Shared field encoder with a joint queue/citation distribution."""

    def __init__(self):
        super().__init__()
        self.code = nn.Embedding(4, 32)
        self.field = nn.Parameter(torch.randn(N, 32) * 0.2)
        self.encoder = nn.TransformerEncoderLayer(
            32, 4, 64, dropout=0, batch_first=True
        )
        self.head = nn.Linear(32, 3)
        self.value = nn.Linear(32, 1)

    def forward(self, x):
        h = self.encoder(self.code(x) + self.field)
        logits = self.head(h).transpose(1, 2).flatten(1)
        return logits.log_softmax(-1), self.value(h.mean(1))


def relative(reward):
    centered = reward - reward.mean(1, keepdim=True)
    return centered / reward.std(1, correction=0, keepdim=True).clamp_min(1e-6)


def objective(logp, old, ref, actions, adv, clip=0.2, beta=0.04):
    ratio = (logp - old).gather(1, actions).exp()
    gain = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    kl = (logp.exp() * (logp - ref)).sum(1)
    return -gain.mean() + beta * kl.mean()
