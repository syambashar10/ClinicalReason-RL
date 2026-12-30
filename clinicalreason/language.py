"""A causal language model over a closed referral vocabulary."""

import torch
from torch import nn

from .task import FIELDS, N

VOCAB = ("0", "1", "2", "missing", *FIELDS, "referral", "queue", "cite")


def prompt(x):
    tokens = x.new_empty(len(x), 2 * N + 2)
    tokens[:, 0] = VOCAB.index("referral")
    tokens[:, 1:-1:2] = torch.arange(4, 4 + N, device=x.device)
    tokens[:, 2:-1:2] = x
    tokens[:, -1] = VOCAB.index("queue")
    return tokens


class ReferralLM(nn.Module):
    """Enumerate all three valid queue tokens before scoring citations."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(VOCAB), 32)
        self.rnn = nn.GRU(32, 64, batch_first=True)
        self.readout = nn.Linear(64, len(VOCAB))
        self.value = nn.Linear(64, 1)

    def forward(self, x, pretrain=False):
        seq = prompt(x)
        states, h = self.rnn(self.embedding(seq))
        if pretrain:
            logits = self.readout(states[:, :-1])
            return (
                nn.functional.cross_entropy(logits.flatten(0, 1), seq[:, 1:].flatten())
                + 0 * self.value(h).sum()
            )
        queue = self.readout(h[0])[:, :3].log_softmax(-1)
        paths = torch.arange(3, device=x.device).repeat(len(x))
        suffix = torch.stack(
            [paths, torch.full_like(paths, VOCAB.index("cite"))], dim=1
        )
        _, final = self.rnn(self.embedding(suffix), h.repeat_interleave(3, dim=1))
        citation = self.readout(final[0])[:, 4 : 4 + N].log_softmax(-1)
        joint = queue.unsqueeze(-1) + citation.reshape(len(x), 3, N)
        return joint.flatten(1), self.value(h[0])
