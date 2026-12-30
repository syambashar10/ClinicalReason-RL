"""A fictional referral queue. All records are generated from a finite grammar."""

import itertools

import torch

FIELDS = ("A_old", "A_now", "B_old", "B_now", "C_old", "C_now")
# Codes 0..2 are priority levels. Code 3 means the field is blank.
BLANK = 3
N = len(FIELDS)
ACTIONS = 3 * N


def split():
    rows = torch.tensor(list(itertools.product(range(4), repeat=N)))
    rows = rows[(rows[:, 1::2] != BLANK).any(1)]
    rows = rows[torch.randperm(len(rows), generator=torch.Generator().manual_seed(314))]
    return rows[:512], rows[512:3008], rows[3008:]


def priorities(x):
    old, now = x[:, ::2], x[:, 1::2]
    # A rise earns one extra point. Missing history never triggers a rise.
    levels = (now + (now > old).long()).clamp_max(2)
    scores = torch.full_like(x, -1)
    scores[:, 1::2] = levels.masked_fill(now == BLANK, -1)
    return scores


def target(x):
    return priorities(x).max(1)


def features(x, actions):
    """Compare each proposed (queue, citation) with the record."""
    route = actions // N
    cited = priorities(x).gather(1, actions % N)
    level = target(x).values[:, None]
    return torch.stack(
        [
            route == level,
            cited == route,
            route < level,
            x.gather(1, actions % N) == BLANK,
        ],
        -1,
    ).float()


def verify(x, actions):
    f = features(x, actions)
    return (f[..., 0] * f[..., 1]).bool()


def simulated_pairs(x, count):
    a = torch.randint(ACTIONS, (len(x), count, 2))
    left, right = features(x, a.flatten(1)).view(len(x), count, 2, 4).unbind(2)
    delta = left - right
    scores = delta @ torch.tensor([1.5, 1.0, -1.0, -0.6])
    return delta, torch.bernoulli(scores.sigmoid())


def fit_reward(delta, preferences):
    """Bradley-Terry model, with a weak ridge penalty for separable data."""
    weight = torch.zeros(4, requires_grad=True)
    opt = torch.optim.LBFGS([weight], max_iter=40, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(
                delta @ weight, preferences
            )
            + 0.001 * weight.square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    return weight.detach()
