import pytest
import torch

from clinicalreason.policy import Policy, objective, relative
from clinicalreason.review import load_pairs
from clinicalreason.task import fit_reward, simulated_pairs, split, target, verify
from clinicalreason.train import evaluate, improve, needs_history, supervised

torch.set_num_threads(1)


def test_partition():
    parts = split()
    assert list(map(len, parts)) == [512, 2496, 1024]
    assert len(set(map(tuple, torch.cat(parts).tolist()))) == 4032
    assert needs_history(parts[2]).sum() == 103


def test_verifier_exhaustive():
    x = torch.cat(split())
    accepted = verify(x, torch.arange(18).expand(len(x), -1))
    for record, mask in zip(x.tolist(), accepted.tolist()):
        scores = {}
        for j in (1, 3, 5):
            if record[j] != 3:
                scores[j] = 2 if record[j] == 1 and record[j - 1] == 0 else record[j]
        best = max(scores.values())
        expected = {best * 6 + j for j, v in scores.items() if v == best}
        assert {i for i, v in enumerate(mask) if v} == expected
    y, i = target(x)
    assert verify(x, (6 * y + i)[:, None]).all()


def test_history_changes_answer():
    x = torch.tensor([[0, 1, 3, 1, 1, 3], [2, 1, 3, 1, 1, 3]])
    assert target(x).values.tolist() == [2, 1]
    assert verify(x, torch.tensor([[13, 15, 12], [7, 9, 6]])).tolist() == [
        [True, False, False],
        [True, True, False],
    ]


def test_zero_variance():
    assert relative(torch.ones(4, 8)).equal(torch.zeros(4, 8))


@pytest.mark.parametrize("adv,expected", [(1.0, -1.2), (-1.0, 1.6)])
def test_clip_direction(adv, expected):
    lp = torch.tensor([[0.8, 0.2]]).log()
    old = torch.tensor([[0.5, 0.5]]).log()
    loss = objective(lp, old, lp, torch.tensor([[0]]), torch.tensor([[adv]]))
    assert loss.item() == pytest.approx(expected)


def test_kl_is_positive():
    lp = torch.tensor([[0.9, 0.1]]).log()
    assert objective(lp, lp, lp.flip(1), torch.tensor([[0]]), torch.zeros(1, 1)) > 0


def test_preference_fit():
    torch.manual_seed(600)
    w = fit_reward(*simulated_pairs(split()[1], 8))
    assert (w.sign() == torch.tensor([1, 1, -1, -1])).all()


def test_review_data(tmp_path):
    path = tmp_path / "pairs.csv"
    path.write_text("case,choice\n0,l\n1,t\n2,r\n")
    x, y = load_pairs(path)
    assert y.tolist() == [1, 0.5, 0] and x.shape == (3, 4)
    for i in (2, -1, 2496):
        path.write_text(f"case,choice\n2,l\n{i},r\n")
        with pytest.raises(ValueError):
            load_pairs(path)


@pytest.mark.parametrize(
    "method", ["ppo", "grpo", "route_only", "preference", "balanced"]
)
def test_update_keeps_reference_frozen(method):
    demos, pool, test = split()
    base = supervised(demos, 2)
    before = base.head.weight.detach().clone()
    net, _ = improve(base, pool, method, torch.ones(4), 2)
    assert torch.equal(before, base.head.weight)
    assert not torch.equal(before, net.head.weight)
    metrics, actions = evaluate(net, test)
    assert all(0 <= v <= 1 for v in metrics.values())
    assert len(actions) == 1024


def test_checkpoint(tmp_path):
    model = Policy()
    path = tmp_path / "net.pt"
    torch.save(model.state_dict(), path)
    clone = Policy()
    clone.load_state_dict(torch.load(path, weights_only=True))
    x = split()[2][:8]
    assert torch.equal(model(x)[0], clone(x)[0])


def test_language_policy_factorization():
    from clinicalreason.language import VOCAB, ReferralLM, prompt

    model = ReferralLM()
    x = split()[0][:4]
    tokens = prompt(x)
    assert tokens.shape == (4, 14)
    assert tokens[0, -1].item() == VOCAB.index("queue")
    loss = model(x, pretrain=True)
    loss.backward()
    assert model.embedding.weight.grad.abs().sum() > 0
    lp, v = model(x)
    assert v.shape == (4, 1)
    assert lp.shape == (4, 18)
    torch.testing.assert_close(lp.exp().sum(1), torch.ones(4))
    _, state = model.rnn(model.embedding(tokens))
    probs = model.readout(state[0])[:, :3].softmax(1)
    torch.testing.assert_close(lp.exp().view(4, 3, 6).sum(2), probs)
