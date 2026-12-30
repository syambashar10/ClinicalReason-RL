"""Tests run without benchmark files, network access or downloaded weights."""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("accelerate")
pytest.importorskip("scipy")
pytest.importorskip("peft")

from clinicalreason.bench.adapter import Adapter, dpo_loss, export
from clinicalreason.bench.analyze import ORDER, analyze, holm, load, paired
from clinicalreason.bench.data import Item, sample
from clinicalreason.bench.extract import extract, letter_ids
from clinicalreason.bench.fit import update


def make_cache():
    rng = torch.Generator().manual_seed(99)
    return {
        "u": torch.randn(24, 8, generator=rng),
        "z": torch.randn(24, 4, generator=rng),
        "label": torch.arange(24) % 4,
        "norm": torch.ones(4),
        "head": torch.eye(4),
        "n_train": 16,
        "eps": 1e-6,
        "model": "qwen",
        "layer": 0,
    }


def test_dedup(monkeypatch):
    def fake(root, source, train):
        for q in ("same", "Same!!!", f"{train} {source}"):
            yield Item(source, q, tuple("abcd"), 0)

    monkeypatch.setattr("clinicalreason.bench.data.read", fake)
    train, test = sample(None, 1, 1)
    assert len({v.key for v in train + test}) == 4
    assert {v.source for v in train} == {"medqa", "medmcqa"}


def test_dpo_increases_chosen_relative_to_strongest_wrong():
    z = torch.tensor([[2.0, 1.0, 0.0, 3.0]], requires_grad=True)
    lp = z.log_softmax(-1)
    ref = lp.detach().clone()
    loss = dpo_loss(lp, ref, torch.tensor([3]))
    assert loss.item() == pytest.approx(np.log(2))
    loss.backward()
    assert z.grad[0, 3] < 0 and z.grad[0, 0] > 0
    assert torch.equal(ref, lp.detach())


def test_exact_discordant_pairs():
    r = paired(np.ones(6, dtype=bool), np.zeros(6, dtype=bool))
    assert r["p"] == pytest.approx(2 / 64)
    assert r["low"] == 1 and r["wins"] == 6
    assert paired(np.ones(2), np.ones(2))["p"] == 1


def test_holm_preserves_order():
    assert np.allclose(holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])


def test_permutation_maps_back():
    for shift in range(4):
        for gold in range(4):
            pred = torch.eye(4)[(gold - shift) % 4]
            assert pred.roll(shift).argmax() == gold


def test_report_rejects_bad_pairs(tmp_path):
    for name in ORDER:
        path = tmp_path / "7" / name
        path.mkdir(parents=True)
        row = {
            "id": "a",
            "source": "medqa",
            "gold": 0,
            "prob": [0.1, 0.4, 0.2, 0.3],
            "rotated": [0.5, 0.2, 0.1, 0.2],
        }
        (path / "predictions.jsonl").write_text(json.dumps(row))
    scores, tests = analyze(tmp_path)
    assert scores[0]["changed"] == 1 and tests[0]["p_holm"] == 1
    row["id"] = "b"
    (path / "predictions.jsonl").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="misalignment"):
        load(tmp_path)


@pytest.mark.parametrize("name", ORDER)
def test_optimizer_arms(name):
    from accelerate import Accelerator

    acc = Accelerator(cpu=True)
    cache = make_cache()
    torch.manual_seed(7)
    net = Adapter(cache, rank=2)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    model, opt = acc.prepare(net, opt)
    history = update(acc, model, opt, cache, name, 4, 2, 4)
    assert np.isfinite(history).all()
    assert len(history) == {"base": 0, "sft": 2}.get(name, 6)
    assert (net.b.weight.abs().sum() == 0).item() == (name == "base")
    acc.free_memory()


class TinyTokenizer:
    def encode(self, c, **kwargs):
        return ["ABCD".index(c)]

    def apply_chat_template(self, messages, **kwargs):
        return messages[-1]["content"]

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[4, 5, 6] for _ in texts]}

    def pad(self, inputs, **kwargs):
        from transformers import BatchEncoding

        return BatchEncoding({"input_ids": torch.tensor(inputs["input_ids"])})


def test_frozen_cache_matches_full_peft(tmp_path):
    from peft import PeftModel
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(
        vocab_size=12,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=1,
    )
    model = Qwen2ForCausalLM(config).eval()
    tok = TinyTokenizer()
    item = Item("medqa", "Question", tuple("abcd"), 3)
    data = extract(model, tok, [item], [1], 1)
    assert data["label"].item() == 2
    data.update(model="qwen", layer=0)
    net = Adapter(data, rank=4)
    with torch.no_grad():
        net.b.weight.normal_(0, 0.1)
    export(net, data, tmp_path)
    full = PeftModel.from_pretrained(model, str(tmp_path), local_files_only=True)
    expected = (
        full(torch.tensor([[4, 5, 6]])).logits[0, -1, letter_ids(tok)].log_softmax(0)
    )
    actual = net(data["u"], data["z"])[0][0]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_invalid_letters():
    class Broken(TinyTokenizer):
        def encode(self, c, **kwargs):
            return [1, 2]

    with pytest.raises(ValueError):
        letter_ids(Broken())


def test_position_bias_vs_answer_stability():
    from clinicalreason.bench.audit import summarize

    labels = np.array([0, 1])
    views = np.array([np.eye(4)[[j, 1]] for j in range(4)])
    record = summarize(labels, views)
    assert record["stable"] == 0.5 and record["same_letter"] == 0.5
    assert record["all_correct"] == 0.5 and record["original"] == 1


def test_duplicate_stem():
    first = Item("test", "How Much?", tuple("abcd"), 2)
    other = Item("test", "how  much", tuple("abcd"), 3)
    assert first.key == other.key


def test_model_manifests():
    from pathlib import Path

    from clinicalreason.bench.data import MODELS, assets

    manifest = json.loads(Path("clinicalreason/bench/assets.json").read_text())
    for model in MODELS:
        for source, revision, name in assets(model):
            assert len(revision) == 40
            assert len(manifest[source.split("/")[-1] + "/" + name]) == 64


def test_uniform_arm_needs_each_label():
    from accelerate import Accelerator

    acc = Accelerator(cpu=True)
    data = make_cache()
    data["label"][:] = 0
    net = Adapter(data, rank=2)
    opt = torch.optim.AdamW(net.parameters())
    net, opt = acc.prepare(net, opt)
    with pytest.raises(ValueError, match="balanced sampling"):
        update(acc, net, opt, data, "grpo_uniform", 7, 2, 4)
    acc.free_memory()


def test_peft_manifest_is_consistent():
    from clinicalreason.bench.analyze import ORDER
    from clinicalreason.bench.fit import METHODS

    assert tuple(ORDER) == METHODS


def test_rotated_prompt_preserves_option_identity():
    item = Item("medmcqa", "Question", ("one", "two", "three", "four"), 0)
    assert item.prompt(TinyTokenizer(), 1).splitlines() == [
        "Question",
        "A. two",
        "B. three",
        "C. four",
        "D. one",
    ]
