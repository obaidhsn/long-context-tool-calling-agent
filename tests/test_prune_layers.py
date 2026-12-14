"""Task 6 pruning (lora/prune_layers.py) on a tiny random Qwen3. Needs torch + transformers; skipped otherwise.

  python -m pytest tests/test_prune_layers.py
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

ROOT = Path(__file__).resolve().parents[1]
CALIB = ROOT / "quant/artifacts/calib_traces.txt"


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    d = tmp_path_factory.mktemp("tiny")
    text = CALIB.read_text()[:200000]
    t = Tokenizer(models.BPE(unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.ByteLevel()
    t.train_from_iterator([text[i:i + 2000] for i in range(0, len(text), 2000)],
                          trainers.BpeTrainer(vocab_size=400, special_tokens=["[UNK]"]))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="[UNK]")
    cfg = Qwen3Config(vocab_size=tok.vocab_size, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512)
    torch.manual_seed(0)
    Qwen3ForCausalLM(cfg).save_pretrained(d / "base")
    tok.save_pretrained(d / "base")
    return d


def run_prune(tiny, *extra):
    out = tiny / ("pruned" + "_".join(extra).replace("-", "").replace(",", ""))
    subprocess.run([sys.executable, "-m", "lora.prune_layers", "--model", str(tiny / "base"), "--out", str(out),
                    "--seq", "64", "--samples", "8", "--ppl-samples", "4", "--dtype", "float32",
                    "--calib", str(CALIB), *extra], cwd=ROOT, check=True, capture_output=True, text=True)
    return out


def test_prune_by_score_keeps_ends_and_renumbers(tiny):
    from transformers import AutoModelForCausalLM
    out = run_prune(tiny, "--n", "2")
    info = json.loads((out / "prune_info.json").read_text())
    assert info["layers_before"] == 6 and info["layers_after"] == 4
    assert 0 not in info["dropped"] and 5 not in info["dropped"]          # first and last protected
    scores = {int(k): v for k, v in info["scores"].items()}
    kept_middle = [i for i in range(1, 5) if i not in info["dropped"]]
    assert max(scores[i] for i in info["dropped"]) <= min(scores[i] for i in kept_middle)  # lowest dropped
    m = AutoModelForCausalLM.from_pretrained(out).eval()
    assert m.config.num_hidden_layers == 4 and len(m.model.layers) == 4
    assert [l.self_attn.layer_idx for l in m.model.layers] == [0, 1, 2, 3]
    x = torch.randint(0, 300, (1, 16))
    with torch.no_grad():
        a = m.generate(x, max_new_tokens=10, do_sample=False, use_cache=True)
        b = m.generate(x, max_new_tokens=10, do_sample=False, use_cache=False)
    assert torch.equal(a, b)  # the KV cache still lines up with the renumbered layers


def test_prune_given_layers(tiny):
    out = run_prune(tiny, "--drop", "2,3")
    info = json.loads((out / "prune_info.json").read_text())
    assert info["dropped"] == [2, 3] and info["layers_after"] == 4
