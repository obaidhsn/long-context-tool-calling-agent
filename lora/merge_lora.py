"""Step 4a: merge a trained adapter into the original weights (BF16 HF folder).

  python3 -m lora.merge_lora --model ~/models/Qwen3-1.7B --adapter runs/lora_r16/adapter \
      --out ~/models/Qwen3-1.7B-lora-r16

The output folder is a normal HF model; lora/convert_to_gguf.sh turns it into an F16 GGUF.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora.train_lora import dtype_kw


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="original HF folder (Qwen/Qwen3-1.7B)")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto",
                    help="auto (GPU if present: needs less host RAM, which matters for 4B), cuda or cpu")
    a = ap.parse_args(argv)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    base = AutoModelForCausalLM.from_pretrained(a.model, **dtype_kw(torch.bfloat16), low_cpu_mem_usage=True)
    base.to(device)
    merged = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
    out = Path(a.out)
    merged.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.model).save_pretrained(out)
    # keep generation defaults (Qwen3 sampling presets) from the original folder
    gen = Path(a.model) / "generation_config.json"
    if gen.exists():
        shutil.copy(gen, out / "generation_config.json")
    print(f"merged model ({device}) -> {out}")


if __name__ == "__main__":
    main()
