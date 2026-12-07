"""opshare: model config dirs for vLLM dummy-weight runs (config.json only: no weights, no tokenizer -- prompts are token ids).

  python3 e2e/opshare_cfg.py <out dir> <name>=<HF config.json> ...

Qwen3.5 checkpoints are multimodal (Qwen3_5[Moe]ForConditionalGeneration, model_type qwen3_5[_moe]).  A text prefill runs only their
language model, so the config is reduced to its text_config with the text-only architecture vLLM 0.33 registers (Qwen3_5ForCausalLM /
Qwen3_5MoeForCausalLM, model_type qwen3_5_text / qwen3_5_moe_text): same decoder stack, same GDN / gated-attention / MLP / MoE layers, no
vision tower and no HF processor (which would need the tokenizer files).  Other configs (Qwen3-Next: already text-only) are copied."""
import json
import pathlib
import sys

TEXT_ARCH = {"qwen3_5": ("Qwen3_5ForCausalLM", "qwen3_5_text"), "qwen3_5_moe": ("Qwen3_5MoeForCausalLM", "qwen3_5_moe_text")}


def text_only(c):
    mt = c.get("model_type")
    if mt not in TEXT_ARCH or "text_config" not in c:
        return c, False
    t = dict(c["text_config"])
    arch, tmt = TEXT_ARCH[mt]
    t["architectures"] = [arch]
    t["model_type"] = tmt
    if "tie_word_embeddings" not in t and "tie_word_embeddings" in c:
        t["tie_word_embeddings"] = c["tie_word_embeddings"]
    t["_opshare_source"] = dict(architectures=c.get("architectures"), model_type=mt, note="text_config of the multimodal checkpoint")
    return t, True


def main():
    out = pathlib.Path(sys.argv[1])
    for spec in sys.argv[2:]:
        name, src = spec.split("=", 1)
        c = json.load(open(src))
        c2, conv = text_only(c)
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        json.dump(c2, open(d / "config.json", "w"), indent=1)
        t = c2
        print(f"{name}: {'text-only ' if conv else ''}{t['architectures'][0]} ({t['model_type']}) layers {t['num_hidden_layers']} "
              f"hidden {t['hidden_size']} -> {d}")


if __name__ == "__main__":
    main()
