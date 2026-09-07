from pathlib import Path

path = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/nvidia/model.py"
)
source = path.read_text()
needle = "        attn_norm_weight = self.attn_norm.weight.data\n"
replacement = """        if __import__(\"os\").environ.get(\"FULLKV_SOURCE_OVERRIDE\") == \"1\":
            from sitecustomize import fullkv_v4_decoder_override
            overridden = fullkv_v4_decoder_override(
                self, x, positions, input_ids, post_mix, res_mix, residual
            )
            if overridden is not None:
                return overridden
        attn_norm_weight = self.attn_norm.weight.data
"""
if source.count(needle) != 1:
    raise RuntimeError(
        f"expected exactly one V4 decoder hook point, found {source.count(needle)}"
    )
path.write_text(source.replace(needle, replacement, 1))
print(f"installed DeepSeek V4 research hook in {path}")
