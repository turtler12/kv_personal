"""Model adapters, slots, RoPE, chat formats, placement."""

ADAPTERS: dict[str, str] = {"gqa": "kvt.models.gqa:GqaAdapter", "mla_dsa": "kvt.models.mla_dsa:MlaDsaAdapter",
                            "qwen3_5": "kvt.models.qwen3_5:Qwen35Adapter", "gemma4": "kvt.models.gemma4:Gemma4Adapter",
                            "gemma4_kv": "kvt.models.gemma4:Gemma4KvAdapter",
                            "dsv4": "kvt.models.dsv4:Dsv4Adapter"}
"""Adapter kind -> ``module:Class``; torch-free so config loading imports no model code."""
