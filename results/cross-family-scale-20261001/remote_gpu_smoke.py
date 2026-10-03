"""Run the existing two-GPU assertion test without installing a test framework."""
import ast
from pathlib import Path
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from router.research.real_kv_transfer.cross_family_multigpu import build_cache_from_content, _capture_content_to_device
from router.research.real_kv_transfer.cross_family_prefill import pairs
module=ast.parse(Path("research/tests/real_kv_transfer/test_cross_family_multigpu.py").read_text())
names={"_tiny_qwen", "test_cache_layers_follow_receiver_layer_sharding_on_two_gpus"}
functions=[node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in names]
assert len(functions)==2
for node in functions: node.decorator_list=[]
exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])), "existing_cuda_test", "exec"))
assert torch.cuda.device_count() >= 2
test_cache_layers_follow_receiver_layer_sharding_on_two_gpus()
print("PASS: existing two-GPU cache placement, gradient, and content capture assertions",flush=True)
