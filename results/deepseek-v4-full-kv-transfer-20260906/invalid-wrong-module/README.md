# Invalid diagnostic runs

These runs patched `vllm.model_executor.models.deepseek_v2`, but the served
DeepSeek V4 model uses `vllm.models.deepseek_v4.nvidia.model`. The intended
surrogate/projection hooks did not execute. Keep these files only as an audit
trail. Do not cite them as algorithm measurements.
