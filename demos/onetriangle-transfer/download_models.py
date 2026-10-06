"""Download only immutable public Qwen inference assets, sequentially."""

from huggingface_hub import snapshot_download

MODELS = {
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen/Qwen3-32B": "9216db5781bf21249d130ec9da846c4624c16137",
}
if __name__ == "__main__":
    for name, revision in MODELS.items():
        path = snapshot_download(
            name,
            revision=revision,
            max_workers=4,
            allow_patterns=[
                "*.safetensors",
                "*.json",
                "merges.txt",
                "vocab.json",
                "tokenizer.model",
            ],
        )
        print(name, revision, path, flush=True)
