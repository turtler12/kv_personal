from huggingface_hub import HfApi
api = HfApi()
pins = {
 "codeparrot/github-code-clean": ("c48d40f9e70f0196f8236901ee35807f7d6c44c0", [f"data/train-0000{i}-of-00880.parquet" for i in range(4)]),
 "lytang/MeetingBank-transcript": ("f9666c2537e9235b36f7088640add39f6f4fc068", ["train.csv", "val.csv", "test.csv"]),
 "open-thoughts/OpenThoughts-114k": ("bd093c3994fd54d2390985b66988ddf282a55eb6", ["metadata/train-00000-of-00012.parquet", "metadata/train-00001-of-00012.parquet", "metadata/train-00011-of-00012.parquet"]),
 "K-and-K/knights-and-knaves": ("2f68547989981b1af37cb3dde5fdefa847aa8619", [f"train/people{n}_num1000.jsonl" for n in range(3, 9)]),
 "hitachi-nlp/FLD.v2": ("7ead9a0429604efb473e96d4dc279bc3453ce995", ["data/train-00000-of-00001-81d338afabf39c32.parquet"]),
 "a-m-team/AM-Qwen3-Distilled": ("498448170567e330435019c5321faa0a15e19118", ["code.jsonl", "math.jsonl", "science.jsonl"]),
}
for repo, (rev, files) in pins.items():
    info = api.get_paths_info(repo, files, repo_type="dataset", revision=rev)
    for i in info:
        print(repo, i.path, getattr(i, "size", None))
