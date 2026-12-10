"""Complete a native global block; use the next local K/V projections as mapper inputs."""

import json
from pathlib import Path

import torch

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_small_aux import SmallAuxMixin
from kvt_vllm.inkling_small_aux_map import AuxMapper as BaseAuxMapper
from kvt_vllm.inkling_small_aux_service import Service as BaseService
from kvt_vllm.inkling_small_aux_service import Worker as BaseWorker
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import InklingWorkerState, _require, from_model
from scripts.inkling_postglobal_fit import FORMAT

capture_route = "/postglobal-capture"


class ProjectionReady(Exception):
    pass


class PostglobalMixin(SmallAuxMixin):
    def inkling_postglobal_begin(self, uid, length, ids_sha256, anchor, truncate=True):
        from vllm.forward_context import get_forward_context
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        _require(anchor in (5, 11) and getattr(self, "postglobal", None) is None, "unsupported or busy postglobal cut")
        self.inkling_aux_begin(uid, length, ids_sha256, False, True, anchor, False)
        self.postglobal = dict(anchor=anchor, chunks=[], early=None, uid=uid, truncate=truncate)
        if getattr(self, "postglobal_installed", False):
            return
        inner = self.model_runner.get_model().model
        native = inner.forward
        bridge = from_model(self.model_runner.get_model())
        self.postglobal_bridge = bridge

        def wrap(projection, visit):
            def project(*args, **kwargs):
                out = projection(*args, **kwargs)
                state = self.postglobal
                if state is None or state["anchor"] + 1 != visit:
                    return out
                spec = self.small_aux_spec
                with gpu_sync_allowed():
                    trace = self.small_aux_trace[-1]
                    n = trace["stop"] - trace["start"]
                    k, v = out[4:6]
                    _require(k.shape == v.shape == (n, 128), "different raw local K/V projection")
                    state["chunks"].append(
                        dict(start=trace["start"], stop=trace["stop"], k=k.detach().cpu(), v=v.detach().cpu())
                    )
                    _require(self.small_aux_current_visits == list(range(visit + 1)), "postglobal depth changed")
                    if trace["stop"] == spec["length"]:
                        early = InklingWorkerState(bridge.visits[:visit], rank=bridge.rank, world=bridge.world)
                        meta = get_forward_context().attn_metadata
                        tables = {
                            n: meta[n].block_table[0]
                            for v0 in early.visits
                            for n in (v0.attention_name, v0.convolution_name)
                        }
                        state["early"] = early.export_request(tables, spec["length"], request_id=spec["uid"])
                if state["truncate"]:
                    raise ProjectionReady()
                return out

            return project

        for i in (6, 12):
            att = inner.layers[i].attn
            att._project = wrap(att._project, i)

        def forward(positions, inputs_embeds):
            try:
                return native(positions, inputs_embeds)
            except ProjectionReady:
                _require(self.postglobal is not None, "unarmed postglobal exit")
                return inputs_embeds

        inner.forward = forward
        self.postglobal_installed = True

    def inkling_postglobal_end(self, directory):
        state, self.postglobal = self.postglobal, None
        # Original global banks are written with the native full-block trace.
        base = self.inkling_aux_end(directory)
        chunks, early = state["chunks"], state["early"]
        _require(early is not None and early["prefix_length"] == base["length"], "missing completed native prefix")
        k, v = (torch.cat([c[s] for c in chunks]) for s in ("k", "v"))
        _require(
            k.shape == v.shape == (base["length"], 128) and torch.isfinite(k).all() and torch.isfinite(v).all(),
            "missing or invalid raw-projection rows",
        )
        p = Path(directory) / (digest(state["uid"]) + f".post.rank{base['rank']}.pt")
        atomic_write(
            p,
            dict(
                rank=base["rank"], input_sha256=base["input_ids_sha256"], anchor=state["anchor"], k=k, v=v, early=early
            ),
            tensor=True,
        )
        return dict(
            **base,
            projection_visit=state["anchor"] + 1,
            projected_rows=len(k),
            post_path=str(p),
            post_sha256=file_digest(p),
        )


class Worker(PostglobalMixin, BaseWorker):
    pass


class Service(BaseService):
    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        if role == "small":
            settings["worker_extension_cls"] = "kvt_vllm.inkling_postglobal_aux.Worker"

    def request(self, route, body, emit):
        if route != capture_route:
            return super().request(route, body, emit)
        _require(
            self.role == "small"
            and body["deployment_sha256"] == self.metadata["deployment_sha256"]
            and body["purpose"] == "auxiliary"
            and body["capture_early"],
            "different postglobal policy",
        )
        ids, anchor = body["input_ids"], body["anchor_visit"]
        _require(
            0 < len(ids) < self.maximum and all(type(i) is int and i >= 0 for i in ids), "bad postglobal input IDs"
        )
        sha = digest(ids)
        truncate = body.get("truncate", True)
        _require(type(truncate) is bool, "nonboolean postglobal policy")
        path = Path("/result/postglobal-captures") / digest([body["nonce"], sha, anchor, truncate])
        self.llm.collective_rpc("inkling_postglobal_begin", args=(body["nonce"], len(ids), sha, anchor, truncate))
        try:
            out = pilot.native_generate(self.llm, ids, dict(max_tokens=1, temperature=0, seed=42))
        finally:
            ranks = self.llm.collective_rpc("inkling_postglobal_end", args=(str(path),))
        _require(
            out.finished and list(out.prompt_token_ids) == ids and sorted(r["rank"] for r in ranks) == list(range(8)),
            "incomplete native postglobal capture",
        )
        return dict(
            prompt_sha256=sha,
            tokens=len(ids),
            anchor_visit=anchor,
            complete_blocks=anchor + 1,
            projection_visit=anchor + 1,
            capture_early=True,
            ranks=ranks,
            unused_sampler_output=True,
            postglobal=True,
            truncate=truncate,
            timing_claim=False,
        )


class AuxWeights:
    def __init__(self, path, device, temporal=None, global_conv_policy="mapped"):
        _require(not temporal and global_conv_policy == "mapped", "unsupported postglobal extension")
        idx = json.loads((path / "index.json").read_text())
        ref = idx["selected"]
        _require(
            idx["complete"] and idx["format"] == FORMAT and file_digest(path / ref["path"]) == ref["sha256"],
            "postglobal checkpoint differs",
        )
        self.anchor = idx["anchor_visit"]
        self.order = idx["output_order"]
        self.exact = tuple(range(5, self.anchor + 1, 6))
        self.sha256 = file_digest(path / "index.json")
        w = torch.load(path / ref["path"], weights_only=True, map_location="cpu", mmap=True)
        self.w, self.bias = (w[k].to(device=device, dtype=torch.bfloat16) for k in ("W", "bias"))
        expected = [f"{v}.{s}" for v in self.exact for s in ("cached_k", "cached_v")]
        expected += [
            f"{self.anchor + 1}.conv_k",
            f"{self.anchor + 1}.conv_v",
            "mini_embedding_t",
            "mini_embedding_t_minus1",
        ]
        _require(
            w["feature_order"] == idx["feature_order"] == expected
            and w["output_order"] == self.order
            and self.w.shape == (2048 * (len(self.exact) + 1) + 4608, len(self.order) * 1024),
            "postglobal feature layout differs",
        )
        self.temporal_sha256, self.global_conv_policy = None, "mapped"


class AuxMapper(BaseAuxMapper):
    def replace_globals(self, head_length):
        a, w, c = self.arena, self.auxiliary, self.capture
        n = a.config["length"]
        _require(
            c.get("postglobal")
            and c["truncate"]
            and c["tokens"] == n
            and c["prompt_sha256"] == a.config["prefix_sha256"]
            and c["projection_visit"] == w.anchor + 1,
            "invalid postglobal capture",
        )
        ranks = sorted(c["ranks"], key=lambda r: r["rank"])
        _require([r["rank"] for r in ranks] == list(range(8)), "missing native rank")
        columns = [[] for _ in range(2 * len(w.exact) + 2)]
        for rank, ref in enumerate(ranks):

            def load(path, key, ref=ref):
                saved = self.result_root / Path(ref[path]).relative_to("/result")
                _require(file_digest(saved) == ref[key], "postglobal capture hash differs")
                return torch.load(saved, weights_only=True, mmap=True, map_location="cpu")

            raw = load("path", "sha256")
            post = load("post_path", "post_sha256")
            early = post["early"]
            _require(
                post["rank"] == rank
                and post["input_sha256"] == raw["input_ids_sha256"] == c["prompt_sha256"]
                and len(early["states"]) == w.anchor + 1
                and early["prefix_length"] == n,
                "postglobal checkpoint/capture mismatch",
            )
            for v, row in enumerate(early["states"]):
                for s in STATES:
                    a.tensor(f"target/{rank}/{v}/{s}").copy_(row["groups"][s])
            for j, v in enumerate(w.exact):
                for i, s in enumerate(("k", "v")):
                    cols = raw["global_banks"][v][s].flatten(1)
                    _require(cols.shape == (n, 128), "native global dimensions differ")
                    columns[2 * j + i].append(cols)
            for i, s in enumerate(("k", "v")):
                cols = post[s]
                columns[-2 + i].append(cols)
                dest = a.tensor(f"target/{rank}/{w.anchor + 1}/conv_{s}").flatten(1)
                dest.copy_(cols[-len(dest) :])
        feats = [torch.cat(col, 1).to(w.w.device) for col in columns]
        emb = a.tensor("embeddings").flatten(1).to(w.w.device)
        for lo in range(head_length, n, 512):
            hi = min(n, lo + 512)
            x = torch.cat([*(f[lo:hi] for f in feats), emb[lo:hi]], 1)
            pred = (x @ w.w + w.bias).view(-1, len(w.order), 1024)
            _require(torch.isfinite(pred).all(), "nonfinite postglobal prediction")
            for j, key in enumerate(w.order):
                v, s = key.split(".")
                for rank in range(8):
                    a.tensor(f"target/{rank}/{v}/{s}").flatten(1)[lo:hi].copy_(
                        pred[:, j, 128 * rank : 128 * (rank + 1)]
                    )
        for d in {a.buffers[f"target/{r}"].device for r in range(8)}:
            torch.cuda.synchronize(d)
        return dict(
            checkpoint_index_sha256=w.sha256,
            complete_small_blocks=w.anchor + 1,
            local_projection_visit=w.anchor + 1,
            native_global_visits=list(w.exact),
            exact_early_state_tensors=8 * 6 * (w.anchor + 1),
            exact_extra_raw_convolution_tensors=16,
            native_head_tokens=head_length,
            all_original_positions=True,
            dtype=str(w.w.dtype),
            timing_claim=False,
            implementation_sha256=file_digest(Path(__file__)),
        )


if __name__ == "__main__":
    from kvt_vllm import inkling_depth_transfer as depth
    from kvt_vllm import inkling_fixed_tail_fast as fast

    fast.main(service=Service, measurement=depth.measure)
