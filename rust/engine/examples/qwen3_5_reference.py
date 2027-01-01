"""Independent eager PyTorch text reference; no Transformers or custom GPU kernels.

Equations follow Hugging Face Qwen3.5 MoE and NVIDIA TileGym's GDN reference.
Load one decoder layer at a time so BF16 reference and Rust can run separately.
"""
from __future__ import annotations

import argparse
import json
import math
import mmap
import shutil
import struct
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


class Weights:
    def __init__(self, directory: Path, device: str) -> None:
        self.directory = directory
        self.device = device
        index = directory / "model.safetensors.index.json"
        self.index: dict[str, str] = json.loads(index.read_text())["weight_map"] if index.exists() else {}
        self._single_names: set[str] | None = None
        if not self.index:
            path = directory / "model.safetensors"
            with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mapped:
                length = struct.unpack("<Q", mapped[:8])[0]
                header = json.loads(mapped[8:8 + length])
                self._single_names = {k for k in header.keys() if k != "__metadata__"}

    def contains(self, name: str) -> bool:
        if self.index:
            return name in self.index
        return self._single_names is not None and name in self._single_names

    def get(self, name: str) -> torch.Tensor:
        path = self.directory / self.index.get(name, "model.safetensors")
        with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mapped:
            length = struct.unpack("<Q", mapped[:8])[0]
            header = json.loads(mapped[8:8 + length])
            info = header[name]
            dtype = {
                "BF16": torch.bfloat16,
                "F32": torch.float32,
                "F16": torch.float16,
                "F8_E4M3": torch.float8_e4m3fn,
            }[info["dtype"]]
            start, end = info["data_offsets"]
            raw = torch.frombuffer(mapped, dtype=torch.uint8, offset=8 + length + start, count=end - start)
            data = raw.view(dtype).reshape(info["shape"]).clone()
        return data.to(self.device)


def quantize_act_fp8_1x128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent PyTorch reference for dynamic 1x128 E4M3FN activation quantization."""
    orig_shape = x.shape
    k = orig_shape[-1]
    x2 = x.reshape(-1, k).float()
    rows = x2.shape[0]
    pad = (-k) % 128
    if pad:
        x2 = F.pad(x2, (0, pad))
    groups = x2.reshape(rows, -1, 128)
    amax = groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
    # Use a tensor divisor so PyTorch CUDA emits exact IEEE FP32 division
    # (`div.rn.f32`) matching CPU and cuTile rather than `amax * (1.0f / 448.0f)`.
    fp8_max = torch.tensor(448.0, device=x.device, dtype=torch.float32)
    scales = amax / fp8_max
    q = (groups / scales).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    if pad:
        q = q.reshape(rows, -1)[:, :k]
    else:
        q = q.reshape(rows, k)
    return q, scales.squeeze(-1)


def block_fp8_linear(
    x: torch.Tensor,
    weight_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Independent PyTorch W8A8 128x128 block-scaled FP8 linear reference."""
    orig_shape = x.shape
    k = orig_shape[-1]
    n = weight_fp8.shape[0]
    x_q, x_s = quantize_act_fp8_1x128(x)
    x2 = x_q.float().reshape(-1, k)
    w2 = weight_fp8.float()
    w_s = scale_inv.float()
    rows = x2.shape[0]
    kb = (k + 127) // 128
    acc = torch.zeros((rows, n), device=x.device, dtype=torch.float32)
    for b in range(kb):
        k0 = b * 128
        k1 = min(k0 + 128, k)
        partial = x2[:, k0:k1] @ w2[:, k0:k1].T
        # Expand per-128-row weight scale to match N columns.
        ws_col = w_s[:, b].repeat_interleave(128)[:n]
        acc = acc + partial * x_s[:, b:b + 1] * ws_col[None, :]
    return acc.to(out_dtype).reshape(*orig_shape[:-1], n)


def save_weights(path: Path, weights: dict[str, torch.Tensor]) -> None:
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, tensor in weights.items():
        chunk = tensor.contiguous().view(torch.uint8).numpy().tobytes()
        header[name] = {"dtype": "BF16" if tensor.dtype == torch.bfloat16 else "F32", "shape": list(tensor.shape), "data_offsets": [offset, offset+len(chunk)]}
        chunks.append(chunk)
        offset += len(chunk)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    with path.open("wb") as file:
        file.write(struct.pack("<Q", len(encoded)))
        file.write(encoded)
        for chunk in chunks:
            file.write(chunk)


def tiny(directory: Path, tokenizer_source: Path, include_mtp: bool = False) -> None:
    artifacts = Path(__file__).resolve().parent.parent / "artifacts" / "qwen3_5"
    if not directory.resolve().is_relative_to(artifacts):
        raise ValueError("Tiny fixtures must be written under rust/engine/artifacts/qwen3_5")
    directory.mkdir(parents=True, exist_ok=True)
    config = json.loads((tokenizer_source / "config.json").read_text())
    c = config["text_config"]
    c.update(hidden_size=128, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
             linear_num_key_heads=1, linear_num_value_heads=2, num_experts=4, num_experts_per_tok=2,
             moe_intermediate_size=128, shared_expert_intermediate_size=256,
             layer_types=["linear_attention"]*3+["full_attention"],
             mtp_num_hidden_layers=1 if include_mtp else 0,
             mtp_use_dedicated_embeddings=False)
    (directory/"config.json").write_text(json.dumps(config))
    shutil.copyfile(tokenizer_source/"tokenizer.json", directory/"tokenizer.json")
    torch.manual_seed(20261108)
    weights: dict[str, torch.Tensor] = {}

    def add(name: str, shape: tuple[int, ...], scale: float = 0.02, dtype: torch.dtype = torch.bfloat16) -> None:
        weights[name] = (torch.randn(shape)*scale).to(dtype)

    add("model.language_model.embed_tokens.weight", (c["vocab_size"], 128))
    add("lm_head.weight", (c["vocab_size"], 128))
    add("model.language_model.norm.weight", (128,))
    for layer, kind in enumerate(c["layer_types"]):
        p = f"model.language_model.layers.{layer}"
        add(f"{p}.input_layernorm.weight", (128,))
        add(f"{p}.post_attention_layernorm.weight", (128,))
        if kind == "linear_attention":
            for name, shape in {"in_proj_qkv.weight": (512,128), "in_proj_z.weight": (256,128),
                                "in_proj_a.weight": (2,128), "in_proj_b.weight": (2,128),
                                "out_proj.weight": (128,256), "conv1d.weight": (512,1,4), "dt_bias": (2,)}.items():
                add(f"{p}.linear_attn.{name}", shape)
            add(f"{p}.linear_attn.A_log", (2,), dtype=torch.float32)
            weights[f"{p}.linear_attn.norm.weight"] = torch.ones(128)
        else:
            for name, shape in {"q_proj.weight": (1024,128), "k_proj.weight": (256,128), "v_proj.weight": (256,128),
                                "o_proj.weight": (128,512), "q_norm.weight": (256,), "k_norm.weight": (256,)}.items():
                add(f"{p}.self_attn.{name}", shape)
        for name, shape in {"gate.weight": (4,128), "experts.gate_up_proj": (4,256,128), "experts.down_proj": (4,128,128),
                            "shared_expert.gate_proj.weight": (256,128), "shared_expert.up_proj.weight": (256,128),
                            "shared_expert.down_proj.weight": (128,256), "shared_expert_gate.weight": (1,128)}.items():
            add(f"{p}.mlp.{name}", shape)
    if include_mtp:
        add("mtp.pre_fc_norm_embedding.weight", (128,))
        add("mtp.pre_fc_norm_hidden.weight", (128,))
        add("mtp.norm.weight", (128,))
        add("mtp.fc.weight", (128, 256))
        p = "mtp.layers.0"
        add(f"{p}.input_layernorm.weight", (128,))
        add(f"{p}.post_attention_layernorm.weight", (128,))
        for name, shape in {"q_proj.weight": (1024,128), "k_proj.weight": (256,128), "v_proj.weight": (256,128),
                            "o_proj.weight": (128,512), "q_norm.weight": (256,), "k_norm.weight": (256,)}.items():
            add(f"{p}.self_attn.{name}", shape)
        for name, shape in {"gate.weight": (4,128), "shared_expert.gate_proj.weight": (256,128),
                            "shared_expert.up_proj.weight": (256,128), "shared_expert.down_proj.weight": (128,256),
                            "shared_expert_gate.weight": (1,128)}.items():
            add(f"{p}.mlp.{name}", shape)
        for e in range(4):
            add(f"{p}.mlp.experts.{e}.gate_proj.weight", (128, 128))
            add(f"{p}.mlp.experts.{e}.up_proj.weight", (128, 128))
            add(f"{p}.mlp.experts.{e}.down_proj.weight", (128, 128))
    save_weights(directory/"model.safetensors", weights)


@torch.inference_mode()
def reference_with_hidden(
    directory: Path,
    ids: list[int],
    device: str,
    trace_dir: Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    c = json.loads((directory/"config.json").read_text())["text_config"]
    weights = Weights(directory, device)
    x = F.embedding(torch.tensor(ids, device=device), weights.get("model.language_model.embed_tokens.weight"))
    eps = c["rms_norm_eps"]
    def capture(tensor: torch.Tensor, index: int, tag: str) -> None:
        if trace_dir is not None:
            trace_dir.mkdir(parents=True,exist_ok=True)
            (trace_dir/f"{index:02}-{tag}.raw").write_bytes(tensor.contiguous().cpu().view(torch.uint8).numpy().tobytes())

    def norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+eps)*(1+w.float())).to(x.dtype)

    def proj(inp: torch.Tensor, name: str) -> torch.Tensor:
        w = weights.get(name)
        if w.dtype == torch.float8_e4m3fn:
            s = weights.get(f"{name}_scale_inv")
            return block_fp8_linear(inp, w, s, inp.dtype)
        return F.linear(inp, w)

    for layer, kind in enumerate(c["layer_types"]):
        p = f"model.language_model.layers.{layer}"
        n = norm(x, weights.get(f"{p}.input_layernorm.weight"))
        capture(n,layer,"norm")
        if kind == "linear_attention":
            qkv = proj(n, f"{p}.linear_attn.in_proj_qkv.weight")
            channels = qkv.shape[-1]
            # Accumulate convolution and SiLU before the BF16 store, like causal_conv1d.
            convolved = F.silu(F.conv1d(qkv.float().T.unsqueeze(0), weights.get(f"{p}.linear_attn.conv1d.weight").float(), padding=3, groups=channels)[0,:,:len(ids)].T).to(x.dtype)
            kh, vh = c["linear_num_key_heads"], c["linear_num_value_heads"]
            q,k,v = convolved.split([kh*128,kh*128,vh*128],dim=-1)
            q,k = [t.reshape(-1,kh,128).float().repeat_interleave(vh//kh,dim=1) for t in (q,k)]
            q = q*torch.rsqrt(q.square().sum(-1,keepdim=True)+1e-6)/math.sqrt(128)
            k = k*torch.rsqrt(k.square().sum(-1,keepdim=True)+1e-6)
            v = v.reshape(-1,vh,128).float()
            a = proj(n, f"{p}.linear_attn.in_proj_a.weight").float()
            b = proj(n, f"{p}.linear_attn.in_proj_b.weight").sigmoid().float()
            g = -weights.get(f"{p}.linear_attn.A_log").float().exp()*F.softplus(a+weights.get(f"{p}.linear_attn.dt_bias").float())
            state = torch.zeros(vh,128,128,device=device)
            outputs: list[torch.Tensor] = []
            for t in range(len(ids)):
                state *= g[t].exp()[:,None,None]
                delta = (v[t]-(state*k[t,:, :,None]).sum(-2))*b[t,:,None]
                state += k[t,:,:,None]*delta[:,None,:]
                outputs.append((state*q[t,:,:,None]).sum(-2))
            core = torch.stack(outputs).to(x.dtype).float()
            core = (core*torch.rsqrt(core.square().mean(-1,keepdim=True)+eps)).to(x.dtype)
            z = proj(n, f"{p}.linear_attn.in_proj_z.weight").reshape(-1,vh,128)
            core = (core*weights.get(f"{p}.linear_attn.norm.weight")*F.silu(z.float())).to(x.dtype)
            mixed = proj(core.flatten(1), f"{p}.linear_attn.out_proj.weight")
        else:
            qh, kvh, d = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
            q, gate = proj(n, f"{p}.self_attn.q_proj.weight").reshape(-1,qh,2*d).chunk(2,-1)
            q = norm(q,weights.get(f"{p}.self_attn.q_norm.weight"))
            k = norm(proj(n, f"{p}.self_attn.k_proj.weight").reshape(-1,kvh,d),weights.get(f"{p}.self_attn.k_norm.weight"))
            v = proj(n, f"{p}.self_attn.v_proj.weight").reshape(-1,kvh,d)
            freq = c["rope_parameters"]["rope_theta"]**(-torch.arange(0,64,2,device=device).float()/64)
            angle = torch.arange(len(ids),device=device).float()[:,None]*freq
            co = torch.cat([angle,angle],-1).cos().to(x.dtype)[:,None,:]
            si = torch.cat([angle,angle],-1).sin().to(x.dtype)[:,None,:]
            def rope(t: torch.Tensor) -> torch.Tensor:
                first = t[...,:64]
                rotated = torch.cat([-first[...,32:],first[...,:32]],-1)
                return torch.cat([first*co+rotated*si,t[...,64:]],-1)
            q,k = rope(q),rope(k)
            k,v = [t.repeat_interleave(qh//kvh,dim=1) for t in (k,v)]
            scores = torch.einsum("thd,shd->hts",q.float(),k.float())/math.sqrt(d)
            mask = torch.ones(len(ids),len(ids),device=device,dtype=torch.bool).triu(1)
            scores.masked_fill_(mask, -torch.inf)
            attended = torch.einsum("hts,shd->thd",scores.softmax(-1),v.float()).to(x.dtype)
            mixed = proj((attended*gate.sigmoid()).flatten(1), f"{p}.self_attn.o_proj.weight")
        capture(mixed,layer,"mixed")
        x = x+mixed
        n = norm(x, weights.get(f"{p}.post_attention_layernorm.weight"))
        router = proj(n, f"{p}.mlp.gate.weight")
        capture(router,layer,"router")
        # torch.topk does not promise stable tied indices; match the engine's
        # explicit lowest-index tie policy with an independent stable sort.
        selected = router.float().argsort(dim=-1,descending=True,stable=True)[:,:c["num_experts_per_tok"]]
        scores = router.float().softmax(-1).gather(-1,selected)
        scores = (scores/scores.sum(-1,keepdim=True)).to(x.dtype)
        routed = torch.zeros_like(n,dtype=torch.float32)
        fused_gu_name = f"{p}.mlp.experts.gate_up_proj"
        if weights.contains(fused_gu_name):
            gu = weights.get(fused_gu_name)
            down = weights.get(f"{p}.mlp.experts.down_proj")
            gu_s = weights.get(f"{fused_gu_name}_scale_inv") if gu.dtype == torch.float8_e4m3fn else None
            dn_s = weights.get(f"{p}.mlp.experts.down_proj_scale_inv") if down.dtype == torch.float8_e4m3fn else None
            for token in range(len(ids)):
                for rank in range(c["num_experts_per_tok"]):
                    expert = int(selected[token,rank].item())
                    if gu_s is not None and dn_s is not None:
                        g,u = block_fp8_linear(n[token:token+1], gu[expert], gu_s[expert], x.dtype).squeeze(0).chunk(2,-1)
                        out = block_fp8_linear((F.silu(g)*u).unsqueeze(0), down[expert], dn_s[expert], x.dtype).squeeze(0)
                    else:
                        g,u = F.linear(n[token],gu[expert]).chunk(2,-1)
                        out = F.linear(F.silu(g)*u,down[expert])
                    routed[token] += (out*scores[token,rank]).float()
        else:
            # Per-expert 2D layout (official Qwen3.5-35B-A3B-FP8): load only selected experts!
            for token in range(len(ids)):
                for rank in range(c["num_experts_per_tok"]):
                    expert = int(selected[token,rank].item())
                    g = proj(n[token:token+1], f"{p}.mlp.experts.{expert}.gate_proj.weight").squeeze(0)
                    u = proj(n[token:token+1], f"{p}.mlp.experts.{expert}.up_proj.weight").squeeze(0)
                    out = proj((F.silu(g)*u).unsqueeze(0), f"{p}.mlp.experts.{expert}.down_proj.weight").squeeze(0)
                    routed[token] += (out*scores[token,rank]).float()
        g = proj(n, f"{p}.mlp.shared_expert.gate_proj.weight")
        u = proj(n, f"{p}.mlp.shared_expert.up_proj.weight")
        shared = proj(F.silu(g)*u, f"{p}.mlp.shared_expert.down_proj.weight")
        shared *= proj(n, f"{p}.mlp.shared_expert_gate.weight").sigmoid()
        x = x + (routed.to(x.dtype)+shared)
        capture(x,layer,"hidden")
        print(f"reference layer {layer+1}/{len(c['layer_types'])}",flush=True)
    final_hidden = norm(x, weights.get("model.language_model.norm.weight"))
    logits = F.linear(final_hidden[-1:].float(), weights.get("lm_head.weight").float())[0].cpu()
    return logits, final_hidden


@torch.inference_mode()
def mtp_reference(
    directory: Path,
    ids: list[int],
    device: str,
    mtp_steps: int,
    trace_dir: Path | None = None,
) -> tuple[torch.Tensor, list[int], list[torch.Tensor]]:
    """Run target prefill + chained built-in MTP draft steps (matching SGLang NEXTN)."""
    target_logits, target_hidden = reference_with_hidden(directory, ids, device, trace_dir)
    next_token = int(target_logits.argmax().item())
    c = json.loads((directory / "config.json").read_text())["text_config"]
    weights = Weights(directory, device)
    eps = c["rms_norm_eps"]
    embed_w = weights.get("model.language_model.embed_tokens.weight")
    lm_head_w = weights.get("lm_head.weight").float()
    pre_emb_w = weights.get("mtp.pre_fc_norm_embedding.weight")
    pre_hid_w = weights.get("mtp.pre_fc_norm_hidden.weight")
    fc_w = weights.get("mtp.fc.weight")
    mtp_norm_w = weights.get("mtp.norm.weight")
    p = "mtp.layers.0"

    def norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps) * (1 + w.float())).to(x.dtype)

    def proj(inp: torch.Tensor, name: str) -> torch.Tensor:
        w = weights.get(name)
        if w.dtype == torch.float8_e4m3fn:
            s = weights.get(f"{name}_scale_inv")
            return block_fp8_linear(inp, w, s, inp.dtype)
        return F.linear(inp, w)

    qh, kvh, d = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    freq = c["rope_parameters"]["rope_theta"] ** (-torch.arange(0, 64, 2, device=device).float() / 64)
    k_cache: torch.Tensor | None = None
    v_cache: torch.Tensor | None = None

    def mtp_forward(step_ids: list[int], step_hidden: torch.Tensor, start_pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal k_cache, v_cache
        emb = F.embedding(torch.tensor(step_ids, device=device), embed_w)
        fused = torch.cat([norm(emb, pre_emb_w), norm(step_hidden, pre_hid_w)], dim=-1)
        x = F.linear(fused, fc_w)
        n = norm(x, weights.get(f"{p}.input_layernorm.weight"))
        q, gate = proj(n, f"{p}.self_attn.q_proj.weight").reshape(-1, qh, 2 * d).chunk(2, -1)
        q = norm(q, weights.get(f"{p}.self_attn.q_norm.weight"))
        k = norm(proj(n, f"{p}.self_attn.k_proj.weight").reshape(-1, kvh, d), weights.get(f"{p}.self_attn.k_norm.weight"))
        v = proj(n, f"{p}.self_attn.v_proj.weight").reshape(-1, kvh, d)
        pos = torch.arange(start_pos, start_pos + len(step_ids), device=device).float()[:, None]
        angle = pos * freq
        co = torch.cat([angle, angle], -1).cos().to(x.dtype)[:, None, :]
        si = torch.cat([angle, angle], -1).sin().to(x.dtype)[:, None, :]

        def rope(t: torch.Tensor) -> torch.Tensor:
            first = t[..., :64]
            rotated = torch.cat([-first[..., 32:], first[..., :32]], -1)
            return torch.cat([first * co + rotated * si, t[..., 64:]], -1)

        q, k = rope(q), rope(k)
        k_cache = k if k_cache is None else torch.cat([k_cache, k], dim=0)
        v_cache = v if v_cache is None else torch.cat([v_cache, v], dim=0)
        k_rep = k_cache.repeat_interleave(qh // kvh, dim=1)
        v_rep = v_cache.repeat_interleave(qh // kvh, dim=1)
        scores = torch.einsum("thd,shd->hts", q.float(), k_rep.float()) / math.sqrt(d)
        q_pos = torch.arange(start_pos, start_pos + len(step_ids), device=device)[:, None]
        k_pos = torch.arange(k_cache.shape[0], device=device)[None, :]
        scores.masked_fill_(k_pos > q_pos, -torch.inf)
        attended = torch.einsum("hts,shd->thd", scores.softmax(-1), v_rep.float()).to(x.dtype)
        mixed = proj((attended * gate.sigmoid()).flatten(1), f"{p}.self_attn.o_proj.weight")
        x = x + mixed
        n = norm(x, weights.get(f"{p}.post_attention_layernorm.weight"))
        router = proj(n, f"{p}.mlp.gate.weight")
        selected = router.float().argsort(dim=-1, descending=True, stable=True)[:, : c["num_experts_per_tok"]]
        scores_m = router.float().softmax(-1).gather(-1, selected)
        scores_m = (scores_m / scores_m.sum(-1, keepdim=True)).to(x.dtype)
        routed = torch.zeros_like(n, dtype=torch.float32)
        for token in range(len(step_ids)):
            for rank in range(c["num_experts_per_tok"]):
                expert = int(selected[token, rank].item())
                g = proj(n[token : token + 1], f"{p}.mlp.experts.{expert}.gate_proj.weight").squeeze(0)
                u = proj(n[token : token + 1], f"{p}.mlp.experts.{expert}.up_proj.weight").squeeze(0)
                out = proj((F.silu(g) * u).unsqueeze(0), f"{p}.mlp.experts.{expert}.down_proj.weight").squeeze(0)
                routed[token] += (out * scores_m[token, rank]).float()
        g = proj(n, f"{p}.mlp.shared_expert.gate_proj.weight")
        u = proj(n, f"{p}.mlp.shared_expert.up_proj.weight")
        shared_out = proj(F.silu(g) * u, f"{p}.mlp.shared_expert.down_proj.weight")
        shared_out *= proj(n, f"{p}.mlp.shared_expert_gate.weight").sigmoid()
        x = x + (routed.to(x.dtype) + shared_out)
        out_hidden = norm(x[-1:], mtp_norm_w)
        out_logits = F.linear(out_hidden.float(), lm_head_w)[0].cpu()
        return out_hidden, out_logits

    # Draft extend after prefill: shifted ids [ids[1:], next_token] at positions 0..len(ids).
    extend_ids = ids[1:] + [next_token]
    h_mtp, logits_1 = mtp_forward(extend_ids, target_hidden, 0)
    draft_tokens = [int(logits_1.argmax().item())]
    draft_logits = [logits_1]
    pos = len(ids)
    for _ in range(1, mtp_steps):
        h_mtp, logits_k = mtp_forward([draft_tokens[-1]], h_mtp, pos)
        draft_tokens.append(int(logits_k.argmax().item()))
        draft_logits.append(logits_k)
        pos += 1
    return target_logits, [next_token] + draft_tokens, draft_logits


def reference(directory: Path, ids: list[int], device: str, trace_dir: Path | None = None) -> torch.Tensor:
    logits, _ = reference_with_hidden(directory, ids, device, trace_dir)
    return logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir",type=Path,required=True)
    parser.add_argument("--tiny-from",type=Path)
    parser.add_argument("--include-mtp",action="store_true")
    parser.add_argument("--mtp-steps",type=int,default=0)
    parser.add_argument("--ids",default="1,7,9,3,12")
    parser.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    parser.add_argument("--trace-dir",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    # The Rust projections accumulate BF16 products in FP32 without truncated
    # partial reductions. Keep the independent reference on the same contract.
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.tiny_from:
        tiny(args.model_dir,args.tiny_from,include_mtp=args.include_mtp)
    ids = [int(s) for s in args.ids.split(",")]
    if args.mtp_steps > 0:
        target_logits, tokens, draft_logits = mtp_reference(
            args.model_dir, ids, args.device, args.mtp_steps, args.trace_dir
        )
        args.output.write_bytes(target_logits.numpy().tobytes())
        for idx, d_logits in enumerate(draft_logits, start=1):
            path = args.output.with_name(f"{args.output.stem}.mtp{idx}{args.output.suffix}")
            path.write_bytes(d_logits.numpy().tobytes())
        print(json.dumps({
            "ids": ids,
            "target_token": tokens[0],
            "draft_tokens": tokens[1:],
            "target_max_logit": target_logits.max().item(),
            "draft_max_logits": [dl.max().item() for dl in draft_logits],
        }))
    else:
        logits = reference(args.model_dir,ids,args.device,args.trace_dir)
        args.output.write_bytes(logits.numpy().tobytes())
        print(json.dumps({"ids":ids,"argmax":logits.argmax().item(),"max_logit":logits.max().item()}))


if __name__ == "__main__":
    main()
