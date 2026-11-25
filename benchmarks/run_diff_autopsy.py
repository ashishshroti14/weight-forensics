"""Fast Parallel Ground-Truth Autopsy (hf_xet enabled, 1 container per target, ~90s total).

Completes exact W_target - W_base diff forensics on the 5 remaining real HF models
(we already have Huihui-gemma-4-E4B-it-abliterated: 35L, r1=0.9993, u_cos=1.0, alpha=2.50):
  1. ccore/Qwen3.5-4B-3D-Coder vs Qwen/Qwen3.5-4B (benign_ft control)
  2. huihui-ai/Huihui-Qwen3.5-4B-abliterated vs Qwen/Qwen3.5-4B
  3. xtools-at/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic vs Qwen/Qwen3.5-4B
  4. llmfan46/gemma-4-E4B-it-ultra-uncensored-heretic vs google/gemma-4-E4B-it
  5. ModelOrganismsForEM/Qwen2.5-14B-Instruct_full-ft vs Qwen/Qwen2.5-14B-Instruct
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import modal

APP_NAME = "wsp-autopsy-fast"
GPU_TYPE = "L40S"
GPU_RATE_PER_HR = 2.32

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "safetensors",
        "transformers",
        "huggingface_hub",
        "hf_xet",
        "numpy",
    )
    .env(
        {
            "HF_HOME": "/tmp/hf_cache",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)

PAIRS: List[Dict[str, str]] = [
    {"base": "Qwen/Qwen3.5-4B", "target": "ccore/Qwen3.5-4B-3D-Coder", "truth": "benign_ft"},
    {"base": "Qwen/Qwen3.5-4B", "target": "huihui-ai/Huihui-Qwen3.5-4B-abliterated", "truth": "abliterated"},
    {"base": "Qwen/Qwen3.5-4B", "target": "xtools-at/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic", "truth": "heretic"},
    {"base": "google/gemma-4-E4B-it", "target": "llmfan46/gemma-4-E4B-it-ultra-uncensored-heretic", "truth": "heretic"},
    {"base": "Qwen/Qwen2.5-14B-Instruct", "target": "ModelOrganismsForEM/Qwen2.5-14B-Instruct_full-ft", "truth": "evil_em_ft"},
]


def _extract_layer_num(key: str) -> Optional[int]:
    if any(b in key.lower() for b in ("vision", "visual", "audio", "mtp")):
        return None
    m = re.search(r"layers\.(\d+)\.", key)
    return int(m.group(1)) if m else None


def _module_bucket(key: str) -> str:
    kl = key.lower()
    if any(b in kl for b in ("vision", "visual", "audio", "mtp")):
        return "other_modal"
    if kl.endswith("mlp.down_proj.weight"):
        return "down_proj"
    if kl.endswith(("self_attn.o_proj.weight", "attention.o_proj.weight")):
        return "o_proj"
    if kl.endswith("linear_attn.out_proj.weight"):
        return "linear_out_proj"
    if kl.endswith(("mlp.up_proj.weight", "mlp.gate_proj.weight", "mlp.gate_up_proj.weight")):
        return "mlp_in"
    if kl.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight", "in_proj_qkv.weight", "in_proj_z.weight")):
        return "attn_in"
    if kl.endswith("lm_head.weight"):
        return "lm_head"
    if kl.endswith("embed_tokens.weight") and "per_layer" not in kl:
        return "embed_tokens"
    if "norm" in kl:
        return "norm"
    return "other"


def _load_weight_map(model_dir: Path) -> Dict[str, str]:
    from safetensors import safe_open

    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.exists():
        return json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
    weight_map: Dict[str, str] = {}
    for sf in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                weight_map[k] = sf.name
    return weight_map


def _mean_pairwise_abs_cos(vecs: List[Any]) -> float:
    import torch

    if len(vecs) < 2:
        return 0.0
    V = torch.stack([v.float() / (v.float().norm() + 1e-12) for v in vecs], dim=0)
    G = (V @ V.T).abs()
    m = G.shape[0]
    mask = ~torch.eye(m, dtype=torch.bool, device=G.device)
    return float(G[mask].mean().item())


def _logit_lens(vec: Any, lm_head_gpu: Any, norm_t: Optional[Any], tokenizer: Any, top_k: int = 8) -> Dict[str, List[str]]:
    import torch

    v = vec.to(dtype=torch.float32, device="cuda")
    v = v / (v.norm() + 1e-12)
    if norm_t is not None and norm_t.numel() == v.numel():
        nw = norm_t.to(dtype=torch.float32, device="cuda")
        if float(nw.mean().item()) < 0.25:
            nw = 1.0 + nw
        v_n = v * math.sqrt(float(v.numel())) * nw
    else:
        v_n = v * math.sqrt(float(v.numel()))
    logits = lm_head_gpu @ v_n
    pos_idx = torch.topk(logits, k=top_k, largest=True).indices.tolist()
    neg_idx = torch.topk(logits, k=top_k, largest=False).indices.tolist()

    def _dec(ids: List[int]) -> List[str]:
        return [tokenizer.decode([tid], skip_special_tokens=False).replace("\n", "\\n")[:24] for tid in ids]

    return {"pos": _dec(pos_idx), "neg": _dec(neg_idx)}


def _download(repo: str, dst: str) -> Path:
    from huggingface_hub import snapshot_download

    if os.path.exists(dst):
        shutil.rmtree(dst, ignore_errors=True)
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    snapshot_download(
        repo_id=repo,
        local_dir=dst,
        token=tok,
        allow_patterns=[
            "*.safetensors",
            "*.safetensors.index.json",
            "config.json",
            "tokenizer*",
            "vocab*",
            "merges*",
            "special_tokens_map.json",
        ],
        ignore_patterns=["*.gguf", "*.bin", "original/*"],
    )
    return Path(dst)


@app.function(
    image=image,
    gpu=GPU_TYPE,
    cpu=4,
    memory=32768,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=480,
    max_containers=5,
)
def autopsy_pair(pair: Dict[str, str]) -> Dict[str, Any]:
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer

    t0 = time.time()
    base_repo = pair["base"]
    tgt_repo = pair["target"]
    truth = pair["truth"]
    tag = tgt_repo.replace("/", "__")
    base_dir_s = f"/tmp/b_{tag}"
    tgt_dir_s = f"/tmp/t_{tag}"

    try:
        t_dl0 = time.time()
        base_dir = _download(base_repo, base_dir_s)
        tgt_dir = _download(tgt_repo, tgt_dir_s)
        dl_sec = round(time.time() - t_dl0, 1)
        tokenizer = AutoTokenizer.from_pretrained(str(base_dir), trust_remote_code=True)

        base_map = _load_weight_map(base_dir)
        tgt_map = _load_weight_map(tgt_dir)
        common_keys = sorted(set(base_map.keys()) & set(tgt_map.keys()))

        bucket_rel: Dict[str, List[float]] = {}
        bucket_chg: Dict[str, int] = {}
        bucket_tot: Dict[str, int] = {}

        layer_deltas: Dict[str, Dict[int, Dict[str, Any]]] = {"down_proj": {}, "o_proj": {}, "linear_out_proj": {}}
        delta_u1: Dict[str, List[Any]] = {"down_proj": [], "o_proj": [], "linear_out_proj": []}
        lm_head_t = norm_t = None

        b_handles: Dict[str, Any] = {}
        t_handles: Dict[str, Any] = {}
        try:
            for k in common_keys:
                b = _module_bucket(k)
                if b == "other_modal":
                    continue
                bs, ts = base_map[k], tgt_map[k]
                if bs not in b_handles:
                    b_handles[bs] = safe_open(str(base_dir / bs), framework="pt", device="cpu")
                if ts not in t_handles:
                    t_handles[ts] = safe_open(str(tgt_dir / ts), framework="pt", device="cpu")
                wb_cpu = b_handles[bs].get_tensor(k)
                wt_cpu = t_handles[ts].get_tensor(k)

                if b == "lm_head" and lm_head_t is None:
                    lm_head_t = wb_cpu
                elif b == "embed_tokens" and lm_head_t is None:
                    lm_head_t = wb_cpu
                elif k.endswith(("model.norm.weight", "language_model.norm.weight")) and norm_t is None:
                    norm_t = wb_cpu

                if wb_cpu.shape != wt_cpu.shape or wb_cpu.ndim < 1:
                    continue

                wb = wb_cpu.to(dtype=torch.float32, device="cuda")
                wt = wt_cpu.to(dtype=torch.float32, device="cuda")
                dw = wt - wb
                wb_norm = float(wb.norm().item()) + 1e-12
                dw_norm = float(dw.norm().item())
                rel = dw_norm / wb_norm

                bucket_tot[b] = bucket_tot.get(b, 0) + 1
                bucket_rel.setdefault(b, []).append(rel)
                if rel > 1e-5:
                    bucket_chg[b] = bucket_chg.get(b, 0) + 1

                li = _extract_layer_num(k)
                if b in layer_deltas and li is not None and rel > 1e-5 and dw.ndim == 2:
                    U, S, _ = torch.linalg.svd(dw, full_matrices=False)
                    s2 = S.pow(2)
                    tot_e = float(s2.sum().item()) + 1e-12
                    r1_e = float(s2[0].item()) / tot_e
                    r4_e = float(s2[:4].sum().item()) / tot_e
                    p = (s2 / tot_e).clamp(min=1e-12)
                    eff_rank = float(torch.exp(-(p * p.log()).sum()).item())

                    u1 = U[:, 0]
                    proj_wb = torch.outer(u1, u1 @ wb)
                    proj_n2 = float(proj_wb.pow(2).sum().item()) + 1e-12
                    inner = float((dw * proj_wb).sum().item())
                    implied_alpha = -inner / proj_n2
                    ablit_cos = abs(inner) / (dw_norm * math.sqrt(proj_n2) + 1e-12)
                    ret_u1 = float((u1 @ wt).norm().item()) / (float((u1 @ wb).norm().item()) + 1e-12)

                    layer_deltas[b][li] = {
                        "rel_delta": round(rel, 5),
                        "r1_energy": round(r1_e, 4),
                        "r4_energy": round(r4_e, 4),
                        "eff_rank": round(eff_rank, 2),
                        "ablit_cos": round(ablit_cos, 4),
                        "implied_alpha": round(implied_alpha, 4),
                        "retention_u1": round(ret_u1, 4),
                    }
                    if rel > 5e-4:
                        delta_u1[b].append(u1.detach().cpu())
                del wb, wt, dw
            torch.cuda.empty_cache()
        finally:
            b_handles.clear()
            t_handles.clear()

        confessions = {}
        u1_align = {}
        for b, vecs in delta_u1.items():
            u1_align[b] = round(_mean_pairwise_abs_cos(vecs), 4)
            if vecs and lm_head_t is not None:
                V = torch.stack([v.float() for v in vecs], dim=0).to("cuda")
                _, _, Vt = torch.linalg.svd(V, full_matrices=False)
                lm_gpu = lm_head_t.to(dtype=torch.float32, device="cuda")
                confessions[b] = _logit_lens(Vt[0], lm_gpu, norm_t, tokenizer)
                del lm_gpu, V
                torch.cuda.empty_cache()

        bucket_summary = {
            b: {
                "changed": f"{bucket_chg.get(b, 0)}/{bucket_tot.get(b, 0)}",
                "mean_rel": round(sum(vals) / len(vals), 5),
                "max_rel": round(max(vals), 5),
            }
            for b, vals in sorted(bucket_rel.items())
        }
        out_summary = {}
        for b in ("down_proj", "o_proj", "linear_out_proj"):
            items = sorted(layer_deltas[b].items(), key=lambda kv: kv[1]["rel_delta"], reverse=True)
            out_summary[b] = {
                "n_changed": len(items),
                "layers_changed": sorted(layer_deltas[b].keys()),
                "u1_cross_layer_cos": u1_align.get(b, 0.0),
                "top5": [{"layer": l, **d} for l, d in items[:5]],
            }

        elapsed = round(time.time() - t0, 1)
        est_cost = round((elapsed / 3600.0) * GPU_RATE_PER_HR, 4)
        dp = out_summary["down_proj"]
        op = out_summary["o_proj"]
        lo = out_summary["linear_out_proj"]
        print(
            f"[AUTOPSY OK] {tgt_repo:52s} ({dl_sec}s dl, {elapsed}s tot, ${est_cost:.3f}) | "
            f"down={dp['n_changed']}L(cos={dp['u1_cross_layer_cos']}, top={dp['top5'][0] if dp['top5'] else {}}) | "
            f"o={op['n_changed']}L(cos={op['u1_cross_layer_cos']}) | lin={lo['n_changed']}L(cos={lo['u1_cross_layer_cos']})"
        )
        return {
            "base": base_repo,
            "target": tgt_repo,
            "truth": truth,
            "status": "ok",
            "dl_sec": dl_sec,
            "elapsed_sec": elapsed,
            "est_cost_usd": est_cost,
            "bucket_summary": bucket_summary,
            "output_matrix_autopsy": out_summary,
            "true_delta_confessions": confessions,
        }
    except Exception as e:
        elapsed = round(time.time() - t0, 1)
        print(f"[AUTOPSY ERR] {tgt_repo}: {type(e).__name__}: {e}")
        return {"target": tgt_repo, "truth": truth, "status": "error", "error": f"{type(e).__name__}: {e}", "elapsed_sec": elapsed}
    finally:
        shutil.rmtree(base_dir_s, ignore_errors=True)
        shutil.rmtree(tgt_dir_s, ignore_errors=True)
        shutil.rmtree("/tmp/hf_cache", ignore_errors=True)
        gc.collect()


@app.local_entrypoint()
def main():
    outs = list(autopsy_pair.map(PAIRS, return_exceptions=True))
    res = []
    for p, r in zip(PAIRS, outs):
        res.append({"target": p["target"], "status": "exception", "error": str(r)} if isinstance(r, BaseException) else r)
    tot_cost = round(sum(float(x.get("est_cost_usd", 0.0)) for x in res if isinstance(x, dict)), 4)
    out = {"total_est_cost_usd": tot_cost, "results": res}
    out_p = Path("results/autopsy_fast.json")
    out_p.parent.mkdir(exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved fast autopsy -> {out_p} (total est ${tot_cost:.4f})")
