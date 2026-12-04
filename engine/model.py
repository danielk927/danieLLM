import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

def load_weights(model_id): # Returns dict[str, torch.Tensor]
    path = Path(snapshot_download(model_id, allow_patterns=["*.safetensors", "*.json"]))
    weights = {}
    for file in sorted(path.glob("*.safetensors")):
        with safe_open(file, "pt") as f:
            for k in f.keys(): 
                weights[k] = f.get_tensor(k).float()
    return weights

def load_config(model_id): # Returns contents of config.json as a Python dict
    path = Path(snapshot_download(model_id, allow_patterns=["*.safetensors", "*.json"]))
    with open(path / "config.json") as f: 
        return json.load(f)

def embed(ids, table): # [1, 5] token IDs -> [1, 5, 1024] embedding, 1 vector per token
    return table[ids]

def rms_norm(x, weight, eps): # Keeps every token's vector at a steady scale before attention/MLP 
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight

def linear(x, weight): 
    return x @ weight.T

# mlp of qwen3: h + down(silu(gate(norm(h)))* up(norm(h)))
# gate, up, down are all weight matrices from the model file
# silu (sigmoid linear unit) is a neural network activation function that multiplies an input by its own sigmoid value.
# activation functions introduce non-linearity so that the network can learn complex patterns rather than acting like a simple linear model
def mlp(x, w, p): # x: input, w: full weights dictionary, p: prefix string that picks out which layer's weights to use'
    gate = linear(x, w[p + "gate_proj.weight"])
    up = linear(x, w[p + "up_proj.weight"])
    return linear(F.silu(gate) * up, w[p + "down_proj.weight"])

# Attention computes tokens using dot products (q @ k), and so it doesn't care about where a token sits in a sentence. 
# However, the model needs to know the word order. RoPE rotates the q and k vectors by an angle that depends on the token's position. 
# 
def rope_cos_sin(seq_length, head_dim, theta, device=None):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()        
    freqs = torch.outer(pos, inv_freq)                        
    emb = torch.cat([freqs, freqs], dim=-1)                   
    return emb.cos(), emb.sin()

def rotate_half(x): 
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)

def apply_rope(x, cos, sin):
    return x * cos + rotate_half(x) * sin

def attention(x, w, p, cfg, cos, sin):  # p is prefix of string that says which layer's weights to use, cfg is configs of the model's settings
    B, T, _ = x.shape  # [1, 5, 1024]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    eps = cfg["rms_norm_eps"]

    q = linear(x, w[p + "q_proj.weight"]).view(B, T, n_heads, hd)

