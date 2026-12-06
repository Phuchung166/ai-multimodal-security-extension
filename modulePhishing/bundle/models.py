"""Independent URL/Text/DOM models and feature fusion."""

import contextlib
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from common import URL_VOCAB
from dom_graph import DOMGraphEncoder, GRAPH_KEYS

MODES = {
    "url": (0,),
    "text": (1,),
    "dom": (2,),
    "dom_stats": (2,),
    "cross_attention_stats": (0, 1, 2),
    "url_text": (0, 1),
    "url_dom": (0, 2),
    "text_dom": (1, 2),
    "concat": (0, 1, 2),
    "gated": (0, 1, 2),
    "cross_attention": (0, 1, 2),
}


def transformers_api():
    # This is a text-only application. Ignore unrelated optional audio/vision
    # packages present in Kaggle's shared site-packages (Transformers 4.57.1).
    import transformers.utils.import_utils as optional

    optional._torchvision_available = False
    optional._librosa_available = False
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    return AutoConfig, AutoModel, AutoTokenizer


class ArrayDataset(Dataset):
    def __init__(self, arrays):
        self.arrays = arrays

    def __len__(self):
        return len(self.arrays["labels"])

    def __getitem__(self, index):
        return {
            k: torch.as_tensor(
                v[index].copy() if hasattr(v[index], "copy") else v[index]
            )
            for k, v in self.arrays.items()
        }



class Detector(nn.Module):
    def __init__(self, settings, variant, dom_dim, text_config=None, pretrained=None):
        super().__init__()
        self.settings, self.variant = settings, variant
        self.enabled = MODES[variant]
        self.fusion_kind = (
            "cross_attention" if variant == "cross_attention_stats" else variant
        )
        self.graph_dom = 2 in self.enabled and variant not in (
            "dom_stats",
            "cross_attention_stats",
        )
        h = settings["hidden_size"]
        self.text_encoder = None
        if 0 in self.enabled:
            self.url_embedding = nn.Embedding(len(URL_VOCAB) + 2, 32, padding_idx=0)
            self.url_convs = nn.ModuleList(
                [nn.Conv1d(32, 64, k, padding=k // 2) for k in (3, 5, 7)]
            )
            self.url_projection = nn.Sequential(
                nn.Linear(192, h), nn.LayerNorm(h), nn.GELU()
            )
        if 1 in self.enabled:
            AutoConfig, AutoModel, _ = transformers_api()
            if pretrained is not None:
                self.text_encoder = AutoModel.from_pretrained(
                    str(pretrained),
                    local_files_only=True,
                    use_safetensors=True,
                    attn_implementation="sdpa",
                )
            else:
                raw = dict(text_config)
                kind = raw.pop("model_type")
                self.text_encoder = AutoModel.from_config(
                    AutoConfig.for_model(kind, **raw)
                )
            self.text_projection = nn.Sequential(
                nn.Linear(self.text_encoder.config.hidden_size, h),
                nn.LayerNorm(h),
                nn.GELU(),
            )
        if 2 in self.enabled:
            self.dom_encoder = nn.Sequential(
                nn.Linear(dom_dim, 64),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(64, h),
                nn.LayerNorm(h),
            )
        if self.graph_dom:
            self.dom_encoder = DOMGraphEncoder(h, settings.get("graph_layers", 3))
        if self.fusion_kind in ("gated", "cross_attention"):
            self.gate = nn.Sequential(
                nn.Linear(3 * h + 3, h), nn.GELU(), nn.Linear(h, 3)
            )
        if self.fusion_kind == "cross_attention":
            self.attention = nn.MultiheadAttention(h, 4, dropout=0.1, batch_first=True)
            self.attention_norm = nn.LayerNorm(h)
            self.modality_identity = nn.Parameter(torch.zeros(1, 3, h))
            nn.init.normal_(self.modality_identity, std=0.02)
        width = (
            (3 * h + 3) if variant in ("concat", "url", "text", "dom", "dom_stats", "url_text", "url_dom", "text_dom", "gated") else h
        )
        self.fusion = nn.Sequential(
            nn.Linear(width, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.2)
        )
        self.classifier = nn.Linear(h, 1)

    def forward(
        self,
        url,
        input_ids,
        attention_mask,
        dom,
        availability,
        inputs_embeds=None,
        graph_tags=None,
        graph_nodes=None,
        graph_parent=None,
        graph_mask=None,
    ):
        h = self.settings["hidden_size"]
        parts = [torch.zeros((url.shape[0], h), device=url.device) for _ in range(3)]
        available = availability.clone().float()
        for i in set(range(3)) - set(self.enabled):
            available[:, i] = 0
        if self.training and len(self.enabled) > 1:
            available[:, 1:] *= (
                torch.rand_like(available[:, 1:]) >= self.settings["modality_dropout"]
            ).float()
        if 0 in self.enabled:
            x = self.url_embedding(url.long()).transpose(1, 2)
            mask = (url != 0).unsqueeze(1)
            pooled = [
                torch.relu(layer(x)).masked_fill(~mask, -1e4).amax(-1)
                for layer in self.url_convs
            ]
            parts[0] = self.url_projection(torch.cat(pooled, -1))
        if 1 in self.enabled:
            frozen = (
                not any(p.requires_grad for p in self.text_encoder.parameters())
                and inputs_embeds is None
            )
            with torch.no_grad() if frozen else contextlib.nullcontext():
                arguments = dict(attention_mask=attention_mask.long())
                (
                    arguments.update(inputs_embeds=inputs_embeds)
                    if inputs_embeds is not None
                    else arguments.update(input_ids=input_ids.long())
                )
                x = self.text_encoder(**arguments).last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(x.dtype)
            parts[1] = self.text_projection(
                (x * mask).sum(1) / mask.sum(1).clamp_min(1)
            )
        if 2 in self.enabled:
            if self.graph_dom:
                if graph_tags is None:
                    raise ValueError("DOM GNN graph tensors missing")
                parts[2] = self.dom_encoder(
                    graph_tags, graph_nodes, graph_parent, graph_mask
                )
                available[:, 2] *= graph_mask.any(-1).float()
            else:
                parts[2] = self.dom_encoder(dom.float())
        z = torch.stack(parts, 1) * available.unsqueeze(-1)
        if self.fusion_kind in ("gated", "cross_attention"):
            scores = self.gate(torch.cat([z.flatten(1), available], -1))
            weights = (
                torch.softmax(scores.masked_fill(available == 0, -1e4), -1) * available
            )
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
            if self.fusion_kind == "cross_attention":
                tokens = z + self.modality_identity
                interactions = []
                for i in range(3):
                    others = [j for j in range(3) if j != i]
                    memory = tokens[:, others].clone()
                    present = available[:, others].clone()
                    # Q is one modality, K/V are the other modalities.
                    # With no observed peer, use that modality's own token.
                    no_peer = present.sum(-1) == 0
                    memory[no_peer, 0] = tokens[no_peer, i]
                    present[no_peer, 0] = 1
                    value, _ = self.attention(
                        tokens[:, i : i + 1],
                        memory,
                        memory,
                        key_padding_mask=present == 0,
                        need_weights=False,
                    )
                    interactions.append(value)
                attended = torch.cat(interactions, dim=1)
                feature = (
                    self.attention_norm(tokens + attended) * weights.unsqueeze(-1)
                ).sum(1)
            else:
                feature = torch.cat(
                    [(z * weights.unsqueeze(-1)).flatten(1), available], -1
                )
        elif self.variant in ("concat", "url", "text", "dom", "dom_stats", "url_text", "url_dom", "text_dom"):
            feature = torch.cat([z.flatten(1), available], -1)
        else:
            feature = z[:, self.enabled[0]]
        embedding = self.fusion(feature)
        return dict(logits=self.classifier(embedding).squeeze(-1), embedding=embedding)


def forward_batch(model, batch):
    return model(
        **{
            k: batch[k]
            for k in (
                "url",
                "input_ids",
                "attention_mask",
                "dom",
                "availability",
                *GRAPH_KEYS,
            )
            if k in batch
        }
    )



def load_detector(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = Detector(
        checkpoint["settings"],
        checkpoint["variant"],
        checkpoint["dom_dim"],
        checkpoint.get("text_config"),
    )
    model.load_state_dict(checkpoint["state"])
    return model.to(device).eval(), checkpoint
