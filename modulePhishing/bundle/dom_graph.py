"""Bounded static DOM trees and directional mean-message-passing GNN.

Inspired by GraphSAGE mean aggregation (Hamilton et al., NeurIPS 2017).
No page execution, fetched resources, learned node IDs or PyG dependency.
"""

from collections import deque
from urllib.parse import urlsplit, urljoin
import json
import math
import numpy as np
from bs4 import BeautifulSoup, Tag
import torch
from torch import nn

TAGS = (
    "[document] html head body title meta link style script noscript main section article "
    "header footer nav aside div span p a ul ol li table thead tbody tr td th form "
    "input button label select option textarea iframe img svg canvas video audio "
    "source h1 h2 h3 h4 br hr strong b em i small fieldset legend"
).split()
TAG_ID = {tag: i + 2 for i, tag in enumerate(TAGS)}
NODE_FEATURES = [
    "depth",
    "child_count",
    "direct_text_chars",
    "attribute_count",
    "has_href",
    "has_src",
    "has_action",
    "has_name",
    "has_id",
    "has_class",
    "password",
    "hidden",
    "external_href",
    "external_src",
    "external_action",
    "is_form_control",
]
GRAPH_KEYS = ("graph_tags", "graph_nodes", "graph_parent", "graph_mask")


def build_graph(url, html, settings):
    limit = settings.get("graph_max_nodes", 256)
    if limit < 2:
        raise ValueError("graph_max_nodes must be at least 2")
    tags = np.zeros(limit, dtype="int16")
    nodes = np.zeros((limit, len(NODE_FEATURES)), dtype="float16")
    parent = np.zeros(limit, dtype="int16")
    mask = np.zeros(limit, dtype="uint8")
    soup = BeautifulSoup(str(html or "")[:1000000], "lxml")
    # BFS retains an ancestor-closed subtree; limits are fixed before holdout.
    queue = deque([(soup, 0, 0)]) if str(html or "").strip() else deque()
    host = (urlsplit(str(url)).hostname or "").lower()

    def external(value):
        if not value:
            return 0.0
        try:
            parsed = urlsplit(urljoin(str(url), str(value)))
            return float(
                parsed.scheme in ("http", "https")
                and (parsed.hostname or "").lower() != host
            )
        except ValueError:
            return 0.0

    n = 0
    while queue and n < limit:
        node, par, depth = queue.popleft()
        tags[n] = TAG_ID.get(node.name, 1)
        parent[n] = par
        mask[n] = 1
        children = [x for x in node.children if isinstance(x, Tag)]
        attrs = node.attrs
        kind = str(attrs.get("type", "")).lower()
        direct_text = sum(len(str(x)) for x in node.children if not isinstance(x, Tag))
        nodes[n] = [
            min(depth, 64) / 64,
            math.log1p(len(children)) / 10,
            math.log1p(direct_text) / 14,
            math.log1p(len(attrs)) / 6,
            *[
                float(k in attrs)
                for k in ("href", "src", "action", "name", "id", "class")
            ],
            float(kind == "password"),
            float(kind == "hidden" or "hidden" in attrs),
            *[external(attrs.get(k)) for k in ("href", "src", "action")],
            float(node.name in ("input", "button", "select", "textarea")),
        ]
        # At most limit queued nodes: bounded traversal state even on huge pages.
        capacity = limit - n - 1 - len(queue)
        queue.extend((child, n, depth + 1) for child in children[: max(0, capacity)])
        n += 1
    total_nodes = 1 + len(soup.find_all(True)) if str(html or "").strip() else 0
    return dict(
        graph_tags=tags,
        graph_nodes=nodes,
        graph_parent=parent,
        graph_mask=mask,
        graph_total_nodes=total_nodes,
        graph_retained_nodes=n,
        graph_truncated=total_nodes > n,
    )


def attach_graphs(rows, lines, settings):
    wanted = {r["row_id"]: r for r in rows}
    seen = set()
    for line in lines:
        raw = json.loads(line)
        key = raw["row_id"]
        if key in wanted:
            if key in seen:
                raise ValueError("Duplicate raw HTML row: " + key)
            if raw["url"] != wanted[key]["url"]:
                raise ValueError("Raw HTML URL alignment mismatch")
            wanted[key]["_graph"] = build_graph(raw["url"], raw.get("html"), settings)
            seen.add(key)
    if seen != set(wanted):
        raise ValueError(
            "Missing raw HTML for DOM graph: " + str(len(set(wanted) - seen))
        )


def graph_arrays(rows, settings):
    graphs = []
    for row in rows:
        if "_graph" in row:
            graphs.append(row["_graph"])
        elif "html" in row or not row.get("dom_available", False):
            graphs.append(build_graph(row["url"], row.get("html"), settings))
        else:
            raise ValueError(
                "DOM GNN requires aligned raw HTML; processed statistics are insufficient"
            )
    return {key: np.stack([g[key] for g in graphs]) for key in GRAPH_KEYS}


class DOMGraphEncoder(nn.Module):
    def __init__(self, width, layers=3):
        super().__init__()
        self.tag = nn.Embedding(len(TAGS) + 2, 24, padding_idx=0)
        self.project = nn.Linear(24 + len(NODE_FEATURES), width)
        self.layers = nn.ModuleList(nn.Linear(3 * width, width) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(layers))
        self.output = nn.Sequential(
            nn.Linear(3 * width, width), nn.LayerNorm(width), nn.GELU()
        )

    def forward(self, tags, nodes, parent, mask):
        # Explicit float32 reductions avoid fp16 scatter sums on high-degree nodes.
        m = mask.unsqueeze(-1).float()
        x = (
            torch.nn.functional.gelu(
                self.project(torch.cat([self.tag(tags.long()), nodes.float()], -1))
            )
            * m
        )
        parents = parent.long().unsqueeze(-1).expand_as(x)
        edge_mask = m.clone()
        edge_mask[:, 0] = 0  # synthetic root has no parent edge
        for layer, norm in zip(self.layers, self.norms):
            xf = x.float()
            up = xf.gather(1, parents) * edge_mask
            children = torch.zeros_like(xf).scatter_add(1, parents, xf * edge_mask)
            counts = torch.zeros_like(m).scatter_add(
                1, parent.long().unsqueeze(-1), edge_mask
            )
            children = children / counts.clamp_min(1)
            x = (
                torch.nn.functional.gelu(
                    norm(layer(torch.cat([xf, up, children], -1)) + xf)
                )
                * m
            )
        mean = (x * m).sum(1) / m.sum(1).clamp_min(1)
        maximum = x.masked_fill(m == 0, -1e4).amax(1)
        maximum = torch.where(m.sum(1) > 0, maximum, torch.zeros_like(maximum))
        return self.output(torch.cat([x[:, 0], mean, maximum], -1)) * (m.sum(1) > 0)
