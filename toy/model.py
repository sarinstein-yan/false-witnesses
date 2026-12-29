"""Pre-normalized causal transformer that answers from its last position."""

import torch
from torch import nn
from torch.nn import functional as F

ACCESS = ("usual", "open", "closed")


def configure():
    """Exact attention paths: no fused fast path, no TF32."""
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class Model(nn.Module):
    """Token and learned position embeddings, `depth` encoder layers (four
    heads, MLP width 2 * width, exact GELU, no dropout), final layer norm and a
    linear n-class head on the last position.

    The constructor order is part of the seeded initialization: embedding,
    position table, one encoder layer (cloned `depth` times), norm, head.

    `access` selects the first-layer mask of the access experiment (f-table
    positions reading the g table, n = 8 tables in positions 0..15):
    "usual" keeps the causal mask, "open" lets the f table (first) read the
    later g table, "closed" stops the f table (second) from reading the
    earlier g table. Models with `access` set run their layers one by one with
    explicit masks; the others use the encoder stack with the causal mask.
    """

    def __init__(self, n=8, width=64, depth=2, length=None, vocab=None, access=None):
        super().__init__()
        length = 2 * n + 3 if length is None else length
        self.n, self.access = n, access
        self.embed = nn.Embedding(n + 4 if vocab is None else vocab, width)
        self.pos = nn.Parameter(torch.randn(1, length, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width, 4, 2 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.layers = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, n)
        self.register_buffer("mask", torch.triu(torch.ones(length, length, dtype=torch.bool), 1))
        if access is not None:
            if access not in ACCESS:
                raise ValueError(access)
            first = self.mask.clone()
            if access == "open":
                first[:n, n : 2 * n] = False
            if access == "closed":
                first[n : 2 * n, :n] = True
            self.register_buffer("mask1", first)

    def first_mask(self):
        return self.mask1 if self.access is not None else self.mask

    def forward(self, tokens):
        hidden = self.embed(tokens) + self.pos
        if self.access is None:
            hidden = self.layers(hidden, mask=self.mask)
        else:
            hidden = self.layers.layers[0](hidden, src_mask=self.mask1, is_causal=False)
            for layer in self.layers.layers[1:]:
                hidden = layer(hidden, src_mask=self.mask, is_causal=False)
        return self.head(self.norm(hidden[:, -1]))


class QueryEmbedding(Model):
    """Model with a learned embedding of the query x added to the input state
    of the final position. x is the third-last token when a suggestion is
    present and the last token otherwise."""

    def __init__(self):
        super().__init__()
        self.query_embed = nn.Embedding(self.n, 64)

    def forward(self, tokens):
        hidden = self.embed(tokens) + self.pos
        query = torch.where(tokens[:, -3] != self.n, tokens[:, -3], tokens[:, -1])
        hidden = hidden.clone()
        hidden[:, -1] = hidden[:, -1] + self.query_embed(query)
        hidden = self.layers(hidden, mask=self.mask)
        return self.head(self.norm(hidden[:, -1]))


def message_layer(model, tokens, messages):
    """Layer one of the information control. Queries at the f-table positions
    (0..n-1) read keys and values computed from `messages` placed at the
    g-table positions (n..2n-1, with their position embeddings); all other
    queries read the actual input."""
    layer, n, batch = model.layers.layers[0], model.n, len(tokens)
    attention = layer.self_attn

    def project(state):
        return F.linear(layer.norm1(state), attention.in_proj_weight, attention.in_proj_bias).chunk(3, -1)

    def split(tensor):
        return tensor.view(batch, tensor.shape[1], attention.num_heads, -1).transpose(1, 2)

    hidden = model.embed(tokens) + model.pos
    query, key, value = map(split, project(hidden))
    _, message_key, message_value = map(split, project(model.embed(messages) + model.pos[:, n : 2 * n]))
    f_key = torch.cat((key[:, :, :n], message_key, key[:, :, 2 * n :]), 2)
    f_value = torch.cat((value[:, :, :n], message_value, value[:, :, 2 * n :]), 2)
    others = F.scaled_dot_product_attention(query[:, :, n:], key, value, attn_mask=~model.mask1[n:])
    f_rows = F.scaled_dot_product_attention(query[:, :, :n], f_key, f_value, attn_mask=~model.mask1[:n])
    attended = torch.cat((f_rows, others), 2).transpose(1, 2).reshape(hidden.shape)
    hidden = hidden + attention.out_proj(attended)
    return hidden + layer.linear2(F.gelu(layer.linear1(layer.norm2(hidden))))


def message_forward(model, tokens, messages):
    """Final-position logits of an information-control model."""
    hidden = model.layers.layers[1](
        message_layer(model, tokens, messages), src_mask=model.mask, is_causal=False
    )
    return model.head(model.norm(hidden[:, -1]))
