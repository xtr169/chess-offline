'''Canonical-board transformer with compact move heads and a WDL-anchored TD value.'''

import torch
from torch import nn
from torch.nn import functional as F


_BOARD_FIELDS = 9
_CONDITION_FIELDS = 6
_PREFIX = 2 + _CONDITION_FIELDS
_PROMOTIONS = 8 * 8 * 4


class _Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads = heads
        self.head_dim = d // heads
        self.attention_norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.project = nn.Linear(d, d)
        self.mlp_norm = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(approximate='tanh'), nn.Linear(4 * d, d)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens, bias):
        batch_size, length, width = tokens.shape
        packed = self.qkv(self.attention_norm(tokens))
        packed = packed.reshape(batch_size, length, 3, self.heads, self.head_dim)
        query, key, value = packed.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=bias.to(dtype=query.dtype),
            dropout_p=self.drop.p if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch_size, length, width)
        tokens = tokens + self.drop(self.project(attended))
        return tokens + self.drop(self.mlp(self.mlp_norm(tokens)))


class _MoveHead(nn.Module):
    '''Score directed square pairs without building a tensor of pair embeddings.'''

    def __init__(self, d, pair_dim, opponent=False):
        super().__init__()
        self.pair_dim = pair_dim
        self.scale = pair_dim ** -0.5
        self.opponent = opponent
        self.square = nn.Linear(d, 2 * pair_dim, bias=False)
        self.context = nn.Linear(d, 2 * pair_dim + _PROMOTIONS)

    def forward(self, squares, summary):
        sources, destinations = self.square(squares).chunk(2, dim=-1)
        source_ctx, dest_ctx, promotions = self.context(summary).split(
            (self.pair_dim, self.pair_dim, _PROMOTIONS), dim=-1
        )
        sources = sources + source_ctx.unsqueeze(1)
        destinations = destinations + dest_ctx.unsqueeze(1)
        pairs = torch.bmm(sources, destinations.transpose(1, 2)) * self.scale
        batch_size = squares.size(0)
        if self.opponent:
            pairs = pairs.reshape(batch_size, 8, 8, 8, 8).flip((1, 3))
            pairs = pairs.reshape(batch_size, 64, 64)
        promotions = promotions.reshape(batch_size, 8, 8, 4)
        promotions = promotions + pairs[:, 48:56, 56:64].unsqueeze(-1)
        return torch.cat((pairs.flatten(1), promotions.flatten(1)), dim=1)


class ChessNet(nn.Module):
    '''Eight prefix tokens (CLS, board metadata, six conditions) and 64 squares.

    Inputs are already in the mover's frame. The per-head relative board bias
    ties translations and file reflections, but distinguishes forward/backward.
    Absolute rank/file embeddings retain distinctions needed for castling. The
    bias is shared across layers and broadcast across the batch, not repeated.
    '''

    def __init__(self, d=32, layers=1, heads=4, dropout=0.1):
        super().__init__()
        if d < 1 or heads < 1 or layers < 1 or d % heads:
            raise ValueError('Require positive d, heads and layers, with d divisible by heads')
        if not 0.0 <= dropout <= 1.0:
            raise ValueError('dropout must be in [0, 1]')
        self.condition_dropout = dropout
        self.pieces = nn.Embedding(13, d)
        self.rank_embedding = nn.Parameter(torch.empty(8, 1, d))
        self.file_embedding = nn.Parameter(torch.empty(1, 8, d))
        self.cls_token = nn.Parameter(torch.empty(1, 1, d))
        self.rules = nn.Linear(_BOARD_FIELDS, d)
        self.condition_offset = nn.Parameter(torch.empty(_CONDITION_FIELDS, d))
        self.condition_slope = nn.Parameter(torch.empty(_CONDITION_FIELDS, d))
        for parameter in (
            self.pieces.weight, self.rank_embedding, self.file_embedding,
            self.cls_token, self.condition_offset, self.condition_slope,
        ):
            nn.init.normal_(parameter, std=0.02)

        squares = torch.arange(64)
        ranks, files = squares // 8, squares % 8
        rank_delta = ranks.unsqueeze(0) - ranks.unsqueeze(1)
        file_distance = (files.unsqueeze(0) - files.unsqueeze(1)).abs()
        self.register_buffer('square_offsets', (rank_delta + 7) * 8 + file_distance, persistent=False)
        self.square_bias = nn.Parameter(torch.zeros(heads, 15 * 8))
        self.blocks = nn.ModuleList(_Block(d, heads, dropout) for _ in range(layers))
        self.final_norm = nn.LayerNorm(d)
        self.policy_head = _MoveHead(d, d // heads)
        self.reply_head = _MoveHead(d, d // heads, opponent=True)
        self.wdl_head = nn.Linear(d, 3)
        self.remaining_head = nn.Linear(d, 1)
        self.material_head = nn.Linear(d, 3)
        self.value_residual = nn.Linear(d, 1)
        self.init_value_from_wdl()

    @torch.no_grad()
    def init_value_from_wdl(self):
        '''Start fresh TD training at clamped P(win) - P(loss), not at zero.

        Only the pre-tanh scalar residual is reset. This runs at construction;
        BC leaves the residual untouched. It can also be called after loading
        a pretrained WDL checkpoint, but should NOT be called on a TD resume.
        The WDL baseline in forward is detached, in contract order loss/draw/win.
        '''
        self.value_residual.weight.zero_()
        self.value_residual.bias.zero_()

    def _tokens(self, s, m):
        if s.ndim != 2 or s.size(1) != 64 or m.shape != (s.size(0), _BOARD_FIELDS + _CONDITION_FIELDS):
            raise ValueError('Expected squares (B,64) and metadata (B,15)')
        meta = m.to(dtype=self.rules.weight.dtype)
        rules = self.rules(meta[:, :_BOARD_FIELDS]).unsqueeze(1)
        conditions = meta[:, _BOARD_FIELDS:]
        if self.training and self.condition_dropout:
            missing = torch.rand((s.size(0), 1), device=meta.device) < self.condition_dropout
            conditions = conditions.masked_fill(missing, -1.0)
        conditions = torch.addcmul(self.condition_offset, conditions.unsqueeze(-1), self.condition_slope)
        position = (self.rank_embedding + self.file_embedding).reshape(64, -1)
        board = self.pieces(s.long()) + position
        cls = self.cls_token.to(dtype=rules.dtype).expand(s.size(0), -1, -1)
        return torch.cat((cls, rules, conditions.to(rules.dtype), board.to(rules.dtype)), dim=1)

    def forward(self, s, m):
        tokens = self._tokens(s, m)
        board_bias = self.square_bias[:, self.square_offsets].to(dtype=tokens.dtype)
        bias = F.pad(board_bias, (_PREFIX, 0, _PREFIX, 0)).unsqueeze(0)
        for block in self.blocks:
            tokens = block(tokens, bias)
        tokens = self.final_norm(tokens)
        summary, squares = tokens[:, 0], tokens[:, _PREFIX:]
        wdl = self.wdl_head(summary)
        with torch.no_grad():
            scores = wdl.float() if wdl.dtype in (torch.float16, torch.bfloat16) else wdl
            probabilities = scores.softmax(dim=-1)
            expectation = probabilities[:, 2] - probabilities[:, 0]
            baseline = expectation.clamp(-1.0 + 1e-6, 1.0 - 1e-6).atanh()
        residual = self.value_residual(summary).squeeze(-1)
        return {
            'logits': self.policy_head(squares, summary),
            'wdl': wdl,
            'value': (baseline + residual.to(baseline.dtype)).tanh(),
            'remaining': F.softplus(self.remaining_head(summary).squeeze(-1)),
            'reply': self.reply_head(squares, summary),
            'material': self.material_head(summary),
        }
