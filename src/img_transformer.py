import torch
import torch.nn.functional as F
import torch.nn as nn
import math


class LocalMultiHeadAttn2D(nn.Module):
    """Multi-head 2D local self-attention (Image Transformer, sec. 3.2).

    The image (color channels folded into the width axis) is split into
    non-overlapping rectangular query blocks of h_q x w_q positions. Every
    query attends to a memory block that extends its query block h_m rows up
    and w_m columns to the left and right. Blocks are generated in raster
    order and pixels inside a block in raster order, so a query may see:
    all memory rows above its block, positions in the block to its left, and
    positions inside its own block up to and including itself (inputs are
    already shifted right by one).
    """

    def __init__(self, d_model, n_heads, query_shape=(8, 32), memory_pad=(8, 8), dropout_rate=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "model dimension must be divisible by number of heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.h_q, self.w_q = query_shape
        self.h_m, self.w_m = memory_pad

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x, height, width):
        # x: [B, height*width, d_model] in raster order
        B, L, D = x.shape
        h_q, w_q, h_m, w_m = self.h_q, self.w_q, self.h_m, self.w_m

        x = x.view(B, height, width, D)

        # pad bottom/right so the image tiles exactly into query blocks
        pad_b = (h_q - height % h_q) % h_q
        pad_r = (w_q - width % w_q) % w_q
        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        H, W = height + pad_b, width + pad_r
        n_h, n_w = H // h_q, W // w_q
        n_blocks = n_h * n_w
        l_q = h_q * w_q
        k_h, k_w = h_q + h_m, w_q + 2 * w_m
        l_m = k_h * k_w

        # query blocks: [B, n_blocks, l_q, D]
        Q = (self.W_q(x)
             .view(B, n_h, h_q, n_w, w_q, D)
             .permute(0, 1, 3, 2, 4, 5)
             .reshape(B, n_blocks, l_q, D))

        def to_memory(t):
            # [B, H, W, D] -> one memory block per query block: [B, n_blocks, l_m, D]
            t = t.permute(0, 3, 1, 2)                       # [B, D, H, W]
            t = F.pad(t, (w_m, w_m, h_m, 0))
            t = F.unfold(t, (k_h, k_w), stride=(h_q, w_q))  # [B, D*l_m, n_blocks]
            return t.view(B, D, l_m, n_blocks).permute(0, 3, 2, 1)

        K = to_memory(self.W_k(x))
        V = to_memory(self.W_v(x))

        Q = Q.view(B, n_blocks, l_q, self.n_heads, self.d_k)
        K = K.view(B, n_blocks, l_m, self.n_heads, self.d_k)
        V = V.view(B, n_blocks, l_m, self.n_heads, self.d_k)

        scores = torch.einsum('bnqhd,bnkhd->bnhqk', Q, K) / math.sqrt(self.d_k)

        mask = self._mask(height, width, H, W, x.device)
        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(2), float('-inf'))

        attn = self.dropout(F.softmax(scores, dim=-1))

        out = torch.einsum('bnhqk,bnkhd->bnqhd', attn, V)

        # undo the blocking and drop the bottom/right padding
        out = (out.reshape(B, n_h, n_w, h_q, w_q, D)
                  .permute(0, 1, 3, 2, 4, 5)
                  .reshape(B, H, W, D)[:, :height, :width])

        return self.W_o(out.reshape(B, L, D))

    def _mask(self, height, width, H, W, device):
        h_q, w_q, h_m, w_m = self.h_q, self.w_q, self.h_m, self.w_m
        k_h, k_w = h_q + h_m, w_q + 2 * w_m
        l_q, l_m = h_q * w_q, k_h * k_w

        qr = torch.arange(h_q, device=device).repeat_interleave(w_q).view(l_q, 1)
        qc = torch.arange(w_q, device=device).repeat(h_q).view(l_q, 1)
        # memory coordinates relative to the query block's top-left corner
        mr = torch.arange(k_h, device=device).repeat_interleave(k_w).view(1, l_m) - h_m
        mc = torch.arange(k_w, device=device).repeat(k_h).view(1, l_m) - w_m

        above = mr < 0                                    # earlier block rows
        left = (mr >= 0) & (mc < 0)                       # block to the left
        in_block = ((mr >= 0) & (mc >= 0) & (mc < w_q)
                    & (mr * w_q + mc <= qr * w_q + qc))   # raster order inside the block
        causal = above | left | in_block                  # [l_q, l_m]

        # mask memory slots that fall outside the real image
        real = torch.zeros(1, 1, H, W, device=device)
        real[:, :, :height, :width] = 1.0
        real = F.pad(real, (w_m, w_m, h_m, 0))
        real = F.unfold(real, (k_h, k_w), stride=(h_q, w_q))   # [1, l_m, n_blocks]
        valid = real.squeeze(0).transpose(0, 1).bool()         # [n_blocks, l_m]

        mask = causal.unsqueeze(0) & valid.unsqueeze(1)        # [n_blocks, l_q, l_m]

        # every query may see itself, so padded queries (discarded later)
        # never end up with an all-masked softmax row
        self_slot = (qr.squeeze(1) + h_m) * k_w + (qc.squeeze(1) + w_m)
        mask[:, torch.arange(l_q, device=device), self_slot] = True

        return mask


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout_rate=0.1):
        super().__init__()
        self.Linear1 = nn.Linear(d_model, d_ff)
        self.Linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x):
        return self.Linear2(self.dropout(F.relu(self.Linear1(x))))


class PositionalEncoding2D(nn.Module):
    """Sinusoidal coordinate encodings (sec. 3.1): the first d/2 dimensions
    encode the pixel's row, the second d/2 its column-and-channel index."""

    def __init__(self, d_model, max_rows=256, max_cols_channels=256 * 3):
        super().__init__()
        d_half = d_model // 2
        self.register_buffer('row_pe', self._sinusoid(max_rows, d_half))
        self.register_buffer('col_pe', self._sinusoid(max_cols_channels, d_half))

    @staticmethod
    def _sinusoid(n_pos, d):
        pe = torch.zeros(n_pos, d)
        position = torch.arange(0, n_pos, dtype=torch.float).unsqueeze(1)
        exp_term = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000) / d))
        pe[:, 0::2] = torch.sin(position * exp_term)
        pe[:, 1::2] = torch.cos(position * exp_term)
        return pe

    def forward(self, x, height, width, channels):
        # x: [B, H*W*C, d_model], flattened in (row, col, channel) raster order
        pos = torch.arange(x.size(1), device=x.device)
        rows = pos // (width * channels)
        cols = pos % (width * channels)
        pe = torch.cat([self.row_pe[rows], self.col_pe[cols]], dim=-1)
        return x + pe.unsqueeze(0)


class DecoderLayer(nn.Module):
    def __init__(self, d_model, d_ff, n_heads, query_shape=(8, 32), memory_pad=(8, 8), dropout_rate=0.1):
        super().__init__()
        self.attn = LocalMultiHeadAttn2D(d_model, n_heads, query_shape, memory_pad, dropout_rate)
        self.ff = FeedForward(d_model, d_ff, dropout_rate)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x, height, width):
        x = self.norm1(x + self.dropout(self.attn(x, height, width)))
        x = self.norm2(x + self.dropout(self.ff(x)))
        return x


class ImageTransformer(nn.Module):
    """Decoder-only Image Transformer (Parmar et al., 2018) for autoregressive
    image generation. Every color channel of every pixel is one sequence
    position; its intensity in 0..255 is a discrete token. For attention, the
    image is treated as an [H, W*C] grid (channels folded into width).

    With 2D local attention, positions are generated in block-raster order:
    query blocks in raster order and, inside each block, pixels in raster
    order (sec. 3.2). The right-shift of the inputs and sampling both follow
    that order; the logits returned by forward() are still laid out in plain
    raster order, aligned with the flattened image."""


    def __init__(self, d_model=512, d_ff=2048, n_heads=8, n_layers=12,
                 query_shape=(8, 32), memory_pad=(8, 8),
                 max_rows=256, max_cols_channels=256 * 3, dropout_rate=0.1,n_intensities=256):
        super().__init__()
        self.d_model = d_model
        self.query_shape = query_shape
        self.NUM_INTENSITIES = n_intensities
        self.start_token = self.NUM_INTENSITIES  # extra id marking "before the first pixel"

        self.embeds = nn.Embedding(self.NUM_INTENSITIES + 1, d_model)
        self.pos_encode = PositionalEncoding2D(d_model, max_rows, max_cols_channels)

        self.layers = nn.ModuleList(
            DecoderLayer(d_model, d_ff, n_heads, query_shape, memory_pad, dropout_rate)
            for _ in range(n_layers)
        )
        self.fc_out = nn.Linear(d_model, self.NUM_INTENSITIES)
        self.dropout = nn.Dropout(dropout_rate)

    def _generation_order(self, height, width, device):
        """Block-raster permutation over the [height, width] grid:
        perm[s] = flat raster index of the position generated at step s."""
        h_q, w_q = self.query_shape
        H = math.ceil(height / h_q) * h_q
        W = math.ceil(width / w_q) * w_q

        r, c = torch.meshgrid(torch.arange(H, device=device),
                              torch.arange(W, device=device), indexing='ij')
        # sort by (block row, block col, raster position inside the block)
        key = (((r // h_q) * (W // w_q) + (c // w_q)) * (h_q * w_q)
               + (r % h_q) * w_q + (c % w_q))
        real = ((r < height) & (c < width)).flatten()
        order = torch.argsort(key.flatten())
        order = order[real[order]]                 # drop padded grid positions
        return (r * width + c).flatten()[order]    # step -> raster index

    def forward(self, images):
        """images: [B, H, W, C] integer intensities in 0..255.
        Returns logits [B, H*W*C, 256]; train with cross-entropy against the
        flattened image."""
        B, H, W, C = images.shape
        seq = images.reshape(B, -1).long()

        # shift right in block-raster generation order, so every position only
        # conditions on intensities generated before it
        perm = self._generation_order(H, W * C, images.device)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(perm.numel(), device=perm.device)

        start = torch.full((B, 1), self.start_token, dtype=torch.long, device=images.device)
        seq_gen = seq.gather(1, perm.unsqueeze(0).expand(B, -1))
        inp_gen = torch.cat([start, seq_gen[:, :-1]], dim=1)
        inp = inp_gen.gather(1, inv.unsqueeze(0).expand(B, -1))

        x = self.embeds(inp) * math.sqrt(self.d_model)
        x = self.dropout(self.pos_encode(x, H, W, C))

        for l in self.layers:
            x = l(x, H, W * C)

        return self.fc_out(x)

    @torch.no_grad()
    def sample(self, height, width, channels=3, batch_size=1, temperature=1.0, device=None):
        """Generate images intensity-by-intensity in block-raster order."""
        if device is None:
            device = self.embeds.weight.device
        was_training = self.training
        self.eval()

        images = torch.zeros(batch_size, height, width, channels, dtype=torch.long, device=device)
        flat = images.view(batch_size, -1)
        perm = self._generation_order(height, width * channels, device)
        for s in range(flat.size(1)):
            f = perm[s]
            logits = self.forward(images)[:, f] / temperature
            flat[:, f] = torch.multinomial(F.softmax(logits, dim=-1), 1).squeeze(-1)

        self.train(was_training)
        return images
