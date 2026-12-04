
from __future__ import annotations

import math
import warnings
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.vision_transformer import Block

try:                                    # timm >= 1.0
    from timm.layers import DropPath, Mlp
except ImportError:                     # timm < 0.9
    from timm.models.layers import DropPath, Mlp


# ===========================================================================
# 0. Wavelengths
# ===========================================================================
# HyperSL's positional encoding is (wave_nm - 400) / 10, i.e. it expects real
# per-band CENTRE WAVELENGTHS in nanometres. This module does not generate
# any: every wavelength vector comes from the calibrated per-sensor .npy files
# via config.wavelengths(), which validates count, units and range on load.
# (The linear placeholder table that used to live here has been removed.)


def clamp_below_400nm(wave: torch.Tensor, mode: str = "warn") -> torch.Tensor:
    """
    HyperSL was pretrained on a grid anchored at 400 nm; (w-400)/10 goes
    negative below that. Chikusei's calibrated grid starts at 362.59 nm, so
    its first few bands sit outside the pretraining support (the exact count
    is printed by preflight stage 4). mode='warn' reports and leaves them,
    mode='clamp' floors them at 400.
    """
    n_below = int((wave < 400.0).sum())
    if n_below:
        msg = f"{n_below} band(s) below 400 nm -> outside HyperSL's pretrained encoding range"
        if mode == "clamp":
            warnings.warn(msg + " -> clamped to 400 nm", stacklevel=2)
            return wave.clamp(min=400.0)
        warnings.warn(msg + " -> left as-is (negative positional argument)", stacklevel=2)
    return wave


# ===========================================================================
# 1. HyperSL encoder -- structure kept checkpoint-compatible
# ===========================================================================

class _Attention(nn.Module):
    """Verbatim from HyperSL engine/model.py. Returns (x, k, v)."""

    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None,
                 attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # MEMORY: upstream materialised an (N, heads, L, L) tensor here and kept it
        # for backward. SDPA computes softmax(qk^T * scale)v exactly, without it.
        x = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop.p if self.training else 0.0,
            scale=self.scale)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, k, v


class _TransformerEncoderLayer(nn.Module):
    """
    NOTE-1 (do NOT 'fix'): the residual line is

        x, k, v = self.attn(self.norm1(x))
        x = x + self.drop_path(x)          # <- doubles the attention output
                                           #    instead of adding the input

    With drop_path=Identity this is literally x <- 2*x. It looks wrong, and it
    is wrong as a residual, but the released checkpoint was pretrained with
    exactly this forward pass. Correcting it changes the function the weights
    were fitted to, so it stays. Flag it in the write-up as an upstream defect
    that must be preserved for weight compatibility, not as your bug.
    """

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = _Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                               qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio),
                       act_layer=act_layer, drop=drop)

    def forward(self, x):
        x, k, v = self.attn(self.norm1(x))
        x = x + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x, k, v


class HyperSLEncoder(nn.Module):
    """
    Encoder half of SpectralSharedEncoder. Decoder (corss_attn, decoder_blocks,
    norm1/norm2, decoder_layer) is dropped -- it only exists for the masked
    reconstruction objective.

    NOTE-2 (submodule layout): upstream builds `encoder_depth - 1` timm Blocks
    PLUS one `transformer_encoder_layer` as the final encoder layer. Both are
    reproduced here under the same attribute names, so a pretrained state_dict
    lands with no key surgery. The earlier isolated module used `encoder_depth`
    plain Blocks and no final layer -- that silently randomises one block and
    discards the pretrained last layer.

    `mask_token` is kept purely so checkpoint keys match; it is unused here.

    Preset sizes (from engine/classification.py):
        small : dim  256, encoder_depth  8, heads  8
        base  : dim  512, encoder_depth 24, heads 16
        large : dim 1024, encoder_depth 32, heads 32
        huge  : dim 2048, encoder_depth 48, heads 32
    The released checkpoint filename in the repo is `10_base_mask95_checkpoint.pt`
    -> confirm which preset your downloaded file actually is before choosing.
    """

    PRESETS = {
        "small": dict(embedding_dim=256,  encoder_depth=8,  num_heads=8),
        "base":  dict(embedding_dim=512,  encoder_depth=24, num_heads=16),
        "large": dict(embedding_dim=1024, encoder_depth=32, num_heads=32),
        "huge":  dict(embedding_dim=2048, encoder_depth=48, num_heads=32),
    }

    def __init__(self, embedding_dim=256, max_band=500, encoder_depth=8,
                 num_heads=8, mlp_ratio=4., norm_layer=nn.LayerNorm):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.max_band = max_band

        self.global_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        # requires_grad=False: this parameter exists ONLY so a pretrained
        # checkpoint's key names line up (see load_pretrained). Nothing in this
        # encoder-only forward pass reads it -- the decoder that consumed it was
        # stripped out. Left trainable, it sits in the optimizer forever and
        # never receives a gradient: exactly the failure verify_bridge_trains()
        # and verify_optimizer_wiring() exist to catch, and exactly what they
        # caught here.
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embedding_dim),
                                       requires_grad=False)  # key-compat only, unused

        self.embedding_layer_1 = nn.Sequential(
            nn.Conv1d(1, embedding_dim, 5, stride=1, padding='same'),
            nn.BatchNorm1d(embedding_dim), nn.GELU())
        self.embedding_layer_2 = nn.Sequential(
            nn.Conv1d(1, embedding_dim, 9, stride=1, padding='same'),
            nn.BatchNorm1d(embedding_dim), nn.GELU())
        self.embedding_layer_3 = nn.Sequential(
            nn.Conv1d(1, embedding_dim, 13, stride=1, padding='same'),
            nn.BatchNorm1d(embedding_dim), nn.GELU())
        self.embedding_layer_4 = nn.Sequential(
            nn.Conv1d(embedding_dim * 3, embedding_dim, 1, stride=1, padding='same'),
            nn.BatchNorm1d(embedding_dim), nn.GELU())

        self.div_term = nn.Parameter(
            torch.exp(torch.arange(0, embedding_dim, 2) * -(math.log(100.0) / embedding_dim)),
            requires_grad=False)
        # kept for key-compat; never materialised at (N, max_band, D). See NOTE-3.
        self.pe = nn.Parameter(torch.zeros(1, max_band, embedding_dim), requires_grad=False)

        self.encoder_blocks = nn.ModuleList([
            Block(embedding_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for _ in range(encoder_depth - 1)])
        self.transformer_encoder_layer = _TransformerEncoderLayer(
            embedding_dim, num_heads, mlp_ratio, qkv_bias=True, qk_scale=None,
            norm_layer=norm_layer)

        self.initialize_weights()

    @classmethod
    def from_preset(cls, size: str, **kw):
        return cls(**{**cls.PRESETS[size], **kw})

    # -- init ---------------------------------------------------------------
    def initialize_weights(self):
        nn.init.normal_(self.global_token, std=.02)
        nn.init.normal_(self.mask_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv1d):
            nn.init.kaiming_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    # -- pieces -------------------------------------------------------------
    def embedding(self, x):
        """(N, 1, C) -> (N, D, C)"""
        x1 = self.embedding_layer_1(x)
        x2 = self.embedding_layer_2(x)
        x3 = self.embedding_layer_3(x)
        return self.embedding_layer_4(torch.cat((x1, x2, x3), dim=1))

    def _pos_tokens(self, wave_scaled):
        """
        DEVIATION / NOTE-3 (memory, numerically identical):
        upstream does `self.pe.repeat(N,1,1)` -> an (N, max_band=500, D) tensor,
        writes into its first C rows, then slices back to C. For N = B*81 pixels
        and D=256 that allocates N*500*256*4 bytes -- 5.3 GB at B=128 -- of which
        (500-C)/500 is guaranteed zeros that get thrown away. `self.pe` is a
        frozen all-zeros buffer, so building the (N, C, D) tensor directly gives
        bit-identical values.
        wave_scaled: (N, C, 1)
        """
        N, C, _ = wave_scaled.shape
        D = self.embedding_dim
        pos = torch.zeros(N, C, D, device=wave_scaled.device, dtype=wave_scaled.dtype)
        pos[:, :, 0::2] = torch.sin(self.div_term * wave_scaled)
        pos[:, :, 1::2] = torch.cos(self.div_term * wave_scaled)
        return pos

    @staticmethod
    def random_masking(x, mask_ratio):
        N, L, D = x.shape
        len_keep = int(L * (1 - mask_ratio))
        noise = torch.rand(N, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x_masked, mask, ids_restore

    @staticmethod
    def aggregate(x):
        """global token + mean of the remaining tokens (ADD, not mean-of-all)."""
        return x[:, 0, :].unsqueeze(dim=1) + \
            nn.AdaptiveAvgPool1d(1)(x[:, 1:, :].transpose(2, 1)).transpose(2, 1)

    # -- forward ------------------------------------------------------------
    def _encode_flat(self, x_flat, wave_flat, mask_ratio):
        """x_flat (N,1,C), wave_flat (N,C) raw nm -> z (N,1,D)"""
        if x_flat.shape[-1] > self.max_band:
            raise ValueError(f"{x_flat.shape[-1]} bands > max_band={self.max_band}")

        x = self.embedding(x_flat).transpose(2, 1)            # (N, C, D)
        w = ((wave_flat - 400.) / 10.).unsqueeze(-1)          # (N, C, 1)
        x = x + self._pos_tokens(w)

        # DEVIATION / NOTE-4: at mask_ratio == 0, upstream's random_masking is a
        # pure permutation (len_keep == L). Every downstream op -- self-attention
        # and the mean in aggregate() -- is permutation-invariant once positional
        # encoding has already been added, so z is unchanged. Skipping it removes
        # an argsort + gather over an (N, C, D) tensor per call.
        if mask_ratio > 0:
            x, _, _ = self.random_masking(x, mask_ratio)

        x = torch.cat((self.global_token.expand(x.shape[0], -1, -1), x), dim=1)
        for blk in self.encoder_blocks:
            x = blk(x)
        x, _k, _v = self.transformer_encoder_layer(x)
        return self.aggregate(x)                              # (N, 1, D)

    def encode(self, x, wave, mask_ratio: float = 0.0, chunk_size: int | None = None):
        """
        x    : (B, 1, C) per-pixel  OR  (B, H, W, C) channel-LAST patch/scene
        wave : (C,) or (B, C), nanometres
        returns (N, 1, D) with N = B or B*H*W

        chunk_size splits the flattened pixel axis. Pixels never interact --
        attention runs over BANDS -- so chunking is mathematically exact,
        EXCEPT that the tokeniser's BatchNorm1d uses batch statistics in train
        mode. Chunked == unchunked only in .eval(). For frozen use that is what
        you want anyway; call .freeze().
        """
        shape = x.shape
        if wave.dim() == 1:
            wave = wave.unsqueeze(0).expand(shape[0], -1)

        if x.dim() == 3:
            x_flat, wave_flat = x, wave
        elif x.dim() == 4:
            x_flat = x.reshape(-1, 1, shape[-1])
            wave_flat = wave.unsqueeze(1).expand(-1, shape[1] * shape[2], -1).reshape(-1, shape[-1])
        else:
            raise ValueError("x must be (B,1,C) or (B,H,W,C)")

        wave_flat = wave_flat.to(x_flat.dtype)

        if chunk_size is None or x_flat.shape[0] <= chunk_size:
            return self._encode_flat(x_flat, wave_flat, mask_ratio)

        outs = [self._encode_flat(x_flat[i:i + chunk_size], wave_flat[i:i + chunk_size], mask_ratio)
                for i in range(0, x_flat.shape[0], chunk_size)]
        return torch.cat(outs, dim=0)

    def forward(self, x, wave, mask_ratio: float = 0.0, chunk_size=None):
        return self.encode(x, wave, mask_ratio, chunk_size)

    # -- utilities ----------------------------------------------------------
    def freeze(self):
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self

    def train(self, mode: bool = True):
        """If frozen, refuse to leave eval() -- otherwise a stray model.train()
        upstream silently re-enables BatchNorm running-stat updates."""
        if mode and not any(p.requires_grad for p in self.parameters()):
            return super().train(False)
        return super().train(mode)

    def load_pretrained(self, ckpt_path, verbose=True):
        """
        Handles the two wrappers the repo uses: an outer {'model': ...} dict and
        a DataParallel 'module.' prefix. Reports what did NOT load -- do not
        trust a silent strict=False.
        """
        ck = torch.load(ckpt_path, map_location="cpu")
        sd = ck.get("model", ck) if isinstance(ck, dict) else ck
        clean = OrderedDict()
        for k, v in sd.items():
            k = k[7:] if k.startswith("module.") else k
            clean[k] = v
        missing, unexpected = self.load_state_dict(clean, strict=False)
        decoder_keys = [k for k in unexpected
                        if k.startswith(("decoder", "corss_attn", "norm1", "norm2"))]
        real_unexpected = [k for k in unexpected if k not in decoder_keys]
        if verbose:
            print(f"[HyperSL] loaded {len(clean) - len(unexpected)}/{len(clean)} tensors")
            print(f"[HyperSL] dropped {len(decoder_keys)} decoder keys (expected)")
            if missing:
                print(f"[HyperSL] !! MISSING (left random): {missing[:12]}"
                      f"{' ...' if len(missing) > 12 else ''}")
            if real_unexpected:
                print(f"[HyperSL] !! UNEXPECTED (not decoder): {real_unexpected[:12]}"
                      f"{' ...' if len(real_unexpected) > 12 else ''}")
            if not missing and not real_unexpected:
                print("[HyperSL] clean load.")
        return missing, real_unexpected



def _sincos_1d(n, dim, device, dtype):
    """(n, dim) fixed sinusoidal table, Vaswani et al. 2017."""
    pos = torch.arange(n, device=device, dtype=torch.float32)
    omega = 1.0 / (10000.0 ** (torch.arange(dim // 2, device=device,
                                            dtype=torch.float32) / (dim / 2)))
    ang = pos[:, None] * omega[None, :]
    return torch.cat([ang.sin(), ang.cos()], dim=1).to(dtype)


def _sincos_2d(h, w, dim, device, dtype):
    """(h*w, dim): first half encodes the row, second half the column. Row-major,
    matching x.permute(0, 2, 3, 1).view(B, H*W, C) in SpaAttn."""
    eh = _sincos_1d(h, dim // 2, device, dtype)
    ew = _sincos_1d(w, dim // 2, device, dtype)
    return torch.cat([eh[:, None, :].expand(h, w, -1),
                      ew[None, :, :].expand(h, w, -1)], dim=-1).reshape(h * w, dim)


class _AttnMixer(nn.Module):


    def __init__(self, d_model, nhead=4, ff_mult=2):
        super().__init__()
        if d_model % nhead:
            raise ValueError(f"nhead={nhead} must divide d_model={d_model}")
        self.nhead = nhead
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_model * ff_mult), nn.GELU(),
                                nn.Linear(d_model * ff_mult, d_model))

    def _mix(self, x, pos):
        h = self.norm1(x if pos is None else x + pos)
        a, _ = self.attn(h, h, h, need_weights=False)
        
        return (a + self.ff(self.norm2(x + a))).contiguous()

    def forward(self, x, pos=None):
        # SpeAttn hands over B*P*P sequences (41k at B=512). Some CUDA attention
        # kernels put batch*heads on one grid axis, capped at 65535, so split
        # the sequence axis. Exact: sequences never interact, LayerNorm is per
        # token, and there is no BatchNorm here.
        cap = max(1, 65535 // self.nhead)
        if x.shape[0] <= cap:
            return self._mix(x, pos)
        return torch.cat([self._mix(x[i:i + cap], pos)
                          for i in range(0, x.shape[0], cap)], dim=0)


class SpaAttn(nn.Module):


    def __init__(self, channels, use_residual=True, group_num=4, use_proj=True,
                 nhead=4, ff_mult=2, use_pos=True):
        super().__init__()
        self.use_residual = use_residual
        self.use_proj = use_proj
        self.use_pos = use_pos
        self.attn = _AttnMixer(channels, nhead=nhead, ff_mult=ff_mult)
        if use_proj:
            self.proj = nn.Sequential(nn.GroupNorm(group_num, channels), nn.SiLU())

    def forward(self, x):
        x_re = x.permute(0, 2, 3, 1).contiguous()
        B, H, W, C = x_re.shape
        x_flat = x_re.view(B, -1, C)
        pos = _sincos_2d(H, W, C, x.device, x.dtype) if self.use_pos else None
        x_flat = self.attn(x_flat, pos)                      # <- the only changed line
        x_recon = x_flat.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        if self.use_proj:
            x_recon = self.proj(x_recon)
        return x_recon + x if self.use_residual else x_recon


class SpeAttn(nn.Module):


    def __init__(self, channels, token_num=8, use_residual=True, group_num=4,
                 nhead=4, ff_mult=2, use_pos=True):
        super().__init__()
        self.token_num = token_num
        self.use_residual = use_residual
        self.use_pos = use_pos
        self.group_channel_num = math.ceil(channels / token_num)
        self.channel_num = self.token_num * self.group_channel_num
        if self.channel_num != channels:
            warnings.warn(f"SpeAttn pads {channels} -> {self.channel_num} channels "
                          f"(token_num={token_num} does not divide channels); the "
                          f"residual add will then fail. Pick token_num | channels.",
                          stacklevel=2)
        self.attn = _AttnMixer(self.group_channel_num, nhead=nhead, ff_mult=ff_mult)
        self.proj = nn.Sequential(nn.GroupNorm(group_num, self.channel_num), nn.SiLU())

    def padding_feature(self, x):
        B, C, H, W = x.shape
        if C < self.channel_num:
            pad = torch.zeros((B, self.channel_num - C, H, W), device=x.device, dtype=x.dtype)
            return torch.cat([x, pad], dim=1)
        return x

    def forward(self, x):
        x_pad = self.padding_feature(x).permute(0, 2, 3, 1).contiguous()
        B, H, W, C_pad = x_pad.shape
        x_flat = x_pad.view(B * H * W, self.token_num, self.group_channel_num)
        pos = (_sincos_1d(self.token_num, self.group_channel_num, x.device, x.dtype)
               if self.use_pos else None)
        x_flat = self.attn(x_flat, pos)                      # <- the only changed line
        x_proj = self.proj(x_flat.view(B, H, W, C_pad).permute(0, 3, 1, 2).contiguous())
        return x + x_proj if self.use_residual else x_proj


class SpeAttnFeat(nn.Module):
    """
    SpeAttn WITHOUT channel grouping (SPE_TOKENS = 'feature'). Every one of a
    pixel's `channels` (128) features is one token, and the mixer attends over
    all 128 of them -- instead of over 8 groups of 16 as in SpeAttn.

        (B, C, H, W) -> (B*H*W, C, 1)            C tokens of one number each
                     -> tok_in  Linear(1, d)     (B*H*W, C, d)
                     -> _AttnMixer(d)  + 1-D sin/cos code over the C positions
                     -> tok_out Linear(d, 1)     (B*H*W, C, 1)
                     -> (B, C, H, W) -> GroupNorm + SiLU -> + x

    tok_in / tok_out are shared by all C tokens (as a ViT patch embedding is
    shared by all patches); the position code is what tells token i from
    token j. Everything after the mixer -- GroupNorm+SiLU and the single
    residual -- is SpeAttn's, unchanged, and like SpeAttn it is per pixel:
    tokens never cross pixels.

    Cost: the mixer sees C = 128 tokens of width d per pixel, against 8 of
    width 16 in SpeAttn -- 128*d/128 = d times the activations per pixel
    (16x at d = 16). Preflight stage 8b measures a real training step.
    """

    def __init__(self, channels, lift_dim=16, use_residual=True, group_num=4,
                 nhead=4, ff_mult=2, use_pos=True):
        super().__init__()
        self.channels = channels
        self.lift_dim = lift_dim
        self.use_residual = use_residual
        self.use_pos = use_pos
        self.tok_in = nn.Linear(1, lift_dim)
        self.attn = _AttnMixer(lift_dim, nhead=nhead, ff_mult=ff_mult)
        self.tok_out = nn.Linear(lift_dim, 1)
        self.proj = nn.Sequential(nn.GroupNorm(group_num, channels), nn.SiLU())

    def forward(self, x):
        B, C, H, W = x.shape
        t = self.tok_in(x.permute(0, 2, 3, 1).reshape(B * H * W, C, 1))   # (N, C, d)
        pos = (_sincos_1d(C, self.lift_dim, x.device, x.dtype)
               if self.use_pos else None)
        t = self.tok_out(self.attn(t, pos))                               # (N, C, 1)
        x_proj = self.proj(t.view(B, H, W, C).permute(0, 3, 1, 2).contiguous())
        return x + x_proj if self.use_residual else x_proj


class BothAttn(nn.Module):
   

    def __init__(self, channels, token_num, use_residual, group_num=4, use_att=True,
                 nhead=4, ff_mult=2, use_pos=True, spe_tokens='group', spe_lift_dim=16):
        super().__init__()
        if spe_tokens not in ('group', 'feature'):
            raise ValueError(f"spe_tokens must be 'group' or 'feature', got {spe_tokens!r}")
        self.use_att = use_att
        self.use_residual = use_residual
        self.spe_tokens = spe_tokens
        if use_att:
            self.weights = nn.Parameter(torch.ones(2) / 2)
            self.softmax = nn.Softmax(dim=0)
        self.spa_attn = SpaAttn(channels, use_residual=use_residual, group_num=group_num,
                                nhead=nhead, ff_mult=ff_mult, use_pos=use_pos)
        if spe_tokens == 'group':
            self.spe_attn = SpeAttn(channels, token_num=token_num, use_residual=use_residual,
                                    group_num=group_num, nhead=nhead, ff_mult=ff_mult,
                                    use_pos=use_pos)
        else:
            self.spe_attn = SpeAttnFeat(channels, lift_dim=spe_lift_dim,
                                        use_residual=use_residual, group_num=group_num,
                                        nhead=nhead, ff_mult=ff_mult, use_pos=use_pos)

    def forward(self, x):
        spa_x, spe_x = self.spa_attn(x), self.spe_attn(x)
        if self.use_att:
            w = self.softmax(self.weights)
            fusion = spa_x * w[0] + spe_x * w[1]
        else:
            fusion = spa_x + spe_x
        return fusion + x if self.use_residual else fusion


# ===========================================================================
# 3. The bridge
# ===========================================================================

class HSLTBridge(nn.Module):


    def __init__(self,
                 hypersl_dim: int = 256,
                 m_dim: int = 128,
                 encoder_depth: int = 8,
                 num_heads: int = 8,
                 max_band: int = 500,
                 num_stages: int = 3,
                 token_num: int = 8,
                 group_num: int = 4,
                 use_residual: bool = True,
                 use_att: bool = True,
                 chunk_size: int | None = 256,
                 readout: str = "none",
                 attn_heads: int = 4,
                 attn_ff_mult: int = 2,
                 attn_pos: bool = True,
                 spe_tokens: str = "group",
                 spe_lift_dim: int = 16):
        super().__init__()
        if spe_tokens not in ("group", "feature"):
            raise ValueError(f"spe_tokens must be 'group' or 'feature', got {spe_tokens!r}")
        if int(num_stages) < 1:
            raise ValueError(f"num_stages={num_stages}: need at least 1 stage")
        if spe_tokens == "group":
            if m_dim % attn_heads or (m_dim // token_num) % attn_heads:
                raise ValueError(f"attn_heads={attn_heads} must divide m_dim={m_dim} "
                                 f"and m_dim/token_num={m_dim // token_num}")
            if attn_pos and (m_dim % 4 or (m_dim // token_num) % 2):
                raise ValueError("sin/cos code needs m_dim % 4 == 0 and an even group width")
            if m_dim % token_num:
                raise ValueError(f"token_num={token_num} must divide m_dim={m_dim} "
                                 f"(else SpeAttn pads and the residual add fails). "
                                 f"For 128: 2,4,8,16,32,64.")
        else:
            if m_dim % attn_heads or spe_lift_dim % attn_heads:
                raise ValueError(f"attn_heads={attn_heads} must divide m_dim={m_dim} "
                                 f"(spatial) and spe_lift_dim={spe_lift_dim} (spectral)")
            if attn_pos and (m_dim % 4 or spe_lift_dim % 2):
                raise ValueError("sin/cos code needs m_dim % 4 == 0 and an even spe_lift_dim")
        self.backbone = "transformer"          # the only option; read by preflight
        self.num_stages = int(num_stages)
        self.spe_tokens = spe_tokens
        self.spe_lift_dim = int(spe_lift_dim) if spe_tokens == "feature" else None
        self.token_num = int(token_num) if spe_tokens == "group" else None
        if m_dim % group_num:
            raise ValueError(f"group_num={group_num} must divide m_dim={m_dim}")
        if readout not in ("none", "center", "avg"):
            raise ValueError("readout must be none|center|avg")

        self.readout = readout
        self.hypersl_dim, self.m_dim = hypersl_dim, m_dim

        self.encoder = HyperSLEncoder(embedding_dim=hypersl_dim, max_band=max_band,
                                      encoder_depth=encoder_depth, num_heads=num_heads)
        self.encoder.freeze()

        self.chunk_size = chunk_size
        self.proj = nn.Identity() if hypersl_dim == m_dim else \
            nn.Linear(hypersl_dim, m_dim)


        with torch.random.fork_rng(devices=[]):
            self.mamba = nn.Sequential(*[
                BothAttn(channels=m_dim, token_num=token_num,
                         use_residual=use_residual, group_num=group_num,
                         use_att=use_att, nhead=attn_heads, ff_mult=attn_ff_mult,
                         use_pos=attn_pos, spe_tokens=spe_tokens,
                         spe_lift_dim=spe_lift_dim)
                for _ in range(self.num_stages)])

    # -- stage A ------------------------------------------------------------
    def encode_patches(self, x_bchw, wave):
        """(B, C, P, P) -> (B, P, P, hypersl_dim). Channel-first in, last out."""
        B, C, H, W = x_bchw.shape
        x_last = x_bchw.permute(0, 2, 3, 1).contiguous()       # (B, P, P, C)
        z = self.encoder.encode(x_last, wave, mask_ratio=0.0, chunk_size=self.chunk_size)
        return z.view(B, H, W, self.hypersl_dim)

    @torch.no_grad()
    def encode_scene(self, cube_hwc, wave, chunk_size=None, device=None,
                     out_dtype=torch.float16, out_device='cpu', verbose=False):
        """
        Whole (already-padded) scene -> (H, W, hypersl_dim) cache.

        With 9x9 stride-1 patches each pixel appears in up to 81 patches, so
        per-patch encoding recomputes each spectrum ~81x. Encoding the scene
        once and gathering patches from the cache is 81x less HyperSL compute
        and removes the encoder from the training-step memory entirely.

        ONLY VALID WITH A FROZEN ENCODER, asserted below using the same
        predicate train() uses. There is deliberately no `encoder_trainable`
        attribute to check against -- that would be a second source of truth
        for an invariant requires_grad already expresses. If the encoder ever
        became trainable, every cached embedding would be stale the moment the
        optimizer stepped.

        The scene is NOT moved to the device in one piece: for a large cube
        (HanChuan is 1217x303x274) that is a ~400 MB fp32 H2D allocation before
        a single chunk is encoded. Transfer happens per chunk instead, and the
        result accumulates on `out_device` in `out_dtype` -- fp16/CPU by
        default, which is 12 MB for Indian Pines.
        """
        if any(p.requires_grad for p in self.encoder.parameters()):
            raise RuntimeError(
                "encode_scene() requires a frozen encoder: cached embeddings go "
                "stale the moment the encoder updates. Call bridge.encoder.freeze().")
        self.encoder.eval()

        if not torch.is_tensor(cube_hwc):
            cube_hwc = torch.as_tensor(cube_hwc)
        H, W, C = cube_hwc.shape
        dev = device or next(self.parameters()).device
        cs = chunk_size or self.chunk_size or 256
        wave = wave.to(dev)

        flat = cube_hwc.reshape(-1, 1, C)                 # left where it is
        n = flat.shape[0]
        out = torch.empty(n, self.hypersl_dim, dtype=out_dtype, device=out_device)
        for start in range(0, n, cs):
            xc = flat[start:start + cs].to(dev, non_blocking=True).float()
            zc = self.encoder.encode(xc, wave, mask_ratio=0.0, chunk_size=None)
            out[start:start + cs] = zc.reshape(-1, self.hypersl_dim).to(out_device, out_dtype)
            if verbose and (start // cs) % 20 == 0:
                print(f'\r  [scene] {min(start + cs, n)}/{n} px', end='', flush=True)
        if verbose:
            print(f'\r  [scene] {n}/{n} px -> ({H},{W},{self.hypersl_dim}) '
                  f'{out.numel() * out.element_size() / 1e6:.1f} MB')
        return out.view(H, W, self.hypersl_dim)

    # -- stage B ------------------------------------------------------------
    def forward_from_embeddings(self, e_bhwd):
        """(B, P, P, hypersl_dim) -> readout of (B, m_dim, P, P)."""
        x = self.proj(e_bhwd)                                  # (B,P,P,m_dim)
        x = x.permute(0, 3, 1, 2).contiguous()                 # (B,m_dim,P,P)
        x = self.mamba(x)
        if self.readout == "center":
            return x[:, :, x.shape[2] // 2, x.shape[3] // 2]   # (B, m_dim)
        if self.readout == "avg":
            return x.mean(dim=(2, 3))                          # (B, m_dim)
        return x                                               # (B, m_dim, P, P)

    def forward(self, x_bchw, wave):
        return self.forward_from_embeddings(self.encode_patches(x_bchw, wave))
