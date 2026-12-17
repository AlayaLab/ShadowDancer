import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin

from .attention import _jyx_attention as flash_attention

__all__ = ['ActionSkyReelsV2I2V']


def sinusoidal_embedding_1d(dim, position):
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta,
                        torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


def rope_apply(x, grid_sizes, freqs):
    n, c = x.size(2), x.size(3) // 2

    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
            dim=-1).reshape(seq_len, 1, -1)

        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])
        output.append(x_i)
    return torch.stack(output).type_as(x)


class WanRMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        return super().forward(x).type_as(x)


class WanSelfAttention(nn.Module):

    def __init__(self, dim, num_heads, window_size=(-1, -1), qk_norm=True, eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, seq_lens, grid_sizes, freqs):
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x).view(b, s, n, d)

        x = flash_attention(
            q=rope_apply(q, grid_sizes, freqs),
            k=rope_apply(k, grid_sizes, freqs),
            v=v,
            k_lens=seq_lens,
            window_size=self.window_size)

        proj_dtype = self.o.weight.dtype
        if x.dtype != proj_dtype:
            x = x.to(proj_dtype)

        x = x.flatten(2)
        x = self.o(x)
        return x


class WanT2VCrossAttention(WanSelfAttention):

    def forward(self, x, context, context_lens, context_siglip=None, crossattn_cache=None):
        b, n, d = x.size(0), self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, -1, n, d)

        if crossattn_cache is not None:
            if not crossattn_cache["is_init"]:
                crossattn_cache["is_init"] = True
                k = self.norm_k(self.k(context)).view(b, -1, n, d)
                v = self.v(context).view(b, -1, n, d)
                crossattn_cache["k"] = k
                crossattn_cache["v"] = v
            else:
                k = crossattn_cache["k"]
                v = crossattn_cache["v"]
        else:
            k = self.norm_k(self.k(context)).view(b, -1, n, d)
            v = self.v(context).view(b, -1, n, d)

        x = flash_attention(q, k, v, k_lens=context_lens)

        proj_dtype = self.o.weight.dtype
        if x.dtype != proj_dtype:
            x = x.to(proj_dtype)

        x = x.flatten(2)
        x = self.o(x)
        return x


class WanI2VCrossAttention(WanSelfAttention):

    def __init__(self, dim, num_heads, window_size=(-1, -1), qk_norm=True, eps=1e-6,
                 use_siglip: bool = False, f_lat: int = 21, inject_mode: str = "legacy"):
        super().__init__(dim, num_heads, window_size, qk_norm, eps)
        self.k_img = nn.Linear(dim, dim)
        self.v_img = nn.Linear(dim, dim)
        self.norm_k_img = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

        # SigLIP parallel cross-attn arm (Phase 1).
        # Gated by gamma_siglip (init=0) so the path contributes exactly
        # zero at step 0 — bit-identical to baseline Wan I2V.
        # Only created when use_siglip=True; absence prevents accidental
        # weight mismatches when loading siglip-free checkpoints.
        self.use_siglip = use_siglip
        self.f_lat = f_lat
        if use_siglip:
            self.k_siglip = nn.Linear(dim, dim)
            self.v_siglip = nn.Linear(dim, dim)
            self.norm_k_siglip = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
            self.gamma_siglip = nn.Parameter(torch.zeros(1))

        # NEW action+source cross-attn arm (inject_mode=="xattn_zeroinit"): reuses the
        # main query q; own k/v over the action+source context_xa; ZERO-INIT output
        # projection o_xa (full matrix -> step0 contributes exactly 0 = no-op, and
        # trains without the scalar-gate stall the SigLIP gamma_siglip hit). Added to
        # the FINAL out (after self.o). legacy mode never creates/touches these.
        self.inject_mode = inject_mode
        if inject_mode == "xattn_zeroinit":
            self.k_xa = nn.Linear(dim, dim)
            self.v_xa = nn.Linear(dim, dim)
            self.norm_k_xa = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
            self.o_xa = nn.Linear(dim, dim)
            nn.init.zeros_(self.o_xa.weight)
            nn.init.zeros_(self.o_xa.bias)

    def forward(self, x, context, context_lens, context_siglip=None, context_xa=None,
                crossattn_cache=None):
        # First 257 tokens are CLIP image features, rest are text (always-empty T5)
        context_img = context[:, :257]
        context = context[:, 257:]
        b, n, d = x.size(0), self.num_heads, self.head_dim

        q = self.norm_q(self.q(x)).view(b, -1, n, d)

        # T5 path (empty prompt, kept for zero-init baseline fidelity)
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)
        x_t5 = flash_attention(q, k, v, k_lens=context_lens)

        # CLIP frame-0 path (unchanged)
        k_img = self.norm_k_img(self.k_img(context_img)).view(b, -1, n, d)
        v_img = self.v_img(context_img).view(b, -1, n, d)
        img_x = flash_attention(q, k_img, v_img, k_lens=None)

        # SigLIP per-latent path — zero contribution when gamma=0 or ctx=None
        siglip_x = torch.zeros_like(x_t5)
        if self.use_siglip and context_siglip is not None:
            # context_siglip: [b, f_lat, K, dim]  K = stride * n_tokens (e.g. 64)
            f_lat = context_siglip.shape[1]
            spatial = q.shape[1] // f_lat           # adapts to any resolution
            q_lat = q.reshape(b * f_lat, spatial, n, d)
            # reshape (not view): context_siglip may be a non-contiguous per-chunk
            # slice in the chunk-AR inference path (viz / DMD self-forcing rollout).
            ctx_sl = context_siglip.reshape(b * f_lat, -1, self.dim)
            k_sl = self.norm_k_siglip(self.k_siglip(ctx_sl)).view(b * f_lat, -1, n, d)
            v_sl = self.v_siglip(ctx_sl).view(b * f_lat, -1, n, d)
            sl_x = flash_attention(q_lat, k_sl, v_sl, k_lens=None)  # [b*f_lat, spatial, n, d]
            siglip_x = sl_x.view(b, f_lat * spatial, n, d)
            siglip_x = self.gamma_siglip * siglip_x

        proj_dtype = self.o.weight.dtype
        out = x_t5 + img_x + siglip_x
        if out.dtype != proj_dtype:
            out = out.to(proj_dtype)
        out = self.o(out.flatten(2))

        # action+source arm: per-latent-frame cross-attn over context_xa, gated by the
        # zero-init o_xa (step0 == 0 -> no-op). Reuses q; added AFTER self.o.
        if self.inject_mode == "xattn_zeroinit" and context_xa is not None:
            f_lat = context_xa.shape[1]
            spatial = q.shape[1] // f_lat
            q_lat = q.reshape(b * f_lat, spatial, n, d)
            ctx_xa = context_xa.reshape(b * f_lat, -1, self.dim)
            k_xa = self.norm_k_xa(self.k_xa(ctx_xa)).view(b * f_lat, -1, n, d)
            v_xa = self.v_xa(ctx_xa).view(b * f_lat, -1, n, d)
            xa = flash_attention(q_lat, k_xa, v_xa, k_lens=None)      # [b*f_lat, spatial, n, d]
            xa = xa.view(b, f_lat * spatial, n, d).flatten(2)
            out = out + self.o_xa(xa.to(out.dtype))
        return out


WAN_CROSSATTENTION_CLASSES = {
    't2v_cross_attn': WanT2VCrossAttention,
    'i2v_cross_attn': WanI2VCrossAttention,
}


class WanAttentionBlock(nn.Module):

    def __init__(self, cross_attn_type, dim, ffn_dim, num_heads,
                 window_size=(-1, -1), qk_norm=True, cross_attn_norm=False, eps=1e-6,
                 use_siglip: bool = False, inject_mode: str = "legacy"):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm, eps)
        self.norm3 = WanLayerNorm(
            dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        # Pass use_siglip only to i2v_cross_attn (t2v variant ignores it)
        extra = {"use_siglip": use_siglip, "inject_mode": inject_mode} if cross_attn_type == "i2v_cross_attn" else {}
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](
            dim, num_heads, (-1, -1), qk_norm, eps, **extra)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens,
                context_siglip=None, context_xa=None):
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)

        # self-attention
        y = self.self_attn(
            (self.norm1(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]).flatten(1, 2),
            seq_lens, grid_sizes, freqs)
        x = x + (y.unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * e[2]).flatten(1, 2)

        # cross-attention & ffn
        def cross_attn_ffn(x, context, context_lens, e):
            x = x + self.cross_attn(self.norm3(x), context, context_lens,
                                    context_siglip=context_siglip, context_xa=context_xa)
            y = self.ffn(
                (self.norm2(x).unflatten(dim=1, sizes=(num_frames,
                 frame_seqlen)) * (1 + e[4]) + e[3]).flatten(1, 2))
            x = x + (y.unflatten(dim=1, sizes=(num_frames,
                     frame_seqlen)) * e[5]).flatten(1, 2)
            return x

        x = cross_attn_ffn(x, context, context_lens, e)
        return x


class Head(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(2, dim=2)
        x = (self.head(self.norm(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]))
        return x


class MLPProj(nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, in_dim),
            nn.GELU(), nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim))

    def forward(self, image_embeds):
        return self.proj(image_embeds)


class ActionSkyReelsV2I2V(ModelMixin, ConfigMixin):
    """
    Action-conditioned WAN diffusion backbone for image-to-video generation.
    Injects per-frame action embeddings into the timestep embedding path
    with a learnable scaling factor (action_gamma).
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim', 'window_size'
    ]
    _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(self,
                 model_type='i2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=36,
                 dim=1536,
                 ffn_dim=8690,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=12,
                 num_layers=30,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6,
                 action_dim=10,
                 use_siglip: bool = False,
                 use_source_cond: bool = False,
                 inject_mode: str = "legacy"):
        super().__init__()

        assert model_type in ['t2v', 'i2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # embeddings
        # Phase 2: when use_source_cond is enabled, source video latent
        # (4 mask + 16 VAE channels = 20ch) is concatenated at patch_embed.
        # The extra 20 channels are zero-initialised so step-0 output is
        # bit-identical to the baseline model.  Pretrained ckpts (36ch) are
        # expanded to 56ch in the trainer's ckpt-load path before strict load.
        self.use_source_cond = use_source_cond
        patch_embed_in = in_dim + 20 if use_source_cond else in_dim
        self.patch_embedding = nn.Conv3d(
            patch_embed_in, dim, kernel_size=patch_size, stride=patch_size)
        if use_source_cond:
            # Zero-init the source channels — step 0 produces no source signal
            self.patch_embedding.weight.data[:, in_dim:] = 0
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))

        # transformer blocks
        cross_attn_type = 't2v_cross_attn' if model_type == 't2v' else 'i2v_cross_attn'
        self.blocks = nn.ModuleList([
            WanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads,
                              window_size, qk_norm, cross_attn_norm, eps,
                              use_siglip=use_siglip, inject_mode=inject_mode)
            for _ in range(num_layers)
        ])

        # action conditioning — match Olaf-World's Stage-1 pretraining setup
        # (paper Appendix B.2): γ initialized to 2.0, AdamW lr=5e-5, 10k steps.
        # With lr=5e-5 the gradient step is gentle enough that the initial
        # 2.0 × random(action_embedder) perturbation doesn't destroy pretrained
        # I2V — the model gradually adapts action_embedder while retaining I2V.
        # Earlier experiments with zero-init left action_gamma stuck at ~0.02
        # after 1000 steps (chicken-and-egg); Olaf's non-zero gamma ensures
        # action gradient flows from step 1.
        self.action_dim = action_dim
        self.action_embedder = nn.Linear(action_dim, dim)
        self.action_gamma = nn.Parameter(torch.full((1,), 2.0))
        # ABLATION knobs (set post-hoc by the wrapper; default False = production
        # behaviour bit-identical). no_action_mod kills the modulation route
        # (e += gamma*embedder(z)); no_action_xattn drops action tokens from the
        # xattn context (source/siglip asset tokens unaffected).
        self.no_action_mod = False
        self.no_action_xattn = False

        # XAttn arm token builders (inject_mode=="xattn_zeroinit"): action z -> r
        # tokens/frame (NO mean -> cross-attn keeps sub-frame motion); source latent
        # -> patchified tokens/frame. The per-block k/v + ZERO-INIT o_xa live in each
        # WanI2VCrossAttention. legacy mode never creates these (byte-identical resume).
        self.inject_mode = inject_mode
        if inject_mode == "xattn_zeroinit":
            self.action_tok = nn.Linear(action_dim, dim)
            # source_cond is ALWAYS 20ch (4 mask + 16 VAE). NB: the from_pretrained path
            # builds the model with use_source_cond=False (to match the 36ch pretrained
            # patch_embedding) then sets use_source_cond=True + widens the conv afterward,
            # so we must NOT key the source_tok channels off use_source_cond/in_dim here.
            self.source_tok = nn.Conv3d(20, dim, kernel_size=patch_size, stride=patch_size)

        # head
        self.head = Head(dim, out_dim, patch_size, eps)

        # RoPE frequencies (not a buffer to avoid dtype conversion in .to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ], dim=1)

        if model_type == 'i2v':
            self.img_emb = MLPProj(1280, dim)

        self.init_weights()
        self.gradient_checkpointing = False

    def _set_gradient_checkpointing(self, module, value=False):
        self.gradient_checkpointing = value

    def forward(self, *args, **kwargs):
        return self._forward(*args, **kwargs)

    def _forward(
        self,
        x,
        t,
        context,
        seq_len,
        clip_fea=None,
        y=None,
        actions=None,
        context_siglip=None,
        source_cond=None,
    ):
        """
        Forward pass through the action-conditioned diffusion model.

        Args:
            x: Input video tensors [B, C_in, F, H, W] (batched)
            t: Diffusion timesteps [B]
            context: List of text embeddings, each [L, C]
            seq_len: Maximum sequence length for positional encoding
            clip_fea: CLIP image features [B, 257, 1280] for I2V mode
            y: Conditional video inputs [B, C_y, F, H, W] for I2V mode
            actions: Grouped action embeddings [B, F, r, D_action]

        Returns:
            Denoised video tensor [B, C_out, F, H/patch_h, W/patch_w]
        """
        if self.model_type == 'i2v':
            assert clip_fea is not None and y is not None
            Bx, Cx, Fx, H8x, W8x = x.shape
            By, Cy, Fy, H8y, W8y = y.shape
            assert Cx == 16 and Cy == 20, \
                f"Channels must be 16 (x) and 20 (y). Got {Cx} and {Cy}."
            assert (Bx, Fx, H8x, W8x) == (By, Fy, H8y, W8y), \
                f"Shape mismatch x={x.shape} vs y={y.shape}"
            num_frames = Fx
            # Base concat: [B, 36, F, H', W'] (16 noisy target + 20 I2V cond)
            x = torch.cat([x, y], dim=1)
            # Phase 2: optionally append source_cond [B, 20, F, H', W']
            # When source_cond is None (dropped or disabled), zero-pad so that
            # patch_embedding always sees patch_embed_in channels.
            if self.use_source_cond:
                if source_cond is None:
                    source_cond = x.new_zeros(Bx, 20, Fx, H8x, W8x)
                assert source_cond.shape == (Bx, 20, Fx, H8x, W8x), \
                    f"source_cond shape mismatch: {source_cond.shape}"
                x = torch.cat([x, source_cond], dim=1)  # -> [B, 56, F, H', W']

        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        # patch embedding
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])

        # per-frame time embeddings
        t_tok = t[:, None].expand(-1, num_frames)  # [B, F]
        t_flat = t_tok.reshape(-1)                  # [B*F]
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t_flat).type_as(x))

        # action injection into time embeddings
        if actions is not None and not self.no_action_mod:
            assert actions.dim() == 4, f"Expected grouped actions [B,F,r,D], got {actions.shape}"
            B_a, F_a, r, D_a = actions.shape
            B_t, F_t = t_tok.shape
            assert B_a == B_t and F_a == F_t, \
                f"Batch/frame mismatch: actions ({B_a},{F_a}) vs time ({B_t},{F_t})"
            assert D_a == self.action_dim, \
                f"Action dim mismatch: {D_a} vs {self.action_dim}"

            # Embed and pool over sub-steps
            actions_flat = actions.reshape(B_a * F_a * r, D_a)
            a_step = self.action_embedder(actions_flat)
            a_emb = a_step.view(B_a, F_a, r, -1).mean(dim=2)  # [B, F, dim]
            a_emb = a_emb.reshape(-1, a_emb.shape[-1])          # [B*F, dim]

            # Zero out frame-0 action (first frame is conditioned, not predicted)
            msk = torch.ones(B_t, F_t, 1, device=e.device, dtype=e.dtype)
            msk[:, 0] = 0
            msk_flat = msk.reshape(-1, 1)

            e = e + self.action_gamma * a_emb * msk_flat

        e0 = self.time_projection(e).unflatten(
            1, (6, self.dim)).unflatten(dim=0, sizes=t_tok.shape)

        # text + CLIP context
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))
        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)
            context = torch.concat([context_clip, context], dim=1)

        # Build the action+source cross-attn context OUTSIDE the grad-checkpointed
        # block loop (-> forward & recompute both just READ it; no CheckpointError).
        # action z -> r tokens/frame (no mean); source latent -> patchified tokens/frame.
        context_xa = None
        if self.inject_mode == "xattn_zeroinit":
            _toks = []
            if actions is not None and not self.no_action_xattn:
                _a = self.action_tok(actions.to(self.action_tok.weight.dtype))   # [B,F,r,dim]
                _toks.append(_a)
            if source_cond is not None:
                _s = self.source_tok(source_cond.to(self.source_tok.weight.dtype))  # [B,dim,F,H',W']
                _s = _s.flatten(3).permute(0, 2, 3, 1).contiguous()              # [B,F,spatial,dim]
                _toks.append(_s)
            if _toks:
                context_xa = torch.cat(_toks, dim=2)                              # [B,F,K,dim]

        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            context_siglip=context_siglip,
            context_xa=context_xa)
        # source_cond is consumed above (before patch_embed); no need to thread
        # it through transformer blocks.

        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward

        for block in self.blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, **kwargs,
                    use_reentrant=False,
                )
            else:
                x = block(x, **kwargs)

        # head
        x = self.head(x, e.unflatten(dim=0, sizes=t_tok.shape).unsqueeze(2))

        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return torch.stack(x)

    def unpatchify(self, x, grid_sizes):
        """Reconstruct video tensors from patch embeddings."""
        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        """Initialize model parameters using Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        # Re-zero source channels after xavier init so that step-0 output
        # is bit-identical to the baseline (Phase 2 zero-init guarantee).
        if self.use_source_cond:
            self.patch_embedding.weight.data[:, self.in_dim:] = 0
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        nn.init.zeros_(self.head.head.weight)

        # Re-zero the xattn-arm output projection (o_xa) AFTER the xavier loop
        # above — the `for m in self.modules(): nn.init.xavier_uniform_(m.weight)`
        # pass un-zeroes the `nn.init.zeros_(o_xa.weight)` done in each
        # WanI2VCrossAttention.__init__, just as it would for head.head. Without
        # this re-zero the xattn arm is NOT a step-0 no-op: random o_xa over the
        # patchified source/action tokens injects a per-patch signal into every
        # block → green/pink checkerboard at step 0 (incl. frame 0, which the
        # xattn arm does not mask). (head.head and patch_embedding source
        # channels above are re-zeroed for the same reason.)
        if getattr(self, "inject_mode", "legacy") == "xattn_zeroinit":
            for blk in self.blocks:
                ca = blk.cross_attn
                if hasattr(ca, "o_xa"):
                    nn.init.zeros_(ca.o_xa.weight)
                    if ca.o_xa.bias is not None:
                        nn.init.zeros_(ca.o_xa.bias)
