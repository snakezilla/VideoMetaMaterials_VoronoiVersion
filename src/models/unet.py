# UNet for Voronoi Mask Generation with Curve Conditioning
# Adapted from VideoMetamaterials architecture for 2D mask output

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, List
from einops import rearrange, repeat


def exists(val):
    return val is not None


def default(val, d):
    return val if exists(val) else d


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embedding for timesteps."""
    
    def __init__(self, dim: int, theta: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.theta = theta
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(self.theta) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class ResnetBlock(nn.Module):
    """Residual block with time and condition embedding."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        cond_dim: Optional[int] = None,
        groups: int = 8
    ):
        super().__init__()
        
        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        
        # Time embedding projection
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_channels * 2)
        )
        
        # Condition embedding projection (curve encoder output)
        self.cond_mlp = None
        if cond_dim is not None:
            self.cond_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(cond_dim, out_channels * 2)
            )
        
        # Skip connection
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
    
    def forward(
        self, 
        x: torch.Tensor, 
        time_emb: torch.Tensor,
        cond_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        
        # Add time embedding (scale and shift)
        time_out = self.time_mlp(time_emb)
        time_out = rearrange(time_out, 'b c -> b c 1 1')
        scale, shift = time_out.chunk(2, dim=1)
        h = h * (scale + 1) + shift
        
        # Add condition embedding if provided
        if self.cond_mlp is not None and cond_emb is not None:
            cond_out = self.cond_mlp(cond_emb)
            cond_out = rearrange(cond_out, 'b c -> b c 1 1')
            cond_scale, cond_shift = cond_out.chunk(2, dim=1)
            h = h * (cond_scale + 1) + cond_shift
        
        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)
        
        return h + self.skip(x)


class Attention(nn.Module):
    """Self-attention block."""
    
    def __init__(self, dim: int, heads: int = 4, dim_head: int = 32):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        hidden_dim = heads * dim_head
        
        self.norm = nn.GroupNorm(1, dim)
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(
            lambda t: rearrange(t, 'b (h d) x y -> b h (x y) d', h=self.heads),
            qkv
        )
        
        attn = torch.einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
        attn = attn.softmax(dim=-1)
        
        out = torch.einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h (x y) d -> b (h d) x y', x=h, y=w)
        
        return self.to_out(out) + x


class CrossAttention(nn.Module):
    """Cross-attention for conditioning on curve features."""
    
    def __init__(
        self, 
        dim: int, 
        context_dim: int,
        heads: int = 4, 
        dim_head: int = 32
    ):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        hidden_dim = heads * dim_head
        
        self.norm = nn.GroupNorm(1, dim)
        self.norm_context = nn.LayerNorm(context_dim)
        
        self.to_q = nn.Conv2d(dim, hidden_dim, 1, bias=False)
        self.to_kv = nn.Linear(context_dim, hidden_dim * 2, bias=False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)
    
    def forward(
        self, 
        x: torch.Tensor, 
        context: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W] image features
            context: [B, L, D] curve features from encoder
        """
        b, c, h, w = x.shape
        
        x = self.norm(x)
        context = self.norm_context(context)
        
        q = self.to_q(x)
        q = rearrange(q, 'b (h d) x y -> b h (x y) d', h=self.heads)
        
        kv = self.to_kv(context).chunk(2, dim=-1)
        k, v = map(
            lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads),
            kv
        )
        
        attn = torch.einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
        attn = attn.softmax(dim=-1)
        
        out = torch.einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h (x y) d -> b (h d) x y', x=h, y=w)
        
        return self.to_out(out) + x


class Downsample(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 4, stride=2, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.ConvTranspose2d(dim, dim, 4, stride=2, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    """
    UNet for conditional diffusion on Voronoi masks.

    Features:
    - Timestep conditioning via sinusoidal embeddings
    - Curve conditioning via concatenation or cross-attention
    - Residual blocks with group normalization
    - Self-attention at specified resolutions
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        dim: int = 64,
        dim_mults: Tuple[int, ...] = (1, 2, 4, 8),
        cond_dim: int = 512,  # Curve encoder output dim
        use_cross_attention: bool = True,
        cross_attn_context_dim: int = 256,  # Curve encoder feature dim
        attn_resolutions: Tuple[int, ...] = (16, 8),
        groups: int = 8,
        image_size: int = 64  # Input image resolution for attention calculation
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.cond_dim = cond_dim
        self.use_cross_attention = use_cross_attention

        # Time embedding
        time_dim = dim * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        # Initial convolution
        self.init_conv = nn.Conv2d(in_channels, dim, 7, padding=3)

        # Build encoder
        dims = [dim] + [dim * m for m in dim_mults]
        in_out = list(zip(dims[:-1], dims[1:]))

        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()

        current_res = image_size  # Dynamic resolution tracking

        for idx, (dim_in, dim_out) in enumerate(in_out):
            is_last = idx == len(in_out) - 1
            use_attn = current_res in attn_resolutions
            
            self.downs.append(nn.ModuleList([
                ResnetBlock(dim_in, dim_in, time_dim, cond_dim, groups),
                ResnetBlock(dim_in, dim_in, time_dim, cond_dim, groups),
                Attention(dim_in) if use_attn else nn.Identity(),
                CrossAttention(dim_in, cross_attn_context_dim) if use_cross_attention and use_attn else nn.Identity(),
                Downsample(dim_in) if not is_last else nn.Conv2d(dim_in, dim_out, 3, padding=1)
            ]))
            
            if not is_last:
                current_res //= 2
        
        # Middle blocks
        mid_dim = dims[-1]
        self.mid_block1 = ResnetBlock(mid_dim, mid_dim, time_dim, cond_dim, groups)
        self.mid_attn = Attention(mid_dim)
        self.mid_cross_attn = CrossAttention(mid_dim, cross_attn_context_dim) if use_cross_attention else nn.Identity()
        self.mid_block2 = ResnetBlock(mid_dim, mid_dim, time_dim, cond_dim, groups)
        
        # Build decoder
        for idx, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = idx == len(in_out) - 1
            use_attn = current_res in attn_resolutions
            
            self.ups.append(nn.ModuleList([
                ResnetBlock(dim_out + dim_in, dim_out, time_dim, cond_dim, groups),
                ResnetBlock(dim_out + dim_in, dim_out, time_dim, cond_dim, groups),
                Attention(dim_out) if use_attn else nn.Identity(),
                CrossAttention(dim_out, cross_attn_context_dim) if use_cross_attention and use_attn else nn.Identity(),
                Upsample(dim_out) if not is_last else nn.Conv2d(dim_out, dim_in, 3, padding=1)
            ]))
            
            if not is_last:
                current_res *= 2
        
        # Output
        self.final_res_block = ResnetBlock(dim * 2, dim, time_dim, cond_dim, groups)
        self.final_conv = nn.Conv2d(dim, out_channels, 1)
    
    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        cond_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: [B, C, H, W] noisy input
            time: [B] diffusion timesteps
            cond: [B, cond_dim] curve embedding (global)
            cond_features: [B, L, D] curve features for cross-attention
            
        Returns:
            [B, C, H, W] predicted noise or sample
        """
        # Time embedding
        t = self.time_mlp(time)
        
        # Initial conv
        x = self.init_conv(x)
        r = x.clone()
        
        # Encoder
        h = []
        for block1, block2, attn, cross_attn, downsample in self.downs:
            x = block1(x, t, cond)
            h.append(x)
            
            x = block2(x, t, cond)
            x = attn(x)
            
            if self.use_cross_attention and cond_features is not None and not isinstance(cross_attn, nn.Identity):
                x = cross_attn(x, cond_features)
            
            h.append(x)
            x = downsample(x)
        
        # Middle
        x = self.mid_block1(x, t, cond)
        x = self.mid_attn(x)
        if self.use_cross_attention and cond_features is not None:
            x = self.mid_cross_attn(x, cond_features)
        x = self.mid_block2(x, t, cond)
        
        # Decoder
        for block1, block2, attn, cross_attn, upsample in self.ups:
            x = torch.cat([x, h.pop()], dim=1)
            x = block1(x, t, cond)
            
            x = torch.cat([x, h.pop()], dim=1)
            x = block2(x, t, cond)
            x = attn(x)
            
            if self.use_cross_attention and cond_features is not None and not isinstance(cross_attn, nn.Identity):
                x = cross_attn(x, cond_features)
            
            x = upsample(x)
        
        # Final
        x = torch.cat([x, r], dim=1)
        x = self.final_res_block(x, t, cond)
        x = self.final_conv(x)
        
        return x


def test_unet():
    """Test UNet architecture."""
    print("Testing UNet...")

    batch_size = 2
    device = "cpu"
    image_size = 64

    # Create model
    model = UNet(
        in_channels=1,
        out_channels=1,
        dim=32,
        dim_mults=(1, 2, 4),
        cond_dim=256,
        use_cross_attention=True,
        cross_attn_context_dim=128,
        image_size=image_size
    ).to(device)
    
    # Count params
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    
    # Test inputs
    x = torch.randn(batch_size, 1, 64, 64, device=device)
    t = torch.randint(0, 1000, (batch_size,), device=device).float()
    cond = torch.randn(batch_size, 256, device=device)
    cond_features = torch.randn(batch_size, 8, 128, device=device)
    
    # Forward pass
    out = model(x, t, cond, cond_features)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    
    assert out.shape == x.shape, "Output shape mismatch!"
    print("UNet test passed!")


if __name__ == "__main__":
    test_unet()
