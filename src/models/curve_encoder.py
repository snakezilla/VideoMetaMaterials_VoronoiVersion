# CurveEncoder - Embeds stress-strain curves for diffusion conditioning
# Novel conditioning branch that learns representations of full functional responses

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class Conv1DBlock(nn.Module):
    """1D Convolution block with normalization and activation."""
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        use_norm: bool = True,
        activation: str = "gelu"
    ):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.norm = nn.GroupNorm(min(8, out_channels), out_channels) if use_norm else nn.Identity()
        self.act = nn.GELU() if activation == "gelu" else nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class CurveEncoder(nn.Module):
    """
    Encodes stress curves into embeddings for conditioning diffusion models.

    This is a key novel component that enables conditioning on full functional
    mechanical responses rather than summary scalars.

    Input: [B, 1, L] where L is curve length (stress values only)
    Output: [B, output_dim] embedding vector

    Architecture:
    - 1D CNN for local pattern extraction
    - Global pooling for fixed-size output
    - MLP for final embedding
    """

    def __init__(
        self,
        curve_length: int = 100,
        input_channels: int = 1,  # stress only (strain is implicit/uniform)
        hidden_dims: Tuple[int, ...] = (32, 64, 128, 256),
        output_dim: int = 512,
        dropout: float = 0.1,
        use_attention: bool = True
    ):
        super().__init__()
        
        self.curve_length = curve_length
        self.output_dim = output_dim
        self.use_attention = use_attention
        
        # Build 1D CNN backbone
        layers = []
        in_ch = input_channels
        current_length = curve_length
        for out_ch in hidden_dims:
            layers.append(Conv1DBlock(in_ch, out_ch, kernel_size=5, padding=2))
            # Only downsample while sequence length allows it.
            if current_length >= 2:
                layers.append(nn.MaxPool1d(2))
                current_length = max(1, current_length // 2)
            in_ch = out_ch
        
        self.backbone = nn.Sequential(*layers)
        
        # Calculate output size after backbone
        self._backbone_out_channels = hidden_dims[-1]
        self._backbone_out_length = max(1, current_length)
        
        # Optional self-attention for curve-level dependencies
        if use_attention:
            self.attention = nn.MultiheadAttention(
                embed_dim=self._backbone_out_channels,
                num_heads=4,
                dropout=dropout,
                batch_first=True
            )
            self.attn_norm = nn.LayerNorm(self._backbone_out_channels)
        
        # Global pooling options
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)
        
        # MLP head
        pool_features = self._backbone_out_channels * 2  # avg + max
        self.mlp = nn.Sequential(
            nn.Linear(pool_features, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
        )
        
        # Layer norm for output stability
        self.output_norm = nn.LayerNorm(output_dim)
    
    def forward(self, curve: torch.Tensor) -> torch.Tensor:
        """
        Encode a stress curve.

        Args:
            curve: [B, 1, L] tensor with stress values

        Returns:
            [B, output_dim] embedding vector
        """
        # CNN backbone
        x = self.backbone(curve)  # [B, C, L']
        
        # Optional attention
        if self.use_attention:
            x_t = x.transpose(1, 2)  # [B, L', C]
            attn_out, _ = self.attention(x_t, x_t, x_t)
            x_t = self.attn_norm(x_t + attn_out)
            x = x_t.transpose(1, 2)  # [B, C, L']
        
        # Global pooling (concatenate avg and max)
        avg_pool = self.global_pool(x).squeeze(-1)  # [B, C]
        max_pool = self.global_max_pool(x).squeeze(-1)  # [B, C]
        pooled = torch.cat([avg_pool, max_pool], dim=-1)  # [B, 2C]
        
        # MLP projection
        out = self.mlp(pooled)
        out = self.output_norm(out)
        
        return out
    
    def encode_with_features(self, curve: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode curve and return both embedding and intermediate features.
        Useful for cross-attention in UNet.

        Args:
            curve: [B, 1, L] tensor with stress values

        Returns:
            embedding: [B, output_dim]
            features: [B, L', C] intermediate representations for cross-attention
        """
        x = self.backbone(curve)  # [B, C, L']
        
        if self.use_attention:
            x_t = x.transpose(1, 2)
            attn_out, _ = self.attention(x_t, x_t, x_t)
            features = self.attn_norm(x_t + attn_out)  # [B, L', C]
            x = features.transpose(1, 2)
        else:
            features = x.transpose(1, 2)
        
        avg_pool = self.global_pool(x).squeeze(-1)
        max_pool = self.global_max_pool(x).squeeze(-1)
        pooled = torch.cat([avg_pool, max_pool], dim=-1)
        
        out = self.mlp(pooled)
        out = self.output_norm(out)
        
        return out, features


class CurveEncoderVariational(CurveEncoder):
    """
    Variational version of CurveEncoder for uncertainty quantification.
    
    Outputs distribution parameters (mean, log_var) instead of point estimates.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Replace final linear with mean and logvar heads
        hidden = self.output_dim
        self.mlp = nn.Sequential(
            nn.Linear(self._backbone_out_channels * 2, hidden),
            nn.GELU(),
            nn.Dropout(kwargs.get('dropout', 0.1)),
        )
        self.fc_mean = nn.Linear(hidden, self.output_dim)
        self.fc_logvar = nn.Linear(hidden, self.output_dim)
    
    def forward(
        self, curve: torch.Tensor, sample: bool = True
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Encode curve with variational output.
        
        Args:
            curve: [B, 2, L] tensor
            sample: Whether to sample from distribution
            
        Returns:
            z: [B, output_dim] sampled or mean embedding
            mean: [B, output_dim] distribution mean
            logvar: [B, output_dim] log variance
        """
        x = self.backbone(curve)
        
        if self.use_attention:
            x_t = x.transpose(1, 2)
            attn_out, _ = self.attention(x_t, x_t, x_t)
            x_t = self.attn_norm(x_t + attn_out)
            x = x_t.transpose(1, 2)
        
        avg_pool = self.global_pool(x).squeeze(-1)
        max_pool = self.global_max_pool(x).squeeze(-1)
        pooled = torch.cat([avg_pool, max_pool], dim=-1)
        
        h = self.mlp(pooled)
        mean = self.fc_mean(h)
        logvar = self.fc_logvar(h)
        
        if sample:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mean + eps * std
        else:
            z = mean
        
        z = self.output_norm(z)
        return z, mean, logvar


def create_curve_encoder(
    variant: str = "standard",
    curve_length: int = 100,
    output_dim: int = 512,
    **kwargs
) -> nn.Module:
    """Factory function for curve encoders."""
    if variant == "standard":
        return CurveEncoder(
            curve_length=curve_length,
            output_dim=output_dim,
            **kwargs
        )
    elif variant == "variational":
        return CurveEncoderVariational(
            curve_length=curve_length,
            output_dim=output_dim,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown variant: {variant}")


def test_curve_encoder():
    """Test curve encoder functionality."""
    print("Testing CurveEncoder...")

    # Create sample data
    batch_size = 4
    curve_length = 100
    curves = torch.randn(batch_size, 1, curve_length)  # [B, 1, L] stress only

    # Test standard encoder
    encoder = CurveEncoder(curve_length=curve_length, output_dim=512)
    embedding = encoder(curves)
    print(f"Standard encoder output shape: {embedding.shape}")
    assert embedding.shape == (batch_size, 512)

    # Test with features
    embedding, features = encoder.encode_with_features(curves)
    print(f"Embedding shape: {embedding.shape}, Features shape: {features.shape}")

    # Test variational encoder
    var_encoder = CurveEncoderVariational(curve_length=curve_length, output_dim=512)
    z, mean, logvar = var_encoder(curves)
    print(f"Variational output - z: {z.shape}, mean: {mean.shape}, logvar: {logvar.shape}")

    print("All tests passed!")


if __name__ == "__main__":
    test_curve_encoder()
