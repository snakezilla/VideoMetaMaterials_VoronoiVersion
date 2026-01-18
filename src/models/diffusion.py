# Denoising Diffusion Model for Voronoi Microstructures
# DDPM implementation with curve conditioning

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
import math


def linear_beta_schedule(timesteps: int, beta_start: float = 0.0001, beta_end: float = 0.02):
    """Linear noise schedule."""
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps: int, s: float = 0.008):
    """Cosine noise schedule as in improved DDPM."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


class GaussianDiffusion(nn.Module):
    """
    Gaussian Diffusion process for training and sampling.
    
    Implements DDPM with optional DDIM sampling.
    """
    
    def __init__(
        self,
        model: nn.Module,
        image_size: int = 64,
        timesteps: int = 1000,
        schedule: str = "cosine",
        objective: str = "epsilon",  # "epsilon" or "v"
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        clip_denoised: bool = True,
        loss_type: str = "mse",
        use_dynamic_thres: bool = False,
        dynamic_thres_percentile: float = 0.9
    ):
        super().__init__()
        
        self.model = model
        self.image_size = image_size
        self.timesteps = timesteps
        self.objective = objective
        self.clip_denoised = clip_denoised
        self.loss_type = loss_type
        self.use_dynamic_thres = use_dynamic_thres
        self.dynamic_thres_percentile = dynamic_thres_percentile

        if self.loss_type not in ("mse", "l1"):
            raise ValueError(f"Unknown loss_type: {self.loss_type}")
        
        # Setup schedule
        if schedule == "linear":
            betas = linear_beta_schedule(timesteps, beta_start, beta_end)
        elif schedule == "cosine":
            betas = cosine_beta_schedule(timesteps)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")
        
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        
        # Store as buffers
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        
        # Calculations for diffusion q(x_t | x_0)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))
        
        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)
        self.register_buffer('posterior_log_variance_clipped', 
                            torch.log(posterior_variance.clamp(min=1e-20)))
        self.register_buffer('posterior_mean_coef1',
                            betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2',
                            (1. - alphas_cumprod_prev) * torch.sqrt(alphas) / (1. - alphas_cumprod))
    
    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: Tuple) -> torch.Tensor:
        """Extract values from a at indices t, broadcast to x_shape."""
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))
    
    def q_sample(
        self, 
        x_start: torch.Tensor, 
        t: torch.Tensor, 
        noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward diffusion: add noise to x_start at timestep t."""
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alpha = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        
        return sqrt_alpha * x_start + sqrt_one_minus_alpha * noise
    
    def predict_start_from_noise(
        self, 
        x_t: torch.Tensor, 
        t: torch.Tensor, 
        noise: torch.Tensor
    ) -> torch.Tensor:
        """Predict x_0 from x_t and predicted noise."""
        return (
            self._extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
            self._extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )
    
    def q_posterior(
        self,
        x_start: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute posterior q(x_{t-1} | x_t, x_0)."""
        mean = (
            self._extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
            self._extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        var = self._extract(self.posterior_variance, t, x_t.shape)
        log_var = self._extract(self.posterior_log_variance_clipped, t, x_t.shape)
        
        return mean, var, log_var
    
    def _maybe_clip(self, x_start: torch.Tensor) -> torch.Tensor:
        if not self.clip_denoised and not self.use_dynamic_thres:
            return x_start

        if self.use_dynamic_thres:
            b = x_start.shape[0]
            flat = x_start.abs().reshape(b, -1)
            s = torch.quantile(flat, self.dynamic_thres_percentile, dim=-1)
            s = torch.maximum(s, torch.ones_like(s))
            s = s.view(b, *((1,) * (len(x_start.shape) - 1)))
            x_start = x_start.clamp(-s, s) / s
            return x_start

        return x_start.clamp(-1., 1.)

    def model_predictions(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        cond_features: Optional[torch.Tensor] = None,
        clip_x_start: bool = False,
        guidance_scale: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get model predictions (noise and x_start)."""
        if guidance_scale == 1.0 or (cond is None and cond_features is None):
            model_output = self.model(x, t, cond, cond_features)
        else:
            cond_out = self.model(x, t, cond, cond_features)
            uncond_cond = torch.zeros_like(cond) if cond is not None else None
            uncond_features = torch.zeros_like(cond_features) if cond_features is not None else None
            uncond_out = self.model(x, t, uncond_cond, uncond_features)
            model_output = uncond_out + (cond_out - uncond_out) * guidance_scale
        
        if self.objective == "epsilon":
            pred_noise = model_output
            x_start = self.predict_start_from_noise(x, t, pred_noise)
        elif self.objective == "v":
            v = model_output
            # v-prediction: v = sqrt(alpha) * epsilon - sqrt(1-alpha) * x_0
            # Therefore: x_0 = sqrt(alpha) * x_t - sqrt(1-alpha) * v
            #            epsilon = sqrt(1-alpha) * x_t + sqrt(alpha) * v
            sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, t, x.shape)
            sqrt_one_minus_alpha = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
            x_start = sqrt_alpha * x - sqrt_one_minus_alpha * v
            pred_noise = sqrt_one_minus_alpha * x + sqrt_alpha * v
        else:
            raise ValueError(f"Unknown objective: {self.objective}")
        
        if clip_x_start:
            x_start = self._maybe_clip(x_start)
        
        return pred_noise, x_start
    
    def p_mean_variance(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        cond_features: Optional[torch.Tensor] = None,
        clip_denoised: bool = True,
        guidance_scale: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute p(x_{t-1} | x_t) mean and variance."""
        pred_noise, x_start = self.model_predictions(
            x,
            t,
            cond,
            cond_features,
            clip_x_start=clip_denoised,
            guidance_scale=guidance_scale
        )
        
        if clip_denoised:
            x_start = self._maybe_clip(x_start)
        
        mean, var, log_var = self.q_posterior(x_start, x, t)
        
        return mean, var, log_var, x_start
    
    @torch.no_grad()
    def p_sample(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        cond_features: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0
    ) -> torch.Tensor:
        """Sample x_{t-1} from p(x_{t-1} | x_t)."""
        b = x.shape[0]
        device = x.device
        
        mean, _, log_var, _ = self.p_mean_variance(
            x,
            t,
            cond,
            cond_features,
            clip_denoised=self.clip_denoised,
            guidance_scale=guidance_scale
        )
        
        noise = torch.randn_like(x)
        # No noise when t == 0
        nonzero_mask = (t != 0).float().view(b, *((1,) * (len(x.shape) - 1)))
        
        return mean + nonzero_mask * (0.5 * log_var).exp() * noise
    
    @torch.no_grad()
    def p_sample_loop(
        self,
        shape: Tuple,
        cond: Optional[torch.Tensor] = None,
        cond_features: Optional[torch.Tensor] = None,
        return_intermediates: bool = False,
        guidance_scale: float = 1.0
    ) -> torch.Tensor:
        """Full reverse diffusion sampling loop."""
        device = next(self.model.parameters()).device
        batch_size = shape[0]
        
        x = torch.randn(shape, device=device)
        intermediates = [x]
        
        for t in reversed(range(self.timesteps)):
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
            x = self.p_sample(x, t_batch, cond, cond_features, guidance_scale=guidance_scale)
            
            if return_intermediates and t % 100 == 0:
                intermediates.append(x)
        
        if return_intermediates:
            return x, intermediates
        return x
    
    @torch.no_grad()
    def ddim_sample(
        self,
        shape: Tuple,
        cond: Optional[torch.Tensor] = None,
        cond_features: Optional[torch.Tensor] = None,
        ddim_steps: int = 50,
        eta: float = 0.0,
        guidance_scale: float = 1.0
    ) -> torch.Tensor:
        """DDIM sampling (faster than DDPM)."""
        device = next(self.model.parameters()).device
        batch_size = shape[0]
        
        # Timestep sequence
        times = torch.linspace(-1, self.timesteps - 1, steps=ddim_steps + 1, device=device).long()
        times = list(reversed(times.tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))
        
        x = torch.randn(shape, device=device)
        
        for time, time_next in time_pairs:
            t = torch.full((batch_size,), time, device=device, dtype=torch.long)
            
            pred_noise, x_start = self.model_predictions(
                x,
                t,
                cond,
                cond_features,
                clip_x_start=True,
                guidance_scale=guidance_scale
            )
            
            if time_next < 0:
                x = x_start
                continue
            
            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]
            
            sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma ** 2).sqrt()
            
            noise = torch.randn_like(x)
            x = x_start * alpha_next.sqrt() + c * pred_noise + sigma * noise
        
        return x
    
    def sample(
        self,
        batch_size: int,
        cond: Optional[torch.Tensor] = None,
        cond_features: Optional[torch.Tensor] = None,
        use_ddim: bool = True,
        ddim_steps: int = 50,
        guidance_scale: float = 1.0
    ) -> torch.Tensor:
        """Generate samples."""
        shape = (batch_size, self.model.in_channels, self.image_size, self.image_size)
        
        if use_ddim:
            return self.ddim_sample(
                shape,
                cond,
                cond_features,
                ddim_steps,
                guidance_scale=guidance_scale
            )
        else:
            return self.p_sample_loop(shape, cond, cond_features, guidance_scale=guidance_scale)
    
    def training_loss(
        self,
        x_start: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        cond_features: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute training loss."""
        batch_size = x_start.shape[0]
        device = x_start.device
        
        # Sample random timesteps
        t = torch.randint(0, self.timesteps, (batch_size,), device=device)
        
        # Add noise
        if noise is None:
            noise = torch.randn_like(x_start)
        
        x_noisy = self.q_sample(x_start, t, noise)
        
        # Get model prediction
        model_output = self.model(x_noisy, t, cond, cond_features)
        
        # Compute loss
        if self.objective == "epsilon":
            target = noise
        elif self.objective == "v":
            sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
            sqrt_one_minus_alpha = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
            target = sqrt_alpha * noise - sqrt_one_minus_alpha * x_start
        else:
            raise ValueError(f"Unknown objective: {self.objective}")
        
        if self.loss_type == "l1":
            loss = F.l1_loss(model_output, target)
        else:
            loss = F.mse_loss(model_output, target)
        
        loss_dict = {'mse': loss.item()}
        
        return loss, loss_dict


def test_diffusion():
    """Test diffusion model."""
    print("Testing GaussianDiffusion...")
    
    from .unet import UNet
    
    device = "cpu"
    
    # Create UNet
    unet = UNet(
        in_channels=1,
        out_channels=1,
        dim=32,
        dim_mults=(1, 2),
        cond_dim=256
    ).to(device)
    
    # Create diffusion
    diffusion = GaussianDiffusion(
        model=unet,
        image_size=64,
        timesteps=100,
        schedule="cosine"
    ).to(device)
    
    # Test training loss
    x = torch.randn(2, 1, 64, 64, device=device)
    cond = torch.randn(2, 256, device=device)
    
    loss, loss_dict = diffusion.training_loss(x, cond)
    print(f"Training loss: {loss.item():.4f}")
    
    # Test sampling
    samples = diffusion.sample(2, cond, use_ddim=True, ddim_steps=10)
    print(f"Sample shape: {samples.shape}")
    
    print("Diffusion test passed!")


if __name__ == "__main__":
    test_diffusion()
