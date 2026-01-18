# Main training script for Voronoi Inverse Design
# Uses Accelerate for distributed training

import os
import yaml
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Optional, Dict, Tuple, List
import json
import csv
import re
import numpy as np
from PIL import Image
from tqdm import tqdm

try:
    from accelerate import Accelerator
    from accelerate.utils import set_seed
except ImportError:
    print("accelerate not installed. Run: pip install accelerate")
    raise

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.unet import UNet
from models.curve_encoder import CurveEncoder
from models.diffusion import GaussianDiffusion


class VoronoiDataset(Dataset):
    """Dataset for Voronoi masks and stress curves."""

    def __init__(
        self,
        data_dir: Path,
        image_size: int = 64,
        curve_length: int = 51,
        augment: bool = False,
        geometry_field: str = "topo",
        stress_norm: Optional[Tuple[float, float]] = None,
    ):
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.curve_length = curve_length
        self.augment = augment
        self.geometry_field = geometry_field
        self.stress_norm = stress_norm
        self._use_vm_layout = False
        self._vm_samples: List[Tuple[int, Path]] = []
        self._stress_rows: Optional[np.ndarray] = None
        self._frame_ranges: Optional[np.ndarray] = None
        
        # Find all samples
        self.samples = sorted(self.data_dir.glob("*.png"))
        if not self.samples:
            # Fallback: try to find mask files
            self.samples = sorted(self.data_dir.glob("*_mask.npy"))
        
        if self._has_vm_layout():
            self._use_vm_layout = True
            self._load_vm_index()
        
        print(f"Found {len(self.samples)} samples in {data_dir}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample_path = self.samples[idx]
        sample_idx = idx
        
        if self._use_vm_layout:
            sample_idx, sample_path = self._vm_samples[idx]
        
        # Load mask
        if sample_path.suffix == '.gif':
            mask = self._load_gif_frame(sample_path)
        elif sample_path.suffix == '.png':
            mask = np.array(Image.open(sample_path).convert('L'))
            mask = mask.astype(np.float32) / 255.0
        else:
            mask = np.load(sample_path).astype(np.float32)
        
        # Resize if needed
        if mask.shape[0] != self.image_size or mask.shape[1] != self.image_size:
            mask = np.array(Image.fromarray((mask * 255).astype(np.uint8)).resize(
                (self.image_size, self.image_size), Image.BILINEAR
            )) / 255.0
        
        # Load corresponding curve (stress-only, shape [1, L])
        if self._use_vm_layout:
            curve = self._build_vm_curve(sample_idx)
        else:
            curve_path = sample_path.with_suffix('.csv')
            if curve_path.exists():
                raw = np.loadtxt(curve_path, delimiter=',')
                # Extract stress values
                if raw.ndim == 1:
                    stress = raw  # Already 1D stress
                elif raw.shape[0] == 2:
                    stress = raw[1]  # Second row is stress
                elif raw.shape[1] == 2:
                    stress = raw[:, 1]  # Second column is stress
                else:
                    stress = raw.flatten()
                # Resample to target length
                if stress.shape[0] != self.curve_length:
                    stress = self._resample_1d(stress, self.curve_length)
                curve = stress.reshape(1, -1).astype(np.float32)
            else:
                # Generate synthetic curve if not found (for testing)
                curve = np.random.randn(1, self.curve_length).astype(np.float32) * 0.1
        
        # Normalize mask to [-1, 1] for diffusion
        mask = mask * 2 - 1
        
        # Augmentation
        if self.augment:
            if np.random.rand() > 0.5:
                mask = np.flip(mask, axis=1).copy()
            if np.random.rand() > 0.5:
                mask = np.flip(mask, axis=0).copy()
        
        return {
            'mask': torch.tensor(mask, dtype=torch.float32).unsqueeze(0),
            'curve': torch.tensor(curve, dtype=torch.float32),
            'path': str(sample_path)
        }
    
    def _resample_1d(self, values: np.ndarray, target_length: int) -> np.ndarray:
        """Resample 1D sequence to target length."""
        if values.shape[0] == target_length:
            return values.astype(np.float32)
        x_old = np.linspace(0, 1, values.shape[0])
        x_new = np.linspace(0, 1, target_length)
        return np.interp(x_new, x_old, values).astype(np.float32)

    def _has_vm_layout(self) -> bool:
        gifs_dir = self.data_dir / "gifs" / self.geometry_field
        return gifs_dir.exists() and any(gifs_dir.glob("*.gif"))

    def _load_vm_index(self) -> None:
        gifs_dir = self.data_dir / "gifs" / self.geometry_field
        stress_path = self.data_dir / "stress_strain_data.csv"
        frame_path = self.data_dir / "frame_range_data.csv"

        stress_rows = self._read_numeric_rows(stress_path)
        self._stress_rows = np.array(stress_rows, dtype=np.float32)
        if frame_path.exists():
            frame_rows = self._read_numeric_rows(frame_path)
            self._frame_ranges = np.array(frame_rows, dtype=np.float32)

        if self.stress_norm is None and self._stress_rows.size > 0:
            resampled = []
            for row in self._stress_rows:
                stress_row = np.array(row, dtype=np.float32)
                resampled.append(self._resample_1d(stress_row, self.curve_length))
            if resampled:
                values = np.concatenate(resampled)
                stress_min = float(np.min(values))
                stress_max = float(np.max(values))
                self.stress_norm = (stress_min, stress_max)

        gif_paths = sorted(gifs_dir.glob("*.gif"), key=self._gif_sort_key)
        if not gif_paths:
            return

        max_index = len(self._stress_rows) - 1
        if self._frame_ranges is not None and len(self._frame_ranges) > 0:
            max_index = min(max_index, len(self._frame_ranges) - 1)

        self._vm_samples = []
        for gif_path in gif_paths:
            idx = self._parse_index(gif_path.stem)
            if idx is None:
                continue
            if idx > max_index:
                continue
            self._vm_samples.append((idx, gif_path))

        if not self._vm_samples:
            # Fallback: map by order if filenames are non-numeric
            usable = min(len(gif_paths), len(self._stress_rows))
            for i in range(usable):
                self._vm_samples.append((i, gif_paths[i]))

        self.samples = [path for _, path in self._vm_samples]

    def _gif_sort_key(self, path: Path) -> Tuple[int, str]:
        idx = self._parse_index(path.stem)
        return (idx if idx is not None else 1_000_000_000, path.name)

    def _parse_index(self, stem: str) -> Optional[int]:
        match = re.search(r"\d+", stem)
        if match:
            return int(match.group())
        return None

    def _read_numeric_rows(self, path: Path) -> List[List[float]]:
        rows: List[List[float]] = []
        if not path.exists():
            return rows
        with open(path, "r", newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                cleaned = [value.strip() for value in row if value.strip() != ""]
                if not cleaned:
                    continue
                try:
                    values = [float(value) for value in cleaned]
                except ValueError:
                    # Skip header or malformed rows
                    continue
                rows.append(values)
        return rows

    def _load_gif_frame(self, path: Path, frame: int = 0) -> np.ndarray:
        with Image.open(path) as img:
            try:
                img.seek(frame)
            except EOFError:
                img.seek(0)
            frame_img = img.convert("L")
            return np.array(frame_img, dtype=np.float32) / 255.0

    def _build_vm_curve(self, sample_idx: int) -> np.ndarray:
        """Build stress-only curve [1, L] for a sample."""
        if self._stress_rows is None or sample_idx >= len(self._stress_rows):
            return np.zeros((1, self.curve_length), dtype=np.float32)

        stress = np.array(self._stress_rows[sample_idx], dtype=np.float32)
        stress = self._resample_1d(stress, self.curve_length)

        if self.stress_norm is not None:
            stress_min, stress_max = self.stress_norm
            if stress_max > stress_min:
                stress = (stress - stress_min) / (stress_max - stress_min)
                stress = stress * 2 - 1
            else:
                stress = stress * 0.0

        return stress.reshape(1, -1)


class EMA:
    """Exponential moving average for model parameters."""
    
    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = (
                    self.decay * self.shadow[name] + 
                    (1 - self.decay) * param.data
                )
    
    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data
                param.data = self.shadow[name]
    
    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


class Trainer:
    """Main trainer for Voronoi diffusion model."""
    
    def __init__(self, config_path: str = "configs/model.yaml"):
        # Load config
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        # Setup accelerator
        self.accelerator = Accelerator(
            mixed_precision=self.config['hardware']['mixed_precision'],
            gradient_accumulation_steps=1,
            log_with="wandb" if self.config['logging']['use_wandb'] else None
        )
        
        # Set seed
        set_seed(42)
        
        # Build models
        self._build_models()
        
        # Setup optimizer
        params = list(self.unet.parameters()) + list(self.curve_encoder.parameters())
        self.optimizer = torch.optim.AdamW(
            params,
            lr=self.config['training']['learning_rate'],
            weight_decay=self.config['training']['weight_decay']
        )

        # Setup dataloaders
        self._setup_data()

        # Prepare with accelerator
        (
            self.unet,
            self.curve_encoder,
            self.optimizer,
            self.train_loader,
            self.val_loader
        ) = self.accelerator.prepare(
            self.unet,
            self.curve_encoder,
            self.optimizer,
            self.train_loader,
            self.val_loader
        )

        # Setup EMA AFTER accelerator.prepare() so shadows are on correct device
        self.ema_unet = EMA(self.unet, self.config['training']['ema_decay'])
        self.ema_curve_encoder = EMA(self.curve_encoder, self.config['training']['ema_decay'])
        
        # Track steps
        self.global_step = 0
        self.epoch = 0
        
        # Output dir
        self.output_dir = Path(self.config['checkpoint']['save_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def _build_models(self):
        """Build UNet, CurveEncoder, and Diffusion."""
        unet_cfg = self.config['model']['unet']
        curve_cfg = self.config['model']['curve_encoder']
        diff_cfg = self.config['model']['diffusion']
        
        # Curve encoder
        self.curve_encoder = CurveEncoder(
            curve_length=self.config['data']['curve_length'],
            hidden_dims=tuple(curve_cfg['hidden_dims']),
            output_dim=curve_cfg['output_dim'],
            dropout=curve_cfg['dropout'],
            use_attention=curve_cfg['use_attention']
        )
        
        # UNet
        cross_attn_context_dim = curve_cfg['hidden_dims'][-1]  # Derive from curve encoder
        self.unet = UNet(
            in_channels=unet_cfg['in_channels'],
            out_channels=unet_cfg['out_channels'],
            dim=unet_cfg['dim'],
            dim_mults=tuple(unet_cfg['dim_mults']),
            cond_dim=curve_cfg['output_dim'],
            groups=unet_cfg['groups'],
            attn_resolutions=tuple(unet_cfg['attn_resolutions']),
            image_size=self.config['data']['image_size'],
            cross_attn_context_dim=cross_attn_context_dim
        )
        
        # Diffusion
        self.diffusion = GaussianDiffusion(
            model=self.unet,
            image_size=self.config['data']['image_size'],
            timesteps=diff_cfg['timesteps'],
            schedule=diff_cfg['schedule'],
            objective=diff_cfg['objective'],
            clip_denoised=diff_cfg['clip_denoised'],
            loss_type=diff_cfg.get('loss_type', 'mse'),
            use_dynamic_thres=diff_cfg.get('use_dynamic_thres', False),
            dynamic_thres_percentile=diff_cfg.get('dynamic_thres_percentile', 0.9)
        )
    
    def _setup_data(self):
        """Setup train and validation dataloaders."""
        data_cfg = self.config['data']
        train_dir = Path(data_cfg['train_dir'])
        val_dir = Path(data_cfg['val_dir'])
        reference_frame = data_cfg.get('reference_frame')
        if reference_frame:
            data_root = Path(data_cfg.get('data_root', "./data"))
            train_dir = data_root / reference_frame / "training"
            val_dir = data_root / reference_frame / "validation"

        # Create dummy data if directories don't exist (for testing)
        if not train_dir.exists():
            self.accelerator.print(f"Train dir {train_dir} not found, creating dummy data...")
            self._create_dummy_data(train_dir, n_samples=100)

        if not val_dir.exists():
            self.accelerator.print(f"Val dir {val_dir} not found, creating dummy data...")
            self._create_dummy_data(val_dir, n_samples=20)

        geometry_field = data_cfg.get('geometry_field', 'topo')

        # Use fixed stress bounds if provided, otherwise compute from data
        stress_bounds = data_cfg.get('stress_bounds')
        if stress_bounds is not None:
            stress_norm = tuple(stress_bounds)
            self.accelerator.print(f"Using fixed stress bounds: {stress_norm}")
        else:
            stress_norm = None  # Will be computed from training data

        train_dataset = VoronoiDataset(
            train_dir,
            image_size=self.config['data']['image_size'],
            curve_length=self.config['data']['curve_length'],
            augment=True,
            geometry_field=geometry_field,
            stress_norm=stress_norm,
        )
        # Get stress_norm from dataset (either passed in or computed from data)
        stress_norm = train_dataset.stress_norm

        val_dataset = VoronoiDataset(
            val_dir,
            image_size=self.config['data']['image_size'],
            curve_length=self.config['data']['curve_length'],
            augment=False,
            geometry_field=geometry_field,
            stress_norm=stress_norm,
        )
        
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['data']['batch_size'],
            shuffle=True,
            num_workers=self.config['data']['num_workers'],
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['data']['batch_size'],
            shuffle=False,
            num_workers=self.config['data']['num_workers'],
            pin_memory=True
        )
    
    def _create_dummy_data(self, path: Path, n_samples: int = 100):
        """Create dummy data for testing."""
        path.mkdir(parents=True, exist_ok=True)
        image_size = self.config['data']['image_size']
        curve_length = self.config['data']['curve_length']

        for i in range(n_samples):
            # Random mask
            mask = np.random.rand(image_size, image_size) > 0.5
            Image.fromarray((mask * 255).astype(np.uint8)).save(
                path / f"sample_{i:04d}.png"
            )

            # Random stress curve (1D)
            stress = np.cumsum(np.random.randn(curve_length)) * 0.01
            np.savetxt(path / f"sample_{i:04d}.csv", stress.reshape(1, -1), delimiter=',')
    
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single training step."""
        self.optimizer.zero_grad()
        
        mask = batch['mask']
        curve = batch['curve']
        
        # Encode curve
        cond, cond_features = self.curve_encoder.encode_with_features(curve)

        # Classifier-free guidance dropout
        null_cond_prob = self.config['training'].get('null_cond_prob', 0.0)
        if null_cond_prob > 0:
            drop_mask = torch.rand(cond.shape[0], device=cond.device) < null_cond_prob
            if drop_mask.any():
                cond = cond.clone()
                cond[drop_mask] = 0.0
                if cond_features is not None:
                    cond_features = cond_features.clone()
                    cond_features[drop_mask] = 0.0
        
        # Compute diffusion loss
        loss, loss_dict = self.diffusion.training_loss(
            mask, cond=cond, cond_features=cond_features
        )
        
        # Backward
        self.accelerator.backward(loss)
        
        # Gradient clipping
        if self.config['training']['gradient_clip'] > 0:
            self.accelerator.clip_grad_norm_(
                list(self.unet.parameters()) + list(self.curve_encoder.parameters()),
                self.config['training']['gradient_clip']
            )
        
        self.optimizer.step()
        self.ema_unet.update()
        self.ema_curve_encoder.update()
        
        return loss_dict
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation."""
        self.unet.eval()
        self.curve_encoder.eval()
        
        total_loss = 0
        n_batches = 0
        
        for batch in self.val_loader:
            mask = batch['mask']
            curve = batch['curve']
            
            cond, cond_features = self.curve_encoder.encode_with_features(curve)
            loss, _ = self.diffusion.training_loss(mask, cond=cond, cond_features=cond_features)
            
            total_loss += loss.item()
            n_batches += 1
        
        self.unet.train()
        self.curve_encoder.train()
        
        return {'val_loss': total_loss / max(n_batches, 1)}
    
    @torch.no_grad()
    def sample(self, n_samples: int = 4) -> torch.Tensor:
        """Generate samples."""
        self.ema_unet.apply_shadow()
        self.unet.eval()
        self.curve_encoder.eval()

        self.ema_curve_encoder.apply_shadow()
        
        # Get conditioning from validation set
        batch = next(iter(self.val_loader))
        curve = batch['curve'][:n_samples]
        
        cond, cond_features = self.curve_encoder.encode_with_features(curve)
        
        samples = self.diffusion.sample(
            n_samples,
            cond=cond,
            cond_features=cond_features,
            use_ddim=True,
            ddim_steps=50,
            guidance_scale=self.config.get('sampling', {}).get('guidance_scale', 1.0)
        )
        
        self.ema_unet.restore()
        self.ema_curve_encoder.restore()
        self.unet.train()
        self.curve_encoder.train()
        
        return samples
    
    def save_checkpoint(self, name: str = "checkpoint"):
        """Save model checkpoint."""
        self.accelerator.wait_for_everyone()
        
        if self.accelerator.is_main_process:
            checkpoint = {
                'epoch': self.epoch,
                'global_step': self.global_step,
                'unet': self.accelerator.unwrap_model(self.unet).state_dict(),
                'curve_encoder': self.accelerator.unwrap_model(self.curve_encoder).state_dict(),
                'optimizer': self.optimizer.state_dict(),
                'ema_unet_shadow': self.ema_unet.shadow,
                'ema_curve_encoder_shadow': self.ema_curve_encoder.shadow,
                'config': self.config
            }
            
            path = self.output_dir / f"{name}_epoch{self.epoch}.pt"
            torch.save(checkpoint, path)
            self.accelerator.print(f"Saved checkpoint to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location='cpu')
        
        self.accelerator.unwrap_model(self.unet).load_state_dict(checkpoint['unet'])
        self.accelerator.unwrap_model(self.curve_encoder).load_state_dict(checkpoint['curve_encoder'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        if 'ema_unet_shadow' in checkpoint:
            self.ema_unet.shadow = checkpoint['ema_unet_shadow']
        elif 'ema_shadow' in checkpoint:
            self.ema_unet.shadow = checkpoint['ema_shadow']
        if 'ema_curve_encoder_shadow' in checkpoint:
            self.ema_curve_encoder.shadow = checkpoint['ema_curve_encoder_shadow']
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        
        self.accelerator.print(f"Loaded checkpoint from {path}")
    
    def train(self):
        """Main training loop."""
        self.accelerator.print("Starting training...")
        
        # Initialize wandb
        if self.config['logging']['use_wandb']:
            self.accelerator.init_trackers(
                self.config['logging']['project'],
                config=self.config
            )
        
        n_epochs = self.config['training']['epochs']
        
        for epoch in range(self.epoch, n_epochs):
            self.epoch = epoch
            
            pbar = tqdm(
                self.train_loader, 
                disable=not self.accelerator.is_main_process,
                desc=f"Epoch {epoch}/{n_epochs}"
            )
            
            epoch_loss = 0
            n_batches = 0
            
            for batch in pbar:
                loss_dict = self.train_step(batch)
                epoch_loss += loss_dict['mse']
                n_batches += 1
                self.global_step += 1
                
                pbar.set_postfix({'loss': loss_dict['mse']})
                
                # Log
                if self.config['logging']['use_wandb'] and self.global_step % 10 == 0:
                    self.accelerator.log(loss_dict, step=self.global_step)
            
            # Validation
            if epoch % self.config['training']['eval_every'] == 0:
                val_metrics = self.validate()
                self.accelerator.print(f"Epoch {epoch}: train_loss={epoch_loss/n_batches:.4f}, val_loss={val_metrics['val_loss']:.4f}")
                
                if self.config['logging']['use_wandb']:
                    self.accelerator.log(val_metrics, step=self.global_step)
            
            # Save checkpoint
            if epoch % self.config['training']['save_every'] == 0:
                self.save_checkpoint()
        
        # Final save
        self.save_checkpoint("final")
        
        if self.config['logging']['use_wandb']:
            self.accelerator.end_training()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train Voronoi diffusion model")
    parser.add_argument("--config", type=str, default="configs/model.yaml")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()
    
    trainer = Trainer(args.config)
    
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    trainer.train()


if __name__ == "__main__":
    main()
