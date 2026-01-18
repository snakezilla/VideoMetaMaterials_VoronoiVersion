# Voronoi Microstructure Generator for Inverse Design
# Adapted from provided Colab script for batch generation and parameterization

import numpy as np
import math
from typing import List, Tuple, Dict, Optional, Any
from dataclasses import dataclass, field
from pathlib import Path
import json

try:
    import ezdxf
    from scipy.spatial import Voronoi
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union
except ImportError as e:
    print(f"Missing dependency: {e}. Install with: pip install ezdxf scipy shapely")
    raise


@dataclass
class VoronoiParams:
    """Parameters for Voronoi microstructure generation."""
    seed: int = 42
    border_size: float = 80.0  # mm
    num_x_cells: int = 10
    num_y_cells: int = 10
    noise_level_fraction: float = 0.4  # Fraction of cell width
    interface_type: str = "triangle"  # "triangle" or "straight"
    interface_thickness: float = 0.4  # mm
    suture_wavelength: float = 1.4425  # mm (for triangle)
    suture_amplitude: float = 0.8  # mm (for triangle)
    material_assignment: Optional[List[int]] = None  # Material ID per cell


@dataclass
class VoronoiResult:
    """Result from Voronoi generation."""
    dxf_path: Path
    params: VoronoiParams
    seed_coords: np.ndarray
    volume_fraction: float
    cell_adjacency: Dict[int, List[int]]
    material_map: Dict[int, int]


class VoronoiGenerator:
    """Generate Voronoi microstructures with configurable interfaces."""
    
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate(self, params: VoronoiParams, sample_id: str = "sample") -> VoronoiResult:
        """Generate a single Voronoi microstructure."""
        np.random.seed(params.seed)
        
        cell_width = params.border_size / params.num_x_cells
        
        # Generate seed points
        seed_coords, all_points = self._generate_points(params, cell_width)
        
        # Create Voronoi diagram
        vor = Voronoi(all_points)
        
        # Assign materials
        material_map = self._assign_materials(params, len(seed_coords))
        
        # Build adjacency
        cell_adjacency = self._build_adjacency(vor, len(seed_coords))
        
        # Generate DXF
        dxf_path, volume_fraction = self._create_dxf(
            vor, params, cell_width, sample_id, material_map
        )
        
        return VoronoiResult(
            dxf_path=dxf_path,
            params=params,
            seed_coords=seed_coords,
            volume_fraction=volume_fraction,
            cell_adjacency=cell_adjacency,
            material_map=material_map
        )
    
    def generate_batch(
        self, 
        n_samples: int, 
        base_params: Optional[VoronoiParams] = None,
        randomize: bool = True
    ) -> List[VoronoiResult]:
        """Generate a batch of Voronoi microstructures."""
        if base_params is None:
            base_params = VoronoiParams()
        
        results = []
        for i in range(n_samples):
            params = self._randomize_params(base_params, i) if randomize else base_params
            params.seed = base_params.seed + i  # Ensure different seeds
            result = self.generate(params, sample_id=f"voronoi_{i:04d}")
            results.append(result)
            
            if (i + 1) % 10 == 0:
                print(f"Generated {i + 1}/{n_samples} samples")
        
        return results
    
    def _generate_points(
        self, params: VoronoiParams, cell_width: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate Voronoi seed points with noise."""
        noise_level = cell_width * params.noise_level_fraction
        points = []
        
        for y in range(params.num_y_cells):
            for x in range(params.num_x_cells):
                px = (x + 0.5) * cell_width + np.random.uniform(-noise_level, noise_level)
                py = (y + 0.5) * cell_width + np.random.uniform(-noise_level, noise_level)
                
                # Clamp to bounds
                px = max(1, min(params.border_size - 1, px))
                py = max(1, min(params.border_size - 1, py))
                points.append([px, py])
        
        seed_coords = np.array(points)
        
        # Add boundary points
        ext = cell_width * 2
        boundary = [
            [-ext, -ext],
            [-ext, params.border_size + ext],
            [params.border_size + ext, -ext],
            [params.border_size + ext, params.border_size + ext]
        ]
        all_points = np.vstack([seed_coords, boundary])
        
        return seed_coords, all_points
    
    def _assign_materials(
        self, params: VoronoiParams, n_cells: int
    ) -> Dict[int, int]:
        """Assign materials to cells."""
        if params.material_assignment is not None:
            return {i: params.material_assignment[i] for i in range(n_cells)}
        
        # Random binary assignment
        return {i: np.random.randint(0, 2) for i in range(n_cells)}
    
    def _build_adjacency(
        self, vor: Voronoi, n_cells: int
    ) -> Dict[int, List[int]]:
        """Build cell adjacency graph."""
        adjacency: Dict[int, List[int]] = {i: [] for i in range(n_cells)}
        
        for point_pair in vor.ridge_points:
            i, j = point_pair
            if i < n_cells and j < n_cells:
                adjacency[i].append(j)
                adjacency[j].append(i)
        
        return adjacency
    
    def _create_dxf(
        self, 
        vor: Voronoi, 
        params: VoronoiParams,
        cell_width: float,
        sample_id: str,
        material_map: Dict[int, int]
    ) -> Tuple[Path, float]:
        """Create DXF file from Voronoi diagram."""
        doc = ezdxf.new('R2010')
        doc.header['$INSUNITS'] = 4  # mm
        doc.header['$MEASUREMENT'] = 1  # Metric
        msp = doc.modelspace()
        
        # Create layers for materials
        doc.layers.new('MATERIAL_0', dxfattribs={'color': 1})  # Red
        doc.layers.new('MATERIAL_1', dxfattribs={'color': 5})  # Blue
        doc.layers.new('INTERFACE', dxfattribs={'color': 7})   # White
        
        processed_edges = set()
        polygons = []
        
        # Process ridges
        for ridge_idx, ridge_vertices in enumerate(vor.ridge_vertices):
            if -1 in ridge_vertices:
                continue
            
            v1 = vor.vertices[ridge_vertices[0]]
            v2 = vor.vertices[ridge_vertices[1]]
            edge_id = tuple(sorted([tuple(v1), tuple(v2)]))
            
            if edge_id in processed_edges:
                continue
            
            # Create interface geometry
            if params.interface_type == "triangle":
                poly_points = self._create_triangle_interface(
                    v1, v2, params.suture_wavelength, 
                    params.suture_amplitude, params.interface_thickness
                )
            else:
                poly_points = self._create_straight_interface(
                    v1, v2, params.interface_thickness
                )
            
            try:
                poly = Polygon(poly_points)
                if poly.is_valid:
                    trimmed = self._trim_to_border(poly, params.border_size)
                    if trimmed is not None and not trimmed.is_empty:
                        polygons.append(trimmed)
            except Exception:
                pass
            
            processed_edges.add(edge_id)
        
        # Create border
        border_poly = self._create_square_border(
            params.border_size, params.interface_thickness
        )
        
        # Union all polygons
        try:
            voronoi_union = unary_union(polygons)
            full_union = unary_union([voronoi_union, border_poly])
            volume_fraction = voronoi_union.area / (params.border_size ** 2)
        except Exception:
            full_union = unary_union(polygons + [border_poly])
            volume_fraction = 0.0
        
        # Add to DXF
        self._add_geometry_to_dxf(msp, full_union, 'INTERFACE')
        
        # Save
        filename = f"{sample_id}_{params.interface_type}_{params.interface_thickness}mm.dxf"
        dxf_path = self.output_dir / filename
        doc.saveas(str(dxf_path))
        
        # Save metadata
        self._save_metadata(dxf_path, params, material_map, volume_fraction)
        
        return dxf_path, volume_fraction
    
    def _create_triangle_interface(
        self, start: np.ndarray, end: np.ndarray, 
        wavelength: float, amplitude: float, thickness: float
    ) -> List[Tuple[float, float]]:
        """Create triangle wave interface polygon."""
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = math.sqrt(dx**2 + dy**2)
        
        if length == 0:
            return []
        
        num_waves = max(1, round(length / wavelength))
        unit_x, unit_y = dx / length, dy / length
        perp_x, perp_y = -unit_y, unit_x
        
        wave_up, wave_down = [], []
        half_t = thickness / 2
        
        for i in range(num_waves + 1):
            t = i / num_waves
            base_x = start[0] + t * dx
            base_y = start[1] + t * dy
            
            if i == 0 or i == num_waves:
                offset = 0
            else:
                offset = (amplitude / 2) * (-1 if i % 2 == 0 else 1)
            
            offset_x = base_x + offset * perp_x
            offset_y = base_y + offset * perp_y
            
            wave_up.append((offset_x + half_t * perp_x, offset_y + half_t * perp_y))
            wave_down.append((offset_x - half_t * perp_x, offset_y - half_t * perp_y))
        
        return wave_up + wave_down[::-1] + [wave_up[0]]
    
    def _create_straight_interface(
        self, start: np.ndarray, end: np.ndarray, thickness: float
    ) -> List[Tuple[float, float]]:
        """Create straight interface rectangle."""
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = math.sqrt(dx**2 + dy**2)
        
        if length == 0:
            return []
        
        unit_x, unit_y = dx / length, dy / length
        perp_x, perp_y = -unit_y, unit_x
        half_t = thickness / 2
        
        return [
            (start[0] + half_t * perp_x, start[1] + half_t * perp_y),
            (end[0] + half_t * perp_x, end[1] + half_t * perp_y),
            (end[0] - half_t * perp_x, end[1] - half_t * perp_y),
            (start[0] - half_t * perp_x, start[1] - half_t * perp_y),
            (start[0] + half_t * perp_x, start[1] + half_t * perp_y)
        ]
    
    def _create_square_border(self, size: float, thickness: float) -> Polygon:
        """Create square border frame."""
        outer = box(0, 0, size, size)
        inner = box(thickness, thickness, size - thickness, size - thickness)
        return outer.difference(inner)
    
    def _trim_to_border(self, poly: Polygon, size: float) -> Optional[Polygon]:
        """Trim polygon to border bounds."""
        border = box(0, 0, size, size)
        if border.contains(poly):
            return poly
        if not border.intersects(poly):
            return None
        return poly.intersection(border)
    
    def _add_geometry_to_dxf(self, msp: Any, geometry: Any, layer: str) -> None:
        """Add Shapely geometry to DXF modelspace."""
        if hasattr(geometry, 'exterior'):
            coords = list(geometry.exterior.coords)
            msp.add_lwpolyline(coords, dxfattribs={'layer': layer})
            for interior in geometry.interiors:
                msp.add_lwpolyline(list(interior.coords), dxfattribs={'layer': layer})
        elif hasattr(geometry, 'geoms'):
            for geom in geometry.geoms:
                self._add_geometry_to_dxf(msp, geom, layer)
    
    def _save_metadata(
        self, dxf_path: Path, params: VoronoiParams,
        material_map: Dict[int, int], volume_fraction: float
    ) -> None:
        """Save generation metadata as JSON."""
        meta_path = dxf_path.with_suffix('.json')
        meta = {
            'seed': params.seed,
            'border_size': params.border_size,
            'num_x_cells': params.num_x_cells,
            'num_y_cells': params.num_y_cells,
            'interface_type': params.interface_type,
            'interface_thickness': params.interface_thickness,
            'volume_fraction': volume_fraction,
            'material_map': material_map
        }
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
    
    def _randomize_params(
        self, base: VoronoiParams, idx: int
    ) -> VoronoiParams:
        """Create randomized variant of parameters."""
        return VoronoiParams(
            seed=base.seed + idx,
            border_size=base.border_size,
            num_x_cells=np.random.randint(6, 15),
            num_y_cells=np.random.randint(6, 15),
            noise_level_fraction=np.random.uniform(0.2, 0.5),
            interface_type=np.random.choice(["triangle", "straight"]),
            interface_thickness=np.random.uniform(0.2, 0.8),
            suture_wavelength=np.random.uniform(1.0, 2.0),
            suture_amplitude=np.random.uniform(0.4, 1.2),
            material_assignment=None
        )


def main():
    """Test the generator."""
    import argparse
    parser = argparse.ArgumentParser(description="Voronoi Microstructure Generator")
    parser.add_argument("--output", type=str, default="./data/raw", help="Output directory")
    parser.add_argument("--n_samples", type=int, default=10, help="Number of samples")
    parser.add_argument("--test", action="store_true", help="Run test generation")
    args = parser.parse_args()
    
    generator = VoronoiGenerator(Path(args.output))
    
    if args.test:
        print("Running test generation...")
        result = generator.generate(VoronoiParams(), "test_sample")
        print(f"Generated: {result.dxf_path}")
        print(f"Volume fraction: {result.volume_fraction:.4f}")
        print(f"Seed coords shape: {result.seed_coords.shape}")
    else:
        print(f"Generating {args.n_samples} samples...")
        results = generator.generate_batch(args.n_samples)
        print(f"Generated {len(results)} samples in {args.output}")


if __name__ == "__main__":
    main()
