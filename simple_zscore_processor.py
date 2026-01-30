"""
Z-Score Processor for SWI Data

Computes z-score anomalies from SWI using pre-computed daily climatology.
Output format matches SWI input files exactly.
"""

from pathlib import Path
from datetime import datetime
import re
import logging
import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)

# Variable name options
SWI_VAR_NAMES = ["swi_t010", "swi_010", "SWI_010"]
MEAN_VAR_NAMES = ["mean_ssm", "SSM_mean"]
STD_VAR_NAMES = ["std_ssm", "SSM_std"]


def _get_var(ds: xr.Dataset, names: list) -> xr.DataArray:
    """Get variable from dataset, trying multiple possible names."""
    for name in names:
        if name in ds:
            return ds[name]
    raise KeyError(f"None of {names} found in dataset. Available: {list(ds.data_vars)}")


def _parse_date_from_filename(filepath: Path) -> datetime:
    """Extract YYYYMMDD from filename."""
    match = re.search(r"(\d{8})", filepath.name)
    if not match:
        raise ValueError(f"No date found in {filepath.name}")
    return datetime.strptime(match.group(1), "%Y%m%d")


def _get_existing_output_dates(output_dir: Path) -> set:
    """Get set of dates that already have z-score output files."""
    existing_dates = set()
    for f in output_dir.glob("Z_*.nc"):
        match = re.search(r"(\d{8})", f.name)
        if match:
            existing_dates.add(match.group(1))
    return existing_dates


def compute_zscores(
    swi_dir: str,
    stats_dir: str,
    out_dir: str,
    tile: str,
    incremental: bool = True,
):
    """
    Compute z-scores for all SWI files of a tile.
    
    Parameters
    ----------
    swi_dir : str
        Directory containing SWI output files
    stats_dir : str
        Directory containing daily climatology statistics
    out_dir : str
        Directory to save z-score outputs
    tile : str
        Tile name (e.g., 'E048N018')
    incremental : bool
        If True, skip dates that already have outputs
    """
    swi_path = Path(swi_dir)
    stats_path = Path(stats_dir)
    out_path = Path(out_dir) / tile
    out_path.mkdir(parents=True, exist_ok=True)
    
    # Find all SWI files for this tile
    swi_files = sorted(swi_path.glob(f"**/{tile}_SWI_*.nc"))
    
    if not swi_files:
        logger.warning(f"No SWI files found for tile {tile}")
        return
    
    logger.info(f"Found {len(swi_files)} SWI files for tile {tile}")
    
    # Check existing outputs if incremental
    if incremental:
        existing_dates = _get_existing_output_dates(out_path)
        logger.info(f"Found {len(existing_dates)} existing z-score outputs")
    else:
        existing_dates = set()
    
    processed = 0
    skipped = 0
    
    for swi_file in swi_files:
        try:
            # Parse date from filename
            scene_date = _parse_date_from_filename(swi_file)
            date_str = scene_date.strftime("%Y%m%d")
            
            # Skip if already processed
            if date_str in existing_dates:
                skipped += 1
                continue
            
            # Get DOY for stats lookup
            doy = scene_date.timetuple().tm_yday
            doy_str = f"{doy:03d}"
            
            # Find statistics file
            stats_file = stats_path / f"day_{doy_str}" / f"DIREX_{tile}T6_day_{doy_str}_mean_and_std.nc"
            
            if not stats_file.exists():
                logger.debug(f"Missing stats for DOY {doy_str}, skipping {swi_file.name}")
                continue
            
            # Process this file
            out_file = out_path / f"Z_{tile}_{date_str}_doy_{doy_str}.nc"
            _compute_single_zscore(swi_file, stats_file, out_file, tile, scene_date, doy)
            processed += 1
            
        except Exception as e:
            logger.error(f"Error processing {swi_file.name}: {e}")
            continue
    
    logger.info(f"Z-score processing complete: {processed} new, {skipped} skipped (existing)")


def _compute_single_zscore(
    swi_file: Path,
    stats_file: Path,
    out_file: Path,
    tile: str,
    scene_date: datetime,
    doy: int,
):
    """Compute z-score for a single SWI file."""
    
    with xr.open_dataset(swi_file) as ds_swi:
        # Get SWI data
        swi = _get_var(ds_swi, SWI_VAR_NAMES)
        
        # Remove time dimension if present
        if "time" in swi.dims:
            swi = swi.isel(time=0)
        
        # Load statistics
        with xr.open_dataset(stats_file) as ds_stats:
            mean = _get_var(ds_stats, MEAN_VAR_NAMES)
            std = _get_var(ds_stats, STD_VAR_NAMES)
            
            # Compute z-score using numpy (avoids coordinate alignment issues)
            swi_vals = swi.values
            mean_vals = mean.values
            std_vals = std.values
            
            with np.errstate(divide='ignore', invalid='ignore'):
                z_vals = np.where(
                    std_vals > 0,
                    (swi_vals - mean_vals) / std_vals,
                    np.nan
                ).astype(np.float32)
        
        # Create output dataset matching SWI structure exactly
        ds_out = xr.Dataset(
            coords={
                'y': ds_swi.coords['y'],
                'x': ds_swi.coords['x'],
                'time': ds_swi.coords['time'] if 'time' in ds_swi.coords else scene_date,
            }
        )
        
        # Add z-score variable with same structure as swi_t010
        ds_out['z_score'] = xr.DataArray(
            z_vals,
            dims=('y', 'x'),
            coords={'y': ds_swi.coords['y'], 'x': ds_swi.coords['x']},
            attrs={
                'long_name': 'Z-score anomaly',
                'units': 'standard deviations',
                'grid_mapping': 'spatial_ref',
            }
        )
        
        # Copy spatial_ref exactly from SWI file
        if 'spatial_ref' in ds_swi.data_vars:
            ds_out['spatial_ref'] = ds_swi['spatial_ref']
        elif 'spatial_ref' in ds_swi.coords:
            ds_out['spatial_ref'] = xr.DataArray(
                data=0,
                dims=(),
                attrs=dict(ds_swi.coords['spatial_ref'].attrs)
            )
        
        # Set global attributes
        ds_out.attrs = {
            'title': f'Z-score anomaly for {tile}',
            'institution': 'TU Wien',
            'source': 'SWI from DIREX SSM',
            'processing_date': datetime.now().isoformat(),
            'Conventions': 'CF-1.8',
            'scene_date': scene_date.strftime('%Y%m%d'),
            'doy': doy,
        }
        
        # Save with same encoding
        ds_out.to_netcdf(out_file, engine='netcdf4')
        logger.debug(f"Saved {out_file.name}")