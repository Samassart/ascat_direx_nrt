"""
Z-Score Aggregation to NUTS3 Regions

For each day:
1. Load all tile z-score files and merge
2. Reproject to shapefile CRS
3. Compute mean z-score per NUTS3 region
4. Save as one GeoPackage per day
"""

import logging
from pathlib import Path
from datetime import datetime
import re
from typing import Optional
import tempfile

import numpy as np
import xarray as xr
import geopandas as gpd
import rioxarray  # Enables ds.rio accessor
from rasterio.enums import Resampling
from rasterstats import zonal_stats

logger = logging.getLogger(__name__)


def _get_dates_from_zscore_dir(zscore_dir: Path, tiles: list) -> set:
    """Find all unique dates that have z-score files."""
    dates = set()
    for tile in tiles:
        tile_dir = zscore_dir / tile
        if not tile_dir.exists():
            continue
        for f in tile_dir.glob("Z_*.nc"):
            match = re.search(r"(\d{8})", f.name)
            if match:
                dates.add(match.group(1))
    return dates


def _get_existing_dates(output_dir: Path) -> set:
    """Get dates that already have output files."""
    existing = set()
    for f in output_dir.glob("zscore_nuts3_*.gpkg"):
        match = re.search(r"(\d{8})", f.name)
        if match:
            existing.add(match.group(1))
    return existing


def _load_and_merge_tiles(zscore_dir: Path, tiles: list, date_str: str) -> Optional[xr.DataArray]:
    """Load z-score files for a date and merge into single mosaic."""
    from rioxarray.merge import merge_arrays
    
    datasets = []
    
    for tile in tiles:
        tile_dir = zscore_dir / tile
        # Find file for this date
        files = list(tile_dir.glob(f"Z_{tile}_{date_str}_*.nc"))
        if not files:
            continue
        
        ds = xr.open_dataset(files[0])
        
        # Get CRS from spatial_ref
        crs = None
        if 'spatial_ref' in ds.data_vars:
            crs = ds['spatial_ref'].attrs.get('spatial_ref')
        elif 'spatial_ref' in ds.coords:
            crs = ds.coords['spatial_ref'].attrs.get('spatial_ref')
        
        # Get z_score variable
        if 'z_score' in ds:
            da = ds['z_score']
            if crs:
                da = da.rio.write_crs(crs)
            da = da.rio.set_spatial_dims(x_dim='x', y_dim='y')
            datasets.append(da)
        
        ds.close()
    
    if not datasets:
        logger.warning(f"No z-score files found for date {date_str}")
        return None
    
    # Merge tiles using rioxarray (handles different sizes properly)
    if len(datasets) == 1:
        merged = datasets[0]
    else:
        merged = merge_arrays(datasets)
    
    logger.debug(f"Merged {len(datasets)} tiles for {date_str}")
    return merged


def _reproject_to_crs(da: xr.DataArray, target_crs: str) -> xr.DataArray:
    """Reproject DataArray to target CRS."""
    return da.rio.reproject(target_crs, resampling=Resampling.bilinear)


def _compute_zonal_stats(da: xr.DataArray, gdf: gpd.GeoDataFrame) -> list:
    """Compute mean z-score per polygon using rasterstats."""
    # Write to temporary GeoTIFF for rasterstats
    with tempfile.NamedTemporaryFile(suffix='.tif', delete=False) as tmp:
        da.rio.to_raster(tmp.name)
        stats = zonal_stats(gdf, tmp.name, stats=['mean'], nodata=np.nan)
    
    # Extract mean values
    means = [s['mean'] for s in stats]
    return means


def aggregate_to_nuts3(
    zscore_dir: str,
    shapefile_path: str,
    output_dir: str,
    tiles: list,
    id_column: str = "NUTS_ID",
    incremental: bool = True,
):
    """
    Aggregate z-scores to NUTS3 regions, one GeoPackage per day.
    
    Parameters
    ----------
    zscore_dir : str
        Directory containing z-score outputs (with tile subdirectories)
    shapefile_path : str
        Path to NUTS3 shapefile
    output_dir : str
        Directory to save output GeoPackages
    tiles : list
        List of tile names to process
    id_column : str
        Column name in shapefile for region IDs
    incremental : bool
        If True, only process new dates not already in output_dir
    """
    zscore_path = Path(zscore_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load shapefile template
    logger.info(f"Loading shapefile: {shapefile_path}")
    gdf_template = gpd.read_file(shapefile_path)
    target_crs = gdf_template.crs
    logger.info(f"Target CRS: {target_crs}, {len(gdf_template)} regions")
    
    # Drop FID column if present (conflicts with GeoPackage internal FID)
    if 'FID' in gdf_template.columns:
        gdf_template = gdf_template.drop(columns=['FID'])
        logger.debug("Dropped 'FID' column (reserved by GeoPackage)")
    
    # Verify ID column exists
    if id_column not in gdf_template.columns:
        available = [c for c in gdf_template.columns if c != 'geometry']
        raise ValueError(f"Column '{id_column}' not found. Available: {available}")
    
    # Find all dates with z-score data
    all_dates = _get_dates_from_zscore_dir(zscore_path, tiles)
    logger.info(f"Found z-score data for {len(all_dates)} dates")
    
    # Check existing outputs if incremental
    if incremental:
        existing_dates = _get_existing_dates(output_path)
        dates_to_process = all_dates - existing_dates
        logger.info(f"Skipping {len(existing_dates)} existing, processing {len(dates_to_process)} new dates")
    else:
        dates_to_process = all_dates
    
    if not dates_to_process:
        logger.info("No new dates to process")
        return
    
    # Process each date
    processed = 0
    for date_str in sorted(dates_to_process):
        try:
            logger.info(f"Processing {date_str}")
            
            # Load and merge tiles
            da = _load_and_merge_tiles(zscore_path, tiles, date_str)
            if da is None:
                continue
            
            # Reproject to shapefile CRS
            da_reproj = _reproject_to_crs(da, target_crs.to_string())
            
            # Compute zonal statistics
            means = _compute_zonal_stats(da_reproj, gdf_template)
            
            # Create output GeoDataFrame
            gdf_out = gdf_template.copy()
            gdf_out['z_score_mean'] = means
            gdf_out['date'] = date_str
            gdf_out = gdf_out.set_crs(target_crs)
            
            # Save to individual file
            out_file = output_path / f"zscore_nuts3_{date_str}.gpkg"
            gdf_out.to_file(out_file, driver="GPKG")
            logger.debug(f"Saved: {out_file}")
            
            processed += 1
            
        except Exception as e:
            logger.error(f"Error processing {date_str}: {e}", exc_info=True)
            continue
    
    logger.info(f"Aggregation complete: {processed} dates processed")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")
    
    # Example usage
    aggregate_to_nuts3(
        zscore_dir="zscore_outputs",
        shapefile_path="static/ADO_shape_geo.shp",
        output_dir="nuts3_outputs",
        tiles=["E042N012", "E048N012", "E048N018", "E036N012", "E042N006", "E036N006"],
        id_column="NUTS_ID",
        incremental=True,
    )