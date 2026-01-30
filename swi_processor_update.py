"""
Soil Water Index (SWI) Processing Module

Calculates SWI from Surface Soil Moisture (SSM) using the ASCAT DIREX methodology
with iterative exponential filtering.
"""

import gc
import logging
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
from datetime import datetime, timedelta
from tqdm import tqdm
from dataclasses import dataclass
from typing import Optional

# Get logger for this module
logger = logging.getLogger(__name__)

# Constants
MIN_HISTORY_DAYS = 7
WKT_STRING = (
    'PROJCS["Azimuthal_Equidistant",'
    'GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",'
    'SPHEROID["WGS_1984",6378137.0,298.257223563]],'
    'PRIMEM["Greenwich",0.0],UNIT["Degree",0.017453292519943295]],'
    'PROJECTION["Azimuthal_Equidistant"],'
    'PARAMETER["false_easting",5837287.81977],'
    'PARAMETER["false_northing",2121415.69617],'
    'PARAMETER["central_meridian",24.0],'
    'PARAMETER["latitude_of_origin",53.0],'
    'UNIT["Meter",1.0]]'
)

# QFLAG lookup tables
QFLAG_NORMS = {
    1: 1.5820, 2: 2.5282, 5: 5.5167, 10: 10.5083,
    15: 15.5055, 20: 20.5042, 40: 40.5014,
    60: 60.5013, 100: 100.5008
}

QFLAG_LIMITS = {
    1: 35.0, 2: 40.0, 5: 45.0, 10: 50.0,
    15: 53.0, 20: 55.0, 40: 60.0,
    60: 65.0, 100: 70.0
}


@dataclass
class TileMetadata:
    """Spatial metadata for a tile."""
    width: int
    height: int
    n_pixels: int
    spatial_dims: tuple
    x_coord: np.ndarray
    y_coord: np.ndarray
    spatial_ref_attrs: dict
    x_attrs: dict = None
    y_attrs: dict = None
    template_ds: xr.Dataset = None  # Reference dataset for output structure


@dataclass
class SSM_scene:
    """A single SSM observation."""
    ssm: np.ndarray  # Flattened SSM values
    timestamp: pd.Timestamp
    julian_day: float


class IterationState:
    """Manages iteration state for SWI calculation."""
    
    def __init__(self, n_pixels: int):
        self.swi = np.full(n_pixels, np.nan, dtype=np.float64)
        self.jd = np.full(n_pixels, np.nan, dtype=np.float64)
        self.qflag = np.zeros(n_pixels, dtype=np.float64)
    
    @classmethod
    def from_file(cls, filepath: Path) -> Optional['IterationState']:
        """
        Load iteration state from an `.npz` file.

        The `.npz` file is expected to contain the following arrays:
        - `swi`: A 1D numpy array of type `float64` representing the Soil Water Index values.
        - `jd`: A 1D numpy array of type `float64` representing the Julian day numbers.
        - `qflag`: A 1D numpy array of type `float64` representing the quality flags.

        Parameters:
        - filepath (Path): Path to the `.npz` file.

        Returns:
        - Optional[IterationState]: An instance of `IterationState` if the file exists 
          and is valid, otherwise `None`.
        """
        if not filepath.exists():
            return None
        data = np.load(filepath)
        state = cls(len(data['swi']))
        state.swi = data['swi'].copy()
        state.jd = data['jd'].copy()
        state.qflag = data['qflag'].copy()
        return state
    
    def save(self, filepath: Path):
        """Save iteration state to npz file."""
        np.savez(filepath, swi=self.swi, jd=self.jd, qflag=self.qflag)


class SWIProcessing:
    """
    Calculate Soil Water Index (SWI) from Surface Soil Moisture (SSM).
    
    Uses the ASCAT DIREX SWI methodology with iterative filtering.
    Processes one file at a time for minimal memory usage.
    """
    
    def __init__(
        self,
        input_dir: str,
        output_dir: str,
        T_values: list = None,
        use_dekads: bool = True,
    ):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.T_values = T_values or [10]
        self.use_dekads = use_dekads
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"SWI Processor initialized: input={input_dir}, output={output_dir}")
        logger.info(f"T-values: {self.T_values}, dekads: {use_dekads}")

    def process_all_tiles(self, tile_list: list):
        """Process all tiles in the input directory."""
        for tile_name in tile_list:
            tiles = [d.name for d in self.input_dir.glob(tile_name) if d.is_dir()]
            logger.info(f"Processing {len(tiles)} tiles: {tiles}")
            
            for tile in tiles:
                try:
                    self.process_tile(tile)
                except Exception as e:
                    logger.error(f"Error processing {tile}: {e}", exc_info=True)
                finally:
                    gc.collect()
        
        logger.info("All tiles processed")
    
    def process_tile(self, tile: str, lookback_days: int = None):
        """Process a single tile - main orchestration method."""
        logger.info(f"Starting tile: {tile}")
        
        tile_output_dir = self.output_dir / tile
        tile_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Get all input files
        nc_files = self._get_tile_files(tile, lookback_days)
        if not nc_files:
            logger.warning(f"No files found for tile {tile}")
            return
        
        # Check what's already processed
        existing_dates = self._get_existing_output_dates(tile_output_dir)
        
        # Find new files to process
        new_files = self._filter_new_files(nc_files, existing_dates)
        
        if not new_files:
            logger.info(f"No new files to process for tile {tile}")
            return
        
        logger.info(f"Found {len(new_files)} new files to process (out of {len(nc_files)} total)")
        
        # For SWI calculation, we need historical context
        # Include some older files for warm-up, but only output new dates
        warmup_files, process_dates = self._prepare_processing_list(nc_files, new_files)
        
        # Load spatial metadata from first file
        metadata = self._load_tile_metadata(warmup_files[0])
        
        # Process each T-value
        for tval in self.T_values:
            self._process_tvalue(
                tile=tile,
                tval=tval,
                nc_files=warmup_files,
                metadata=metadata,
                output_dir=tile_output_dir,
                output_dates=process_dates  # Only output these dates
            )
        
        logger.info(f"Completed tile: {tile}")
    
    def _get_existing_output_dates(self, output_dir: Path) -> set:
        """Get set of dates that already have output files."""
        existing_dates = set()
        
        # Pattern: TILE_SWI_T010_YYYYMMDD.nc or TILE_SWI_T010_YYYY_DNN.nc
        for f in output_dir.glob("*_SWI_*.nc"):
            # Try daily format: TILE_SWI_T010_YYYYMMDD.nc
            parts = f.stem.split('_')
            if len(parts) >= 4:
                date_part = parts[3]  # YYYYMMDD or YYYY
                if len(date_part) == 8 and date_part.isdigit():
                    existing_dates.add(date_part)
                elif len(date_part) == 4 and date_part.isdigit() and len(parts) >= 5:
                    # Dekad format: YYYY_DNN
                    dekad_part = parts[4]  # DNN
                    existing_dates.add(f"{date_part}_{dekad_part}")
        
        logger.debug(f"Found {len(existing_dates)} existing output dates")
        return existing_dates
    
    def _filter_new_files(self, nc_files: list, existing_dates: set) -> list:
        """Filter to only files that don't have corresponding outputs."""
        new_files = []
        
        for f in nc_files:
            # Extract date from input file
            file_date = self._extract_date_from_hsaf_filename(f)
            if file_date is None:
                # Can't determine date, include it to be safe
                new_files.append(f)
                continue
            
            date_str = file_date.strftime('%Y%m%d')
            
            if self.use_dekads:
                # Check dekad
                year = file_date.year
                dekad = self._date_to_dekad(file_date)
                dekad_key = f"{year}_D{dekad:02d}"
                if dekad_key not in existing_dates:
                    new_files.append(f)
            else:
                # Check daily
                if date_str not in existing_dates:
                    new_files.append(f)
        
        return new_files
    
    def _extract_date_from_hsaf_filename(self, filepath: Path) -> Optional[datetime]:
        """Extract date from HSAF filename (timestamp before _EU_)."""
        import re
        
        filename = filepath.stem
        
        # Find timestamp before _EU_: YYYYMMDDHHMMSS_EU_
        pattern = r'(\d{14})_EU_'
        match = re.search(pattern, filename)
        
        if match:
            time_str = match.group(1)
            try:
                return datetime.strptime(time_str[:8], '%Y%m%d')
            except ValueError:
                pass
        
        return None
    
    def _prepare_processing_list(self, all_files: list, new_files: list) -> tuple:
        """
        Prepare list of files to process with warm-up period.
        
        Returns:
            (warmup_files, output_dates): Files to process and dates to output
        """
        # Get dates of new files
        new_dates = set()
        for f in new_files:
            file_date = self._extract_date_from_hsaf_filename(f)
            if file_date:
                new_dates.add(file_date.strftime('%Y%m%d'))
        
        # Calculate warm-up period needed (5 * max T-value days before first new date)
        if new_dates:
            min_new_date = min(datetime.strptime(d, '%Y%m%d') for d in new_dates)
            warmup_days = 5 * max(self.T_values)
            warmup_cutoff = min_new_date - timedelta(days=warmup_days)
            
            # Include files from warmup period
            warmup_files = []
            for f in all_files:
                file_date = self._extract_date_from_hsaf_filename(f)
                if file_date is None or file_date >= warmup_cutoff:
                    warmup_files.append(f)
            
            logger.debug(f"Including {len(warmup_files)} files for processing (with {warmup_days} day warmup)")
        else:
            warmup_files = new_files
        
        return warmup_files, new_dates

    def _get_tile_files(self, tile: str, lookback_days: int = None) -> list:
        """Find and filter NetCDF files for a tile."""
        if lookback_days is None:
            lookback_days = 5 * max(self.T_values)
        
        cutoff_date = datetime.now() - timedelta(days=lookback_days)
        logger.debug(f"Loading files from last {lookback_days} days")
        
        all_files = sorted(self.input_dir.glob(f"{tile}/**/*.nc"))
        if not all_files:
            return []
        
        filtered_files = []
        for f in all_files:
            file_date = self._parse_date_from_filename(f)
            if file_date is None or file_date >= cutoff_date:
                filtered_files.append(f)
        
        logger.info(f"Selected {len(filtered_files)}/{len(all_files)} files for {tile}")
        return filtered_files
    
    def _parse_date_from_filename(self, filepath: Path) -> Optional[datetime]:
        """Extract date from filename (expects format: TILE_YYYYMMDD_*.nc)."""
        try:
            date_str = filepath.stem.split('_')[1]
            return datetime.strptime(date_str, '%Y%m%d')
        except (IndexError, ValueError):
            return None
    
    def _load_tile_metadata(self, nc_file: Path) -> TileMetadata:
        """Extract spatial metadata from a reference NetCDF file."""
        logger.debug(f"Loading metadata from {nc_file.name}")
        
        with xr.open_dataset(nc_file) as ds:
            ssm = ds['surface_soil_moisture']
            
            # Determine spatial dimensions
            if 'x' in ssm.dims and 'y' in ssm.dims:
                width, height = len(ssm.x), len(ssm.y)
                spatial_dims = ('y', 'x')
                x_coord = ds.coords['x'].values.copy()
                y_coord = ds.coords['y'].values.copy()
                x_attrs = dict(ds.coords['x'].attrs)
                y_attrs = dict(ds.coords['y'].attrs)
            elif 'lon' in ssm.dims and 'lat' in ssm.dims:
                width, height = len(ssm.lon), len(ssm.lat)
                spatial_dims = ('lat', 'lon')
                x_coord = ds.coords['lon'].values.copy()
                y_coord = ds.coords['lat'].values.copy()
                x_attrs = dict(ds.coords['lon'].attrs)
                y_attrs = dict(ds.coords['lat'].attrs)
            else:
                raise ValueError(f"Cannot determine spatial dimensions from {ssm.dims}")
            
            # Get spatial reference attrs
            spatial_ref_attrs = {}
            if 'spatial_ref' in ds.coords:
                spatial_ref_attrs = dict(ds.coords['spatial_ref'].attrs)
            elif 'spatial_ref' in ds.data_vars:
                spatial_ref_attrs = dict(ds['spatial_ref'].attrs)
            elif 'crs' in ds.coords:
                spatial_ref_attrs = dict(ds.coords['crs'].attrs)
            if 'azimuthal_equidistant' in ds:
                spatial_ref_attrs.update(dict(ds['azimuthal_equidistant'].attrs))
            
            # Keep a minimal template reference (just for grid_mapping detection)
            template_ds = ds.drop_vars([v for v in ds.data_vars])
        
        logger.debug(f"Tile dimensions: {width}x{height} ({width*height} pixels)")
        
        return TileMetadata(
            width=width,
            height=height,
            n_pixels=width * height,
            spatial_dims=spatial_dims,
            x_coord=x_coord,
            y_coord=y_coord,
            spatial_ref_attrs=spatial_ref_attrs,
            x_attrs=x_attrs,
            y_attrs=y_attrs,
            template_ds=template_ds
        )
    
    def _load_ssm_observation(self, nc_file: Path) -> SSM_scene:
        """Load and normalize SSM from a single NetCDF file."""
        with xr.open_dataset(nc_file) as ds:
            ssm_da = ds['surface_soil_moisture']
            
            # Extract timestamp
            time_val = ssm_da.time.values
            if isinstance(time_val, np.ndarray):
                time_val = time_val.flat[0]
            timestamp = pd.Timestamp(time_val)
            
            # Get SSM as flattened array
            ssm_2d = ssm_da.values.squeeze()
            ssm_flat = ssm_2d.flatten().astype(np.float64)
            
            # Normalize units
            ssm_flat = self._normalize_ssm_units(ssm_flat, ssm_da.attrs)

        return SSM_scene(
            ssm=ssm_flat,
            timestamp=timestamp,
            julian_day=self._to_julian_day(timestamp)
        )
    
    def _normalize_ssm_units(self, ssm: np.ndarray, attrs: dict) -> np.ndarray:
        """
        Normalize SSM values to percentage (0-100).
        
        Input data (after xarray decoding):
        - Valid SSM: 0-100 (percent saturation)
        - Nodata: 655.35 (65535 * 0.01)
        """
        # Mask nodata (655.35) and any invalid values
        ssm[ssm > 100] = np.nan
        ssm[ssm < 0] = np.nan
        
        return ssm
    
    def _process_tvalue(
        self,
        tile: str,
        tval: int,
        nc_files: list,
        metadata: TileMetadata,
        output_dir: Path,
        output_dates: set = None
    ):
        """Process all observations for a single T-value.
        
        Parameters
        ----------
        output_dates : set, optional
            If provided, only output files for these dates (YYYYMMDD format).
            If None, output all dates.
        """
        logger.info(f"Processing T={tval} for {tile}")
        
        # Initialize iteration state
        iter_state = self._get_iteration_state(tile, tval, metadata.n_pixels)
        
        # Track for output
        first_obs_jd = None
        skipped_count = 0
        output_count = 0
        dekad_outputs = {} if self.use_dekads else None
        
        # Process each file
        for file_idx, nc_file in enumerate(tqdm(nc_files, desc=f"T={tval}")):
            obs = self._load_ssm_observation(nc_file)
            
            # Track first observation for history check
            if first_obs_jd is None:
                first_obs_jd = obs.julian_day
            
            # Skip if not enough history
            if obs.julian_day - first_obs_jd < MIN_HISTORY_DAYS:
                skipped_count += 1
                continue
            
            # Calculate SWI
            swi_flat = self._apply_swi_filter(obs.ssm, obs.julian_day, tval, iter_state)
            
            # Clip valid values to [0, 100], but preserve NaN
            valid_mask = np.isfinite(swi_flat)
            swi_flat[valid_mask] = np.clip(swi_flat[valid_mask], 0.0, 100.0)
            
            swi_2d = swi_flat.reshape(metadata.height, metadata.width)
            
            # Skip if no valid data
            if not np.any(np.isfinite(swi_2d)):
                continue
            
            # Check if we should output this date
            obs_date_str = obs.timestamp.strftime('%Y%m%d')
            should_output = output_dates is None or obs_date_str in output_dates
            
            # Track/save output
            if self.use_dekads:
                # For dekads, always track (we filter at save time)
                self._track_dekad_output(obs.timestamp, swi_2d, obs.julian_day, dekad_outputs)
            elif should_output:
                self._save_output(
                    tile, tval, swi_2d, obs.timestamp, obs.julian_day,
                    iter_state, metadata, output_dir
                )
                output_count += 1
            
            # Periodic garbage collection
            if (file_idx + 1) % 100 == 0:
                gc.collect()
        
        # Save dekadal outputs (filter to only new dekads)
        if self.use_dekads:
            self._save_dekad_outputs(
                tile, tval, dekad_outputs, iter_state, metadata, output_dir,
                output_dates=output_dates
            )
        
        # Report
        if skipped_count > 0:
            logger.debug(f"Skipped {skipped_count} files (insufficient history)")
        
        if not self.use_dekads:
            logger.info(f"Completed T={tval} for {tile}: {output_count} new outputs")
    
    def _get_iteration_state(self, tile: str, tval: int, n_pixels: int) -> IterationState:
        """Create fresh iteration state - never load from file to avoid stale data issues."""
        logger.debug(f"Creating new iteration state ({n_pixels} pixels)")
        return IterationState(n_pixels)

    def _apply_swi_filter(
        self,
        ssm: np.ndarray,
        current_jd: float,
        tval: float,
        state: IterationState,
        gain_threshold: float = 0.01
    ) -> np.ndarray:
        """
        Apply exponential recursive filter to update SWI.
        
        Parameters
        ----------
        ssm : np.ndarray
            SSM values for one timestep (n_pixels,)
        current_jd : float
            Julian day for this observation
        tval : float
            T-value in days (filter time constant)
        state : IterationState
            Current iteration state - modified in place
        gain_threshold : float
            Minimum gain value; below this, reset filter
        
        Returns
        -------
        np.ndarray
            Updated SWI values (n_pixels,)
        """
        valid_idx = np.where(np.isfinite(ssm))[0]
        
        if len(valid_idx) == 0:
            return state.swi.copy()
        
        # Initialize first observations
        first_obs_mask = np.isnan(state.swi[valid_idx])
        first_obs_idx = valid_idx[first_obs_mask]
        
        state.swi[first_obs_idx] = ssm[first_obs_idx]
        state.jd[first_obs_idx] = current_jd
        state.qflag[first_obs_idx] = 1.0
        
        # Update existing observations
        update_idx = valid_idx[~first_obs_mask]
        if len(update_idx) > 0:
            self._update_swi_values(ssm, current_jd, tval, state, update_idx, gain_threshold)
        
        return state.swi.copy()
    
    def _update_swi_values(
        self,
        ssm: np.ndarray,
        current_jd: float,
        tval: float,
        state: IterationState,
        idx: np.ndarray,
        gain_threshold: float
    ):
        """Update SWI values for pixels with existing observations."""
        time_diff = current_jd - state.jd[idx]
        gain = np.exp(-time_diff / tval)
        
        # High gain: standard recursive filter
        high_gain_mask = gain >= gain_threshold
        if np.any(high_gain_mask):
            hg_idx = idx[high_gain_mask]
            g = gain[high_gain_mask]
            state.swi[hg_idx] = g * state.swi[hg_idx] + (1 - g) * ssm[hg_idx]
            state.jd[hg_idx] = current_jd
            state.qflag[hg_idx] = g * state.qflag[hg_idx] + 1.0
        
        # Low gain: reset to SSM (gap too large)
        low_gain_mask = ~high_gain_mask
        if np.any(low_gain_mask):
            lg_idx = idx[low_gain_mask]
            state.swi[lg_idx] = ssm[lg_idx]
            state.jd[lg_idx] = current_jd
            state.qflag[lg_idx] = 1.0

    def _track_dekad_output(
        self,
        timestamp: pd.Timestamp,
        swi_2d: np.ndarray,
        julian_day: float,
        dekad_outputs: dict
    ):
        """Track the last SWI for each dekad."""
        year = timestamp.year
        dekad = self._date_to_dekad(timestamp)
        dekad_outputs[(year, dekad)] = {
            'swi': swi_2d.copy(),
            'time': timestamp,
            'jd': julian_day
        }
    
    def _save_dekad_outputs(
        self,
        tile: str,
        tval: int,
        dekad_outputs: dict,
        iter_state: IterationState,
        metadata: TileMetadata,
        output_dir: Path,
        output_dates: set = None
    ):
        """Save dekadal outputs, optionally filtering to only new dekads.
        
        Parameters
        ----------
        output_dates : set, optional
            If provided, only save dekads that contain dates from this set.
        """
        saved_count = 0
        
        for (year, dekad), data in dekad_outputs.items():
            # Check if this dekad should be output
            if output_dates is not None:
                dekad_key = f"{year}_D{dekad:02d}"
                # Check if any date in output_dates falls in this dekad
                dekad_has_new_date = False
                for date_str in output_dates:
                    try:
                        date = datetime.strptime(date_str, '%Y%m%d')
                        if date.year == year and self._date_to_dekad(date) == dekad:
                            dekad_has_new_date = True
                            break
                    except ValueError:
                        continue
                
                if not dekad_has_new_date:
                    continue
            
            self._save_output(
                tile, tval, data['swi'], data['time'], data['jd'],
                iter_state, metadata, output_dir,
                year=year, dekad=dekad
            )
            saved_count += 1
        
        logger.info(f"Saved {saved_count} dekadal outputs for T={tval}")
    
    def _save_output(
        self,
        tile: str,
        tval: int,
        swi_2d: np.ndarray,
        timestamp: pd.Timestamp,
        julian_day: float,
        iter_state: IterationState,
        metadata: TileMetadata,
        output_dir: Path,
        year: int = None,
        dekad: int = None
    ):
        """Save SWI output to NetCDF file."""
        # Compute QFLAG percentage
        qflag_norm = QFLAG_NORMS.get(tval, tval + 0.5)
        qflag_2d = (iter_state.qflag.reshape(metadata.height, metadata.width) 
                    / qflag_norm * 100.0)
        qflag_2d = np.clip(qflag_2d, 0.0, 100.0)
        
        # Store as float32
        swi_out = swi_2d.astype(np.float32)
        qflag_out = qflag_2d.astype(np.float32)
        
        # Build coordinates (reuse from metadata, no deep copy needed)
        if metadata.spatial_dims == ('y', 'x'):
            coords = {
                'y': ('y', metadata.y_coord, metadata.y_attrs or {}),
                'x': ('x', metadata.x_coord, metadata.x_attrs or {}),
                'time': timestamp,
            }
        else:
            coords = {
                'lat': ('lat', metadata.y_coord, metadata.y_attrs or {}),
                'lon': ('lon', metadata.x_coord, metadata.x_attrs or {}),
                'time': timestamp,
            }
        
        # Determine grid_mapping name from template
        if metadata.template_ds is not None:
            if 'spatial_ref' in metadata.template_ds.coords or 'spatial_ref' in metadata.template_ds.data_vars:
                grid_mapping = 'spatial_ref'
            elif 'azimuthal_equidistant' in metadata.template_ds.data_vars:
                grid_mapping = 'azimuthal_equidistant'
            else:
                grid_mapping = 'spatial_ref'
        else:
            grid_mapping = 'spatial_ref'
        
        # Create dataset directly (faster than deep copy)
        ds = xr.Dataset(
            {
                f'swi_t{tval:03d}': (metadata.spatial_dims, swi_out, {
                    'long_name': f'Soil Water Index (T={tval} days)',
                    'units': 'percent',
                    'valid_range': [0.0, 100.0],
                    'grid_mapping': grid_mapping,
                }),
                f'qflag_t{tval:03d}': (metadata.spatial_dims, qflag_out, {
                    'long_name': 'Quality Flag',
                    'units': 'percent',
                    'valid_range': [0.0, 100.0],
                    'grid_mapping': grid_mapping,
                }),
            },
            coords=coords,
            attrs={
                'title': f'Soil Water Index T={tval}',
                'institution': 'TU Wien',
                'source': 'Sentinel-1 SSM',
                'processing_date': datetime.now().isoformat(),
                'Conventions': 'CF-1.8',
            }
        )
        
        # Add spatial reference
        ds['spatial_ref'] = xr.DataArray(
            data=0,
            dims=(),
            attrs=metadata.spatial_ref_attrs
        )
        
        # Generate filename
        if dekad is not None:
            filename = f"{tile}_SWI_T{tval:03d}_{year}_D{dekad:02d}.nc"
        else:
            date_str = timestamp.strftime('%Y%m%d')
            filename = f"{tile}_SWI_T{tval:03d}_{date_str}.nc"
        
        # Save
        output_path = output_dir / filename
        logger.debug(f"Saving: {output_path}")
        ds.to_netcdf(output_path)

    def _date_to_dekad(self, date) -> int:
        """Convert a date to dekad number (1-36)."""
        day = date.day
        if day <= 10:
            dekad_in_month = 1
        elif day <= 20:
            dekad_in_month = 2
        else:
            dekad_in_month = 3
        return (date.month - 1) * 3 + dekad_in_month
    
    def _to_julian_day(self, date) -> float:
        """Convert datetime to Julian day number."""
        return pd.Timestamp(date).to_julian_date()
    
    def get_qflag_norm(self, tval: int) -> float:
        """Get QFLAG normalization value for T-value."""
        return QFLAG_NORMS.get(tval, tval + 0.5)
    
    def get_qflag_limit(self, tval: int) -> float:
        """Get QFLAG limit for flagging low quality SWI."""
        return QFLAG_LIMITS.get(tval, 50.0)