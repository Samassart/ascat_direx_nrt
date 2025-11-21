import xarray as xr
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pandas as pd
from datetime import datetime, timedelta
import warnings
import gc

warnings.filterwarnings('ignore', message='.*has multiple fill values.*')

class SWIProcessing:
    """
    Calculate Soil Water Index (SWI) from Surface Soil Moisture (SSM).
    Following the ASCAT DIREX SWI methodology with iterative filtering.
    Simple one-file-at-a-time approach - minimal memory usage.
    """
    
    def __init__(self,
                 input_dir: str,
                 output_dir: str,
                 T_values: list = [10],
                 use_dekads: bool = True,
                 scale_factor: float = 100.0):
        """
        Parameters:
        -----------
        input_dir : str
            Directory with NetCDF files
        output_dir : str
            Directory to save outputs
        T_values : list
            List of T-values in days (e.g., [1, 5, 10, 15, 20])
        use_dekads : bool
            If True, output by dekads (36 per year)
        scale_factor : float
            Scale factor for encoding (default: 100.0)
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.T_values = T_values
        self.use_dekads = use_dekads
        self.scale_factor = scale_factor
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize iteration data storage per tile and T-value
        self.iter_data_dir = self.output_dir / 'iter_data'
        self.iter_data_dir.mkdir(parents=True, exist_ok=True)
    
    def date_to_dekad(self, date):
        """Convert a date to dekad number (1-36)."""
        month = date.month
        day = date.day
        
        if day <= 10:
            dekad_in_month = 1
        elif day <= 20:
            dekad_in_month = 2
        else:
            dekad_in_month = 3
        
        dekad_number = (month - 1) * 3 + dekad_in_month
        return dekad_number
    
    def julian_day(self, date):
        """Convert datetime to Julian day number."""
        return pd.Timestamp(date).to_julian_date()
    
    def load_iter_data(self, tile, tval):
        """Load previous iteration data for a tile and T-value."""
        iter_file = self.iter_data_dir / f"{tile}_T{tval:03d}_iter.npz"
        
        if iter_file.exists():
            data = np.load(iter_file)
            return {
                'swi': data['swi'],
                'jd': data['jd'],
                'qflag': data['qflag']
            }
        else:
            return None
    
    def save_iter_data(self, tile, tval, iter_data):
        """Save iteration data for next processing."""
        iter_file = self.iter_data_dir / f"{tile}_T{tval:03d}_iter.npz"
        np.savez(iter_file, 
                 swi=iter_data['swi'],
                 jd=iter_data['jd'],
                 qflag=iter_data['qflag'])
    
    def get_qflag_norm(self, tval):
        """Get QFLAG normalization value for T-value."""
        qflag_norms = {1: 1.5820, 2: 2.5282, 5: 5.5167, 10: 10.5083,
                       15: 15.5055, 20: 20.5042, 40: 40.5014, 
                       60: 60.5013, 100: 100.5008}
        return qflag_norms.get(tval, tval + 0.5)
    
    def get_qflag_limit(self, tval):
        """Get QFLAG limit for flagging low quality SWI."""
        qflag_limits = {1: 35.0, 2: 40.0, 5: 45.0, 10: 50.0,
                        15: 53.0, 20: 55.0, 40: 60.0, 
                        60: 65.0, 100: 70.0}
        return qflag_limits.get(tval, 50.0)
    
    def process_single_observation(self, ssm, current_jd, tval, iter_data, gain_threshold=0.01):
        """
        Process a single observation and update iteration state.
        
        Parameters:
        -----------
        ssm : np.ndarray
            SSM values for one timestep (n_pixels,)
        current_jd : float
            Julian day for this observation
        tval : float
            T-value in days
        iter_data : dict
            Current iteration state (swi, jd, qflag) - modified in place
        gain_threshold : float
            Minimum gain value to consider
        
        Returns:
        --------
        np.ndarray : SWI values for this timestep (n_pixels,)
        """
        # Get valid SSM indices (non-NaN)
        valid_idx = np.where(np.isfinite(ssm))[0]
        
        if len(valid_idx) == 0:
            # No valid data, return current SWI state
            return iter_data['swi'].copy()
        
        # Separate first observations from updates
        first_obs = np.isnan(iter_data['swi'][valid_idx])
        
        # First observations - initialize
        iter_data['swi'][valid_idx[first_obs]] = ssm[valid_idx[first_obs]]
        iter_data['jd'][valid_idx[first_obs]] = current_jd
        iter_data['qflag'][valid_idx[first_obs]] = 1.0
        
        # Updates - vectorized calculation
        update_idx = valid_idx[~first_obs]
        if len(update_idx) > 0:
            time_diff = current_jd - iter_data['jd'][update_idx]
            gain = np.exp(-time_diff / tval)
            
            # Apply gain threshold
            high_gain = gain >= gain_threshold
            low_gain = gain < gain_threshold
            
            # High gain: standard recursive filter
            if np.any(high_gain):
                hg_idx = update_idx[high_gain]
                g = gain[high_gain]
                iter_data['swi'][hg_idx] = (
                    g * iter_data['swi'][hg_idx] + 
                    (1 - g) * ssm[hg_idx]
                )
                iter_data['jd'][hg_idx] = current_jd
                iter_data['qflag'][hg_idx] = (
                    g * iter_data['qflag'][hg_idx] + 1.0
                )
            
            # Low gain: reset to SSM
            if np.any(low_gain):
                lg_idx = update_idx[low_gain]
                iter_data['swi'][lg_idx] = ssm[lg_idx]
                iter_data['jd'][lg_idx] = current_jd
                iter_data['qflag'][lg_idx] = 1.0
        
        # Return current SWI state
        return iter_data['swi'].copy()
    
    def process_tile(self, tile, lookback_days=None):
        """Process a single tile - one file at a time."""
        print(f"\n{'='*60}")
        print(f"Processing tile: {tile}")
        print(f"{'='*60}")
        
        # Create output directory
        tile_output_dir = self.output_dir / tile
        tile_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set lookback period
        if lookback_days is None:
            max_tval = max(self.T_values)
            lookback_days = 5 * max_tval
        
        print(f"Loading last {lookback_days} days of data...")
        
        # Calculate cutoff date
        cutoff_date = datetime.now() - timedelta(days=lookback_days)
        
        # Load all files for this tile
        all_nc_files = sorted(self.input_dir.glob(f"{tile}/**/*.nc"))
        if len(all_nc_files) == 0:
            print(f"No files found for tile {tile}")
            return
        
        # Filter files by date
        nc_files = []
        for f in all_nc_files:
            try:
                date_str = f.stem.split('_')[1]
                file_date = datetime.strptime(date_str, '%Y%m%d')
                if file_date >= cutoff_date:
                    nc_files.append(f)
            except:
                nc_files.append(f)
        
        print(f"Selected {len(nc_files)} files out of {len(all_nc_files)}")
        
        if len(nc_files) == 0:
            print(f"No recent files found for tile {tile}")
            return
        
        # Get metadata from first file
        print("Loading metadata...")
        with xr.open_dataset(nc_files[0]) as ds_meta:
            ssm_meta = ds_meta['surface_soil_moisture']
            
            # Get spatial dimensions
            if 'x' in ssm_meta.dims and 'y' in ssm_meta.dims:
                width = len(ssm_meta.x)
                height = len(ssm_meta.y)
                spatial_dims = ('y', 'x')
                x_coord = ds_meta.coords['x'].values
                y_coord = ds_meta.coords['y'].values
            elif 'lon' in ssm_meta.dims and 'lat' in ssm_meta.dims:
                width = len(ssm_meta.lon)
                height = len(ssm_meta.lat)
                spatial_dims = ('lat', 'lon')
                x_coord = ds_meta.coords['lon'].values
                y_coord = ds_meta.coords['lat'].values
            else:
                raise ValueError("Cannot determine spatial dimensions")
            
            n_pixels = width * height
            
            # Get spatial_ref if exists
            if 'spatial_ref' in ds_meta.coords:
                spatial_ref_attrs = dict(ds_meta.coords['spatial_ref'].attrs)
            else:
                spatial_ref_attrs = {}
        
        # WKT string for spatial reference
        wkt_string = 'PROJCS["Azimuthal_Equidistant",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.017453292519943295]],PROJECTION["Azimuthal_Equidistant"],PARAMETER["false_easting",5837287.81977],PARAMETER["false_northing",2121415.69617],PARAMETER["central_meridian",24.0],PARAMETER["latitude_of_origin",53.0],UNIT["Meter",1.0]]'
        spatial_ref_attrs['spatial_ref'] = wkt_string
        spatial_ref_attrs['crs_wkt'] = wkt_string
        
        # Process each T-value
        for tval in self.T_values:
            print(f"\n{'='*50}")
            print(f"Processing T={tval} days...")
            print(f"{'='*50}")
            
            # Initialize iteration data for this T-value
            iter_data = {
                'swi': np.full(n_pixels, np.nan, dtype=np.float64),
                'jd': np.full(n_pixels, np.nan, dtype=np.float64),
                'qflag': np.zeros(n_pixels, dtype=np.float64)
            }
            
            # Load previous iteration data if exists
            prev_iter = self.load_iter_data(tile, tval)
            if prev_iter is not None:
                iter_data = {
                    'swi': prev_iter['swi'].copy(),
                    'jd': prev_iter['jd'].copy(),
                    'qflag': prev_iter['qflag'].copy()
                }
                print(f"Loaded previous iteration data")
            
            # Track first observation time for safeguard
            first_obs_jd = None
            min_history_days = 7  # Require at least 7 days of history
            skipped_count = 0
            
            # Track dekadal outputs
            if self.use_dekads:
                dekad_last_swi = {}
            
            # Process one file at a time
            debug_file_count = 0
            max_debug_files = 5  # Print debug info for first 5 processed files
            
            for file_idx, nc_file in enumerate(tqdm(nc_files, desc=f"T={tval}")):
                # Load single file
                with xr.open_dataset(nc_file) as ds:
                    ssm = ds['surface_soil_moisture']
                    
                    # Extract time - handle both scalar and array cases
                    time_val = ssm.time.values
                    if isinstance(time_val, np.ndarray):
                        time_val = time_val.flat[0]  # Get first element if array
                    time = pd.Timestamp(time_val)
                    current_jd = self.julian_day(time)
                    
                    # Track first observation
                    if first_obs_jd is None:
                        first_obs_jd = current_jd
                    
                    # Safeguard: Check if we have at least min_history_days of observations
                    days_since_first = current_jd - first_obs_jd
                    if days_since_first < min_history_days:
                        # Skip processing - not enough history yet
                        skipped_count += 1
                        continue
                    
                    # Get SSM data as 1D array
                    ssm_2d = ssm.values.squeeze()  # Remove time dimension if present
                    ssm_flat = ssm_2d.flatten()
                    
                    # DEBUG: Print original values
                    do_debug = debug_file_count < max_debug_files
                    if do_debug:
                        print(f"\n=== DEBUG FILE {debug_file_count + 1} - {time.strftime('%Y-%m-%d')} ===")
                        valid_orig = ssm_flat[np.isfinite(ssm_flat)]
                        if len(valid_orig) > 0:
                            print(f"1. Original SSM - Range: [{np.min(valid_orig):.2f}, {np.max(valid_orig):.2f}], Valid pixels: {len(valid_orig)}")
                            print(f"   Attributes: {ssm.attrs}")
                    
                    # Convert to float64 if needed
                    ssm_flat = ssm_flat.astype(np.float64)
                    
                    # Check if SSM has valid_range attribute to determine units
                    if 'valid_range' in ssm.attrs:
                        valid_range = ssm.attrs['valid_range']
                        if do_debug:
                            print(f"2. Valid range from file: {valid_range}")
                        if valid_range[1] > 100:
                            # Data is in 0.01% units (e.g., 0-10000), convert to percentage
                            ssm_flat = ssm_flat / 100.0
                            if do_debug:
                                valid_scaled = ssm_flat[np.isfinite(ssm_flat)]
                                if len(valid_scaled) > 0:
                                    print(f"3. After scaling (/100) - Range: [{np.min(valid_scaled):.2f}, {np.max(valid_scaled):.2f}]")
                    
                    # Additional safety: mask any invalid values
                    ssm_flat[ssm_flat > 100] = np.nan
                    ssm_flat[ssm_flat < 0] = np.nan
                    
                    if do_debug:
                        valid_clean = ssm_flat[np.isfinite(ssm_flat)]
                        if len(valid_clean) > 0:
                            print(f"4. After masking invalid - Range: [{np.min(valid_clean):.2f}, {np.max(valid_clean):.2f}], Valid pixels: {len(valid_clean)}")
                    
                    # Check SSM range and scale if needed
                    # If SSM is in fraction (0-1), convert to percentage (0-100)
                    valid_ssm = ssm_flat[np.isfinite(ssm_flat)]
                    if len(valid_ssm) > 0:
                        max_ssm = np.max(valid_ssm)
                        if max_ssm <= 1.0:
                            # SSM is in fraction, scale to percentage
                            ssm_flat = ssm_flat * 100.0
                            if do_debug:
                                print(f"5. ADDITIONAL SCALING: SSM was fraction, scaled *100")
                                valid_rescaled = ssm_flat[np.isfinite(ssm_flat)]
                                if len(valid_rescaled) > 0:
                                    print(f"   After *100 - Range: [{np.min(valid_rescaled):.2f}, {np.max(valid_rescaled):.2f}]")
                    
                    # Process this observation
                    swi_flat = self.process_single_observation(
                        ssm_flat,
                        current_jd,
                        tval,
                        iter_data
                    )
                    
                    if do_debug:
                        valid_swi_raw = swi_flat[np.isfinite(swi_flat)]
                        if len(valid_swi_raw) > 0:
                            print(f"6. SWI after filter (before clip) - Range: [{np.min(valid_swi_raw):.2f}, {np.max(valid_swi_raw):.2f}]")
                            # Count extremes
                            n_zero = np.sum(valid_swi_raw == 0)
                            n_hundred = np.sum(valid_swi_raw == 100)
                            n_above_100 = np.sum(valid_swi_raw > 100)
                            n_below_0 = np.sum(valid_swi_raw < 0)
                            print(f"   Exactly 0: {n_zero}, Exactly 100: {n_hundred}, >100: {n_above_100}, <0: {n_below_0}")
                    
                    # Clip SWI to valid range [0, 100]
                    swi_flat = np.clip(swi_flat, 0.0, 100.0)
                    
                    if do_debug:
                        valid_swi_clip = swi_flat[np.isfinite(swi_flat)]
                        if len(valid_swi_clip) > 0:
                            print(f"7. SWI after clipping - Range: [{np.min(valid_swi_clip):.2f}, {np.max(valid_swi_clip):.2f}]")
                            n_zero = np.sum(valid_swi_clip == 0)
                            n_hundred = np.sum(valid_swi_clip == 100)
                            print(f"   Exactly 0: {n_zero}, Exactly 100: {n_hundred}")
                        debug_file_count += 1
                    
                    # Reshape to 2D
                    swi_2d = swi_flat.reshape(height, width)
                    
                    # Skip if no valid data
                    if not np.any(np.isfinite(swi_2d)):
                        continue
                    
                    if self.use_dekads:
                        # Track last SWI for each dekad
                        year = time.year
                        dekad = self.date_to_dekad(time)
                        key = (year, dekad)
                        dekad_last_swi[key] = {
                            'swi': swi_2d.copy(),
                            'time': time,
                            'jd': current_jd
                        }
                    else:
                        # Save daily immediately
                        self._save_single_output(
                            tile, tval, swi_2d, time, current_jd,
                            iter_data, height, width, spatial_dims,
                            x_coord, y_coord, spatial_ref_attrs,
                            tile_output_dir, None, None
                        )
                
                # Force garbage collection every 100 files
                if (file_idx + 1) % 100 == 0:
                    gc.collect()
            
            # Save dekadal outputs if needed
            if self.use_dekads:
                print(f"\nSaving {len(dekad_last_swi)} dekadal outputs for T={tval}...")
                for (year, dekad), dekad_data in dekad_last_swi.items():
                    self._save_single_output(
                        tile, tval, dekad_data['swi'], dekad_data['time'], 
                        dekad_data['jd'], iter_data, height, width, spatial_dims,
                        x_coord, y_coord, spatial_ref_attrs,
                        tile_output_dir, year, dekad
                    )
            
            # Report statistics
            if skipped_count > 0:
                print(f"\nSkipped {skipped_count} files (less than {min_history_days} days of history)")
            
            # Save iteration data for next run
            self.save_iter_data(tile, tval, iter_data)
            
            # Clear memory
            del iter_data
            if self.use_dekads:
                del dekad_last_swi
            gc.collect()
            print(f"Completed T={tval}, memory cleared")
        
        print(f"\n{'='*60}")
        print(f"Completed processing for {tile}")
        print(f"{'='*60}")
    
    def _save_single_output(self, tile, tval, swi_2d, time, current_jd,
                           iter_data, height, width, spatial_dims,
                           x_coord, y_coord, spatial_ref_attrs,
                           tile_output_dir, year=None, dekad=None):
        """Save a single SWI output (daily or dekadal)."""
        
        # Calculate quality flags
        qflag_2d = iter_data['qflag'].reshape(height, width)
        jd_2d = iter_data['jd'].reshape(height, width)
        
        time_diff = current_jd - jd_2d
        valid_mask = np.isfinite(time_diff) & np.isfinite(jd_2d)
        
        qflag_norm = self.get_qflag_norm(tval)
        xqflag_percent = np.full_like(time_diff, np.nan)
        if np.any(valid_mask):
            xqflag = np.exp(-time_diff[valid_mask] / tval) * qflag_2d[valid_mask]
            xqflag_percent[valid_mask] = (100.0 * xqflag / qflag_norm)
        
        # Build coordinates
        coords = {
            'time': [time],
            spatial_dims[1]: x_coord,  # x or lon
            spatial_dims[0]: y_coord   # y or lat
        }
        
        # Dimension names
        dim_names = ['time', spatial_dims[0], spatial_dims[1]]
        
        # Create DataArray
        swi_da = xr.DataArray(
            swi_2d[np.newaxis, :, :],
            dims=dim_names,
            coords=coords,
            name=f'swi_{tval:03d}'
        )
        
        # Add spatial reference
        spatial_ref = xr.DataArray(0, attrs=spatial_ref_attrs)
        swi_da = swi_da.assign_coords(spatial_ref=spatial_ref)
        swi_da.attrs['grid_mapping'] = 'spatial_ref'
        
        # Add metadata
        swi_da.attrs['long_name'] = f'Soil Water Index T={tval} days'
        swi_da.attrs['units'] = '%'
        swi_da.attrs['valid_range'] = [0, 100]
        swi_da.attrs['T_value'] = tval
        
        # Create output filename
        if year is not None and dekad is not None:
            # Dekadal output
            swi_da.attrs['dekad'] = dekad
            swi_da.attrs['year'] = year
            output_file = tile_output_dir / f"SWI_T{int(tval):03d}_{tile}_{int(year)}_dekad_{dekad:02d}.nc"
            
            # Report quality
            valid_swi = np.isfinite(swi_2d)
            qflag_limit = self.get_qflag_limit(tval)
            low_qflag = np.full_like(xqflag_percent, False, dtype=bool)
            low_qflag[valid_mask] = xqflag_percent[valid_mask] <= qflag_limit
            n_low_quality = low_qflag[valid_swi].sum() if np.any(valid_swi) else 0
            print(f"  Saved: {output_file.name} (Valid: {valid_swi.sum()}, Low quality: {n_low_quality})")
        else:
            # Daily output
            date_str = time.strftime("%Y%m%d")
            output_file = tile_output_dir / f"SWI_T{int(tval):03d}_{tile}_{date_str}.nc"
        
        # Save
        swi_da.to_netcdf(output_file)
        del swi_da
    
    def process_all_tiles(self, tile_list=list):
        """Process all tiles in input directory."""
        for tile_name in tile_list:
            tiles = [d.name for d in self.input_dir.glob(f"{tile_name}") if d.is_dir()]
            print(f"Processing {len(tiles)} tiles: {tiles}")
            for tile in tiles:
                try:
                    self.process_tile(tile)
                except Exception as e:
                    print(f"Error processing {tile}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
                finally:
                    gc.collect()
        
        print("\nDone!")