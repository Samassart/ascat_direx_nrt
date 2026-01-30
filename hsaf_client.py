from datetime import datetime, timedelta
import os
import re
from pathlib import Path
from ftplib import FTP
from tqdm import tqdm
import xarray as xr
import gc
import logging

logger = logging.getLogger(__name__)

"""
HSAFFTPDownloader: A class to download HSAF data from an FTP server.
This class connects to the HSAF FTP server, lists files, filters them by date and tile,
and downloads the relevant files to a local directory.
""" 


class HSAFFTPDownloader:
    def __init__(self, 
                 user: str, 
                 password: str, 
                 tiles: list, 
                 remote_path: str, 
                 lookback_days: str = None,
                 local_dir: str = "hsaf_downloaded"):
        self.ftp_server = "ftphsaf.meteoam.it"
        self.user = user
        self.password = password
        self.tiles = set(tiles)
        self.remote_path = remote_path
        self.temporal_freq = lookback_days
        self.local_dir = local_dir
        self.filename_pattern = re.compile(r".*_(\d{8})\d+_.*_(E\d{3}N\d{3})\.nc$")

        os.makedirs(self.local_dir, exist_ok=True)

    def connect(self):
        self.ftp = FTP(self.ftp_server)
        self.ftp.login(self.user, self.password)
        self.ftp.cwd(self.remote_path)
        logger.info("Connection to the FTP server established.")

    def list_all_relevant_files(self):
        """List and parse all FTP files matching pattern and selected tiles."""
        all_files = self.ftp.nlst()
        file_info = []

        for fname in all_files:
            match = self.filename_pattern.match(fname)
            if not match:
                continue
            date_str, tile = match.groups()
            if tile not in self.tiles:
                continue
            date = datetime.strptime(date_str, "%Y%m%d")
            file_info.append((tile, date, fname))
        return file_info

    def filter_by_temporal_range(self, file_info):
        """Filter files by temporal frequency if specified."""
        if not self.temporal_freq:
            return file_info

        try:
            days = int(self.temporal_freq.replace("D", ""))
            latest_date = max(date for _, date, _ in file_info)
            cutoff = latest_date - timedelta(days=days)
            return [
                (tile, date, fname) for tile, date, fname in file_info if date >= cutoff
            ]
        except Exception as e:
            logger.warning(f"Invalid temporal frequency '{self.temporal_freq}': {e}")
            logger.warning("Falling back to all available files.")
            return file_info

    def group_files_by_tile(self, file_info):
        """Group files by tile in a dictionary."""
        grouped = {}
        for tile, date, fname in file_info:
            grouped.setdefault(tile, []).append((date, fname))
        return grouped

    def get_files_in_range(self):
        """Master method that ties everything together."""
        raw_files = self.list_all_relevant_files()
        filtered_files = self.filter_by_temporal_range(raw_files)
        return self.group_files_by_tile(filtered_files)
    

    def download_files(self):
        """Download the list of (tile, date, filename) to local_dir."""
        files_to_load = self.get_files_in_range()
        
        total_to_download = sum(len(files) for files in files_to_load.values())
        logger.info(f"Total files to check: {total_to_download}")
        
        total_downloaded = 0
        total_skipped = 0
        
        for tile in files_to_load:
            tile_directory = Path(self.local_dir) / tile 
            long_tile_directory = Path(self.local_dir) / f"{tile}"
            if not tile_directory.exists() and not long_tile_directory.exists():
                tile_directory.mkdir(parents=True, exist_ok=True)

            if long_tile_directory.exists():
                tile_directory = long_tile_directory
            
            list_of_couple = files_to_load[tile]
            logger.info(f"Checking {len(list_of_couple)} files for tile {tile}")
            
            downloaded_this_tile = 0
            for date, fname in tqdm(list_of_couple, desc=f"Downloading {tile} ({self.temporal_freq})"):
                local_path = os.path.join(tile_directory, fname)
                if os.path.exists(local_path):
                    total_skipped += 1
                    continue
                with open(local_path, 'wb') as f:
                    self.ftp.retrbinary(f"RETR {fname}", f.write)
                downloaded_this_tile += 1
                total_downloaded += 1
            
            logger.info(f"Tile {tile}: downloaded {downloaded_this_tile}, skipped {len(list_of_couple) - downloaded_this_tile}")
        
        logger.info(f"Download summary: {total_downloaded} new files, {total_skipped} already exist")

    def validate_and_sanitize_files(self, delete_corrupted: bool = True) -> bool:
        """
        Validate NetCDF files and sanitize fill value attributes.
        
        For each file:
        1. Check if it can be opened (integrity check)
        2. Fix conflicting _FillValue/missing_value attributes
        
        Parameters
        ----------
        delete_corrupted : bool
            If True, delete files that fail to open
        
        Returns
        -------
        bool
            True if all files are valid, False if any were corrupted
        """
        nc_files = list(Path(self.local_dir).glob("**/*.nc"))
        corrupted_files = []
        
        for filepath in tqdm(nc_files, desc="Validating and sanitizing files"):
            try:
                # Open without CF decoding to access raw attributes
                with xr.open_dataset(filepath, decode_cf=False) as ds:
                    ds.load()
                    
                    # Sanitize fill value attributes
                    modified = self._fix_fill_value_attrs(ds)
                    
                    if modified:
                        tmp_path = filepath.with_suffix(".tmp.nc")
                        ds.to_netcdf(tmp_path, engine="netcdf4")
                        tmp_path.replace(filepath)
                
                gc.collect()
                
            except Exception as e:
                corrupted_files.append((filepath, str(e)))
        
        # Report and handle corrupted files
        if corrupted_files:
            logger.warning(f"Found {len(corrupted_files)} corrupted file(s):")
            for filepath, error in corrupted_files:
                logger.warning(f"  {filepath}: {error}")
            
            if delete_corrupted:
                for filepath, _ in corrupted_files:
                    filepath.unlink()
                logger.info(f"Deleted {len(corrupted_files)} corrupted file(s).")
        else:
            logger.info("All files passed validation.")
        
        return len(corrupted_files) == 0

    def _fix_fill_value_attrs(self, ds: xr.Dataset) -> bool:
        """
        Fix conflicting _FillValue and missing_value attributes.
        
        Rules:
        - If both exist and differ: keep _FillValue, remove missing_value
        - If only missing_value exists: rename to _FillValue
        
        Returns True if any modifications were made.
        """
        modified = False
        
        for var_name in ds.data_vars:
            attrs = ds[var_name].attrs
            fill_value = attrs.get("_FillValue")
            missing_value = attrs.get("missing_value")
            
            if fill_value is not None and missing_value is not None:
                if fill_value != missing_value:
                    attrs.pop("missing_value", None)
                    modified = True
            
            elif fill_value is None and missing_value is not None:
                attrs["_FillValue"] = missing_value
                attrs.pop("missing_value", None)
                modified = True
        
        return modified
    

    """
    only run these if data is not found anymore
    """
    def _diagnose_ftp_connection(self):
        """Diagnose FTP connection and file listing issues."""
        self.connect()
        
        # Check what files are actually on the server
        logger.info(f"Connected to {self.ftp_server}")
        logger.info(f"Current directory: {self.ftp.pwd()}")
        
        all_files = self.ftp.nlst()
        logger.info(f"Total files found: {len(all_files)}")
        
        if all_files:
            logger.info(f"First 5 filenames:")
            for fname in all_files[:5]:
                logger.info(f"  {fname}")
            
            logger.info(f"Last 5 filenames:")
            for fname in all_files[-5:]:
                logger.info(f"  {fname}")
        
        # Check pattern matching
        matched = 0
        unmatched_examples = []
        for fname in all_files[:20]:  # Check first 20
            match = self.filename_pattern.match(fname)
            if match:
                matched += 1
                logger.info(f"✓ MATCHED: {fname} -> date={match.group(1)}, tile={match.group(2)}")
            else:
                unmatched_examples.append(fname)
        
        logger.info(f"\nPattern matching: {matched}/{min(20, len(all_files))} files matched")
        
        if unmatched_examples:
            logger.info(f"Examples of unmatched filenames:")
            for fname in unmatched_examples[:5]:
                logger.info(f"  ✗ {fname}")
        
        self.ftp.quit()

    def _diagnose_tile_availability(self):
        """Check which tiles have recent data."""
        self.connect()
        raw_files = self.list_all_relevant_files()
        
        # Group by tile and find latest date per tile
        from collections import defaultdict
        tile_dates = defaultdict(list)
        
        for tile, date, fname in raw_files:
            tile_dates[tile].append(date)
        
        logger.info(f"\nTile availability (showing latest date per tile):")
        for tile in sorted(tile_dates.keys()):
            latest = max(tile_dates[tile])
            count = len(tile_dates[tile])
            logger.info(f"  {tile}: {count} files, latest = {latest}")
        
        # Check your requested tiles
        logger.info(f"\nYour requested tiles:")
        for tile in self.tiles:
            if tile in tile_dates:
                latest = max(tile_dates[tile])
                count = len(tile_dates[tile])
                logger.info(f"  ✓ {tile}: {count} files, latest = {latest}")
            else:
                logger.warning(f"  ✗ {tile}: NO FILES FOUND!")
        
        self.ftp.quit()