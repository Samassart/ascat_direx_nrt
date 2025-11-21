
from datetime import datetime, timedelta
import os
import re
from pathlib import Path
from ftplib import FTP
from tqdm import tqdm
import xarray as xr
import gc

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
        print("FTP connected")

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
            print(f"Invalid temporal frequency '{self.temporal_freq}': {e}")
            print("Falling back to all available files.")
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
        for tile in files_to_load:
            tile_directory = Path(self.local_dir) / tile 
            long_tile_directory = Path(self.local_dir) / f"{tile}"
            if not tile_directory.exists() and not long_tile_directory.exists():
                tile_directory.mkdir(parents=True, exist_ok=True)

            if long_tile_directory.exists():
                tile_directory = long_tile_directory # already standardized
            list_of_couple = files_to_load[tile]
            for date, fname in tqdm(list_of_couple, desc=f"Downloading files for tile {tile} over the last {self.temporal_freq}"):
                # Uncomment the following lines to actually download files
                local_path = os.path.join(tile_directory, fname)
                if os.path.exists(local_path):
                    continue
                with open(local_path, 'wb') as f:
                    self.ftp.retrbinary(f"RETR {fname}", f.write)

    def sanitize_dataset(self):
        """
        Sanitize the dataset by ensuring all NetCDF files have consistent fill values.
        This removes conflicting fill value attributes that cause xarray warnings.
        """
        list_of_nc_files = list(Path(self.local_dir).glob("**/*.nc"))
        
        for fname in tqdm(list_of_nc_files, desc="Sanitizing NetCDF files"):
            try:
                # Open without decoding to access raw attributes
                ds = xr.open_dataset(fname, decode_cf=False)
                ds.load()
                ds.close()
                
                modified = False
                
                for var_name in ds.data_vars:
                    var = ds[var_name]
                    attrs = var.attrs.copy()
                    
                    # Check if both _FillValue and missing_value exist and differ
                    fill_value = attrs.get("_FillValue")
                    missing_value = attrs.get("missing_value")
                    
                    if fill_value is not None and missing_value is not None:
                        if fill_value != missing_value:
                            # Keep _FillValue, remove missing_value
                            attrs.pop("missing_value", None)
                            ds[var_name].attrs = attrs
                            modified = True
                    elif fill_value is None and missing_value is not None:
                        # If only missing_value exists, rename it to _FillValue
                        attrs["_FillValue"] = missing_value
                        attrs.pop("missing_value", None)
                        ds[var_name].attrs = attrs
                        modified = True
                
                if modified:
                    # Write to temporary file and replace original
                    tmp_path = fname.with_suffix(".tmp.nc")
                    ds.to_netcdf(tmp_path, engine="netcdf4")
                    tmp_path.replace(fname)
                    print(f"Sanitized: {fname.name}")
                
                del ds
                gc.collect()
                
            except Exception as e:
                print(f"Error processing {fname}: {e}")
                continue