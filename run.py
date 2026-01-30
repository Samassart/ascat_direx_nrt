"""
SWI Processing Pipeline

Downloads SSM data from H-SAF FTP, validates files, and calculates SWI.
"""
# %%
# env: ascat_nrt
import os
import logging
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

from hsaf_client import HSAFFTPDownloader
from swi_processor_update import SWIProcessing
from simple_zscore_processor import compute_zscores
from nuts3_aggregation import aggregate_to_nuts3

def setup_logging(log_dir: str = "logs", level: str = "INFO"):
    """
    Configure logging to both console and file.
    
    Parameters
    ----------
    log_dir : str
        Directory to store log files
    level : str
        Logging level: DEBUG, INFO, WARNING, ERROR
    """
    # Create logs directory
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    # Log filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_path / f"swi_processing_{timestamp}.log"
    
    # Convert string level to logging constant
    log_level = getattr(logging, level.upper(), logging.INFO)
    
    # Configure root logger
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            # Console output
            logging.StreamHandler(),
            # File output
            logging.FileHandler(log_file)
        ]
    )
    
    # Quieten noisy libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("xarray").setLevel(logging.WARNING)
    
    logging.info(f"Logging to: {log_file}")


def main():
    # Setup logging first
    setup_logging(level="INFO")  # Change to "DEBUG" for more detail
    
    logger = logging.getLogger(__name__)
    # Load credentials
    load_dotenv()
    user = os.getenv("HSAF_USER")
    password = os.getenv("HSAF_PASSWORD")
    remote_path = os.getenv("FTP_REMOTE_PATH")
    
    if not all([user, password, remote_path]):
        logger.error("Missing environment variables. Check .env file.")
        return
    
    # Tiles to process
    list_of_tiles = [
        "E042N012",
        "E048N012",
        "E048N018",
        "E036N012",
        "E042N012",
        "E042N006",
        "E036N006"
    ]
    logger.info(f"Tiles to process: {list_of_tiles}")
    
    # Download data
    logger.info("Connecting to H-SAF FTP...")
    hsaf_client = HSAFFTPDownloader(
        user=user,
        password=password,
        remote_path=remote_path,
        tiles=list_of_tiles,
        local_dir="hsaf_downloaded",
        lookback_days="90D"
    )
    ''' -> Optional diagnostics
    hsaf_client._diagnose_ftp_connection()
    hsaf_client._diagnose_tile_availability()
    ''' 
    hsaf_client.connect()
    
    # Download and validate
    completion_status = False
    while not completion_status:
        hsaf_client.download_files()
        completion_status = hsaf_client.validate_and_sanitize_files()
    
    logger.info("All files downloaded and validated")

    # Process SWI
    logger.info("Starting SWI processing...")
    processor = SWIProcessing(
        input_dir="hsaf_downloaded",
        output_dir="swi_outputs",
        T_values=[10],
        use_dekads=False
    )
    processor.process_all_tiles(tile_list=list_of_tiles)
  

    logger.info("Computing Z-scores...")
    for tile in list_of_tiles:
        compute_zscores(
            swi_dir="swi_outputs",
            stats_dir="statistics_daily_swi",
            out_dir="zscore_outputs",
            tile=tile,
        )

    # NUTS aggregation
    aggregate_to_nuts3(
        zscore_dir="zscore_outputs",
        shapefile_path="static/ADO_shape_geo.shp",
        output_dir="nuts3_outputs",
        tiles=list_of_tiles,
        id_column="NUTS_ID",
        incremental=True,
    )

if __name__ == "__main__":
    main()