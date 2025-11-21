# env : ascat_nrt
from hsaf_client import HSAFFTPDownloader
from swi_processor import SWIProcessing
# from zscore_processor import ZScoreProcessor # to be implemented fully
from pathlib import Path
from dotenv import load_dotenv
import os


if __name__ == "__main__":
    load_dotenv()  # Automatically loads from `.env` in the current directory

    user = os.getenv("HSAF_USER")
    password = os.getenv("HSAF_PASSWORD")
    remote_path = os.getenv("FTP_REMOTE_PATH")
    list_of_tiles = [
        "E048N018",
        #"E048N012", .
        #"E036N012", .
        #"E042N012", .
        #"E042N006", 
        #"E036N006"
        ] 


    # load and save most recent data
    hsaf_client = HSAFFTPDownloader(
        user=user,
        password=password,
        remote_path=remote_path,
        tiles=list_of_tiles,
        local_dir="hsaf_downloaded",
        lookback_days="30D"  # Example frequency, can be adjusted
        )

    # get the latest files after linking to the FTP server
    hsaf_client.connect()
    hsaf_client.download_files()
    # hsaf_client.sanitize_dataset()

    # process SWI
    processor = SWIProcessing(
        input_dir="hsaf_downloaded",
        output_dir="swi_outputs",
        T_values=[10],  # Multiple T-values like in ASCAT DIREX
        use_dekads=False
    )
    
    processor.process_all_tiles(tile_list=list_of_tiles)

    #zscore_proc = ZScoreProcessor(
    #    input_dir=Path("swi_outputs"),
    #    output_dir=Path("zscore_outputs"),
    #    stat
    #    temporality="dekadal",
    #    list_of_tiles=list_of_tiles,
    #)

# %%
