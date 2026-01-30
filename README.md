# ASCAT H28 Near-Real-Time Processing

Processing pipeline for H SAF H28 (ASCAT surface soil moisture) products, focusing on Soil Water Index (SWI) computation, drought indicators, and spatial aggregation for operational monitoring.

## Overview

This repository provides tools to:
- Download H28 surface soil moisture data from H SAF FTP server
- Compute Soil Water Index (SWI) products at multiple time scales
- Calculate z-score anomalies for drought monitoring
- Aggregate drought indicators to NUTS-3 administrative regions

## Features

- **Automated FTP downloading**: Retrieves recent data based on configurable lookback period with file validation
- **Tile-based filtering**: Downloads only specified geographic tiles
- **Multi-temporal SWI processing**: Compute SWI at different characteristic time lengths (T-values)
- **Spatial aggregation**: NUTS-3 level statistics for operational products
- **Flexible temporal ranges**: Configure lookback period (e.g., "90D" for 90 days)

## Requirements

### Environment Setup

Create the conda environment from the provided file:
```bash
conda env create -f environment.yml
conda activate ascat_nrt
```

### Configuration

1. Copy the example environment file:
```bash
cp .env.example .env
```

2. Edit `.env` with your H SAF credentials:
```
HSAF_USER=your_hsaf_username
HSAF_PASSWORD=your_hsaf_password
FTP_REMOTE_PATH=/h28/h28_cur_mon_nc
```

**To obtain H SAF credentials:** Register at https://hsaf.meteoam.it/

## Quick Start

1. Set up your environment and credentials (see above)

2. Edit `run.py` to specify your tiles of interest:
```python
list_of_tiles = [
    "E042N012",
    "E048N012",
    "E048N018",
    "E036N012",
    "E042N006",
    "E036N006"
]
```

3. Run the processing pipeline:
```bash
python run.py
```

## File Structure
```
.
├── hsaf_client.py              # FTP client for H SAF data retrieval
├── swi_processor_update.py     # SWI computation at multiple time scales
├── simple_zscore_processor.py  # Z-score anomaly computation
├── nuts3_aggregation.py        # Spatial aggregation to NUTS-3 regions
├── run.py                      # Main processing orchestration script
├── .env                        # Your credentials (not committed)
├── .env.example                # Template for credentials
├── static/                     # Static data (shapefiles, etc.)
├── hsaf_downloaded/            # Downloaded H28 files (organized by tile)
├── swi_outputs/                # Processed SWI outputs
├── zscore_outputs/             # Z-score anomaly outputs
├── statistics_daily_swi/       # Climatological statistics
└── nuts3_outputs/              # Aggregated NUTS-3 products
```

## Processing Pipeline

The pipeline consists of four main stages:

### 1. Data Download (`hsaf_client.py`)

The `HSAFFTPDownloader` class handles:
- FTP connection to H SAF server
- File filtering by date pattern and tile
- Temporal range filtering (lookback period)
- Local file organization by tile
- File validation and NetCDF sanitization
- Diagnostic tools for troubleshooting

**Key parameters:**
- `user`, `password`: H SAF credentials
- `tiles`: List of tile identifiers (e.g., `["E048N018"]`)
- `remote_path`: FTP directory path on H SAF server
- `lookback_days`: String like "90D" to download last 90 days
- `local_dir`: Local download directory (default: "hsaf_downloaded")

**Diagnostic methods:**
```python
# Check FTP connection and file availability
hsaf_client.diagnose_ftp_connection()

# Check which tiles have recent data
hsaf_client.diagnose_tile_availability()
```

### 2. SWI Processing (`swi_processor_update.py`)

Computes Soil Water Index using exponential filter approach:
- Processes multiple T-values (characteristic time lengths)
- Can operate in dekadal (10-day) or daily mode
- Handles tile-based processing
- Preserves spatial resolution and data quality

**Configuration in run.py:**
```python
processor = SWIProcessing(
    input_dir="hsaf_downloaded",
    output_dir="swi_outputs",
    T_values=[10],  # List of T-values to compute
    use_dekads=False  # Set True for 10-day aggregations
)
```

### 3. Z-score Computation (`simple_zscore_processor.py`)

Calculates standardized anomalies for drought monitoring:
- Compares current SWI to climatological statistics
- Produces z-scores: (SWI - mean) / std
- Day-of-year based climatology
- Handles missing data and quality flags

**Usage:**
```python
compute_zscores(
    swi_dir="swi_outputs",
    stats_dir="statistics_daily_swi",
    out_dir="zscore_outputs",
    tile="E042N012"
)
```

**Z-score interpretation; feel free to adapt:**
- z < -2: Severe drought
- -2 < z < -1: Moderate drought
- -1 < z < 1: Normal conditions
- z > 1: Wet conditions

### 4. NUTS-3 Aggregation (`nuts3_aggregation.py`)

Aggregates z-scores to administrative regions:
- Spatial averaging within NUTS-3 boundaries
- Handles multiple tiles automatically
- Incremental processing (only new dates)
- Outputs time series for each region

**Configuration:**
```python
aggregate_to_nuts3(
    zscore_dir="zscore_outputs",
    shapefile_path="static/ADO_shape_geo.shp",
    output_dir="nuts3_outputs",
    tiles=list_of_tiles,
    id_column="NUTS_ID",
    incremental=True
)
```
### T-values for SWI

The characteristic time length determines the temporal smoothing:
```python
T_values=[2, 5, 10, 15, 20, 40, 60, 100]  # Full suite
T_values=[10]  # Single T-value (recommended for operational use)
```

## Output Structure

### Downloaded Files
```
hsaf_downloaded/
├── E042N012/
│   ├── W_IT-HSAF-ROME,SAT,DIS-SSM-ASCAT-METOPC-0.5km-H28_C_LIIB_20260130..._EU_E042N012.nc
│   └── ...
├── E048N012/
└── ...
```

## Technical Details

### SWI Algorithm

The Soil Water Index represents soil moisture integrated over different time scales using a recursive exponential filter:
```
SWI(t) = SWI(t-1) + K(t) * [SSM(t) - SWI(t-1)]
```

Where:
- `SSM(t)` = Surface Soil Moisture at time t
- `K(t)` = Gain factor: `K(t) = K(t-1) / (K(t-1) + e^(-Δt/T))`
- `T` = Characteristic time length (in days)
- `Δt` = Time step between observations

### Z-score Computation

Standardized anomalies are computed using day-of-year climatology:
```
z(t) = (SWI(t) - μ(doy)) / σ(doy)
```

Where:
- `μ(doy)` = Mean SWI for day-of-year
- `σ(doy)` = Standard deviation for day-of-year
- Statistics computed from multi-year time series


## Logging

All processing steps are logged to:
```
logs/swi_processing_YYYYMMDD_HHMMSS.log
```

Change logging level in `run.py`:
```python
setup_logging(level="DEBUG")  # or "INFO", "WARNING", "ERROR"
```
