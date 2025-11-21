# ASCAT DIREX Near-Real-Time Processing

Processing pipeline for ASCAT DIREX (Direct Readout and Extended) soil moisture products, focusing on Soil Water Index (SWI) computation at multiple time scales.

## Overview

This repository provides tools to:
- Download ASCAT DIREX surface soil moisture data from H SAF FTP server
- Process Soil Water Index (SWI) products at multiple time scales (T-values)
- Handle data at 500m resolution over the European grid (EU500M)
- Organize outputs by tile and temporal structure

## Features

- **Automated FTP downloading**: Retrieves recent data based on configurable lookback period
- **Tile-based filtering**: Downloads only specified geographic tiles
- **Multi-temporal SWI processing**: Compute SWI at different characteristic time lengths
- **NetCDF4 output**: Standard climate data format with metadata
- **Flexible temporal ranges**: Configure lookback period (e.g., "30D" for 30 days)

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
FTP_REMOTE_PATH=/path/to/direx/data
```

**To obtain H SAF credentials:** Register at https://hsaf.meteoam.it/

## Quick Start

1. Set up your environment and credentials (see above)

2. Edit `run.py` to specify your tiles of interest:
```python
list_of_tiles = [
    "E048N018",
    "E048N012",
    # Add more tiles as needed
]
```

3. Run the processing pipeline:
```bash
python run.py
```

## File Structure
```
.
├── hsaf_client.py          # FTP client for H SAF data retrieval
├── swi_processor.py        # SWI computation at multiple time scales
├── run.py                  # Main processing orchestration script
├── .env                    # Your credentials (not committed)
├── .env.example            # Template for credentials
├── hsaf_downloaded/        # Downloaded DIREX files (organized by tile)
└── swi_outputs/            # Processed SWI outputs
```

## Processing Pipeline

### 1. Data Download (`hsaf_client.py`)

The `HSAFFTPDownloader` class handles:
- FTP connection to H SAF server
- File filtering by date pattern and tile
- Temporal range filtering (lookback period)
- Local file organization by tile
- Optional dataset sanitization (fixes NetCDF fill value conflicts)

**Key parameters:**
- `user`, `password`: H SAF credentials
- `tiles`: List of tile identifiers (e.g., `["E048N018"]`)
- `remote_path`: FTP directory path on H SAF server
- `lookback_days`: String like "30D" to download last 30 days
- `local_dir`: Local download directory (default: "hsaf_downloaded")

### 2. SWI Processing (`swi_processor.py`)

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

## Tile System

The EU500M grid uses a tile-based structure:
- **Tile naming**: `E[lon]N[lat]` (e.g., E048N018)
  - E048 = 48° East
  - N018 = 18° North
- Each tile covers approximately 600km × 600km at 500m resolution
- Processing is parallelizable by tile

### Example Tiles
- `E048N018`: Eastern Europe
- `E042N012`: Central Europe  
- `E036N006`: Western Europe

## Configuration Options

### Lookback Period

Control how much historical data to download:
```python
lookback_days="7D"   # Last week
lookback_days="30D"  # Last month
lookback_days=None   # All available files
```

### T-values for SWI

The characteristic time length determines the temporal smoothing:
```python
T_values=[2, 5, 10, 15, 20, 40, 60, 100]  # Full suite
T_values=[10]  # Single T-value for testing
```

**Interpretation:**
- T=2: Very responsive to recent rainfall (surface conditions)
- T=10: ~10 days of soil moisture memory
- T=40-100: Root zone soil moisture, slow response

## Output Structure

### Downloaded Files
```
hsaf_downloaded/
├── E048N018/
│   ├── ASCAT_DIREX_SSM_20241101_EU500M_E048N018.nc
│   ├── ASCAT_DIREX_SSM_20241102_EU500M_E048N018.nc
│   └── ...
└── E048N012/
    └── ...
```

### SWI Outputs
```
swi_outputs/
├── year_2024/
│   ├── day_305/
│   │   ├── DIREX_E048N018T6_20241031_swi_010.nc
│   │   └── ...
│   └── day_306/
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

### Data Specifications

**Input (H SAF DIREX):**
- Product: H127 - ASCAT DIREX SSM
- Grid: EU500M (500m posting)
- Coverage: Europe
- Format: NetCDF4
- Temporal resolution: ~daily (multiple overpasses)

**Output (SWI):**
- Variables: `swi_XXX` (where XXX is the T-value, e.g., swi_010)
- Format: NetCDF4 with CF conventions
- Organized by year and day-of-year

## Applications

- Drought monitoring and early warning
- Agricultural water stress assessment
- Irrigation scheduling support
- Hydrological model initialization
- Water resource management

## Future Development

- Z-score anomaly computation (currently in development)
- Automated processing scheduling
- Multi-satellite integration
- Validation against ground stations

## References

- Wagner, W., et al. (1999). "A Method for Estimating Soil Moisture from ERS Scatterometer and Soil Data." *Remote Sensing of Environment*.
- Albergel, C., et al. (2008). "From near-surface to root-zone soil moisture using an exponential filter: an evaluation of ASCAT and SMOS soil moisture products." *Remote Sensing of Environment*.
- H SAF Product Documentation: https://hsaf.meteoam.it/

## Troubleshooting

### FTP Connection Issues
- Verify your H SAF credentials are active
- Check network connectivity to ftphsaf.meteoam.it
- Ensure the remote path is correct

### NetCDF Fill Value Warnings
Run the sanitize function to fix conflicting fill values:
```python
hsaf_client.sanitize_dataset()
```

### Missing Output Files
- Check that input files exist in `hsaf_downloaded/`
- Verify tile names match between download and processing
- Check console output for processing errors
