# Sales Tax Revenue Forecasting

**Version:** 1.1 | **Last Updated:** December 2026

Forked from [daisyzhang2024/PF_research](https://github.com/daisyzhang2024/PF_research) as a continuation of the research being done under Professor Justin Marlowe at the Bike Shop at the Harris School of Public Policy.

## Description

This repository holds sales tax revenue forecasting models for 9 US jurisdictions: 
* Cook County, IL (`cook_county`)
* Los Angeles County, CA (`la`)
* New York City, NY (`nyc`)
* King County, WA (`king_county`)
* Austin, TX (`austin_tx`)
* Dallas, TX (`dallas_tx`)
* Fort Worth, TX (`fort_worth_tx`)
* Houston, TX (`houston_tx`)
* San Antonio, TX (`san_antonio_tx`)

## Setup & Installation

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency management.

### 1. Install `uv` (if you haven't already)

Use the installation instructions for your machine, [provided on the `uv` website](https://docs.astral.sh/uv/getting-started/installation/).

### 2. Clone the repository

```bash
git clone git@github.com:hatcheta1/sales-tax-revenue-forecasting.git
cd sales-tax-revenue-forecasting
```

### 3. Install dependencies

```bash
uv sync
```

## Running the models

Here are the codes for each jurisdiction:

| Jurisdiction | Code |
| :--- | :---: |
| Cook County, IL | `cook_county` |
| Los Angeles County, CA | `la` |
| New York City, NY | `nyc` |
| King County, WA | `king_county` |
| Austin, TX | `austin_tx` |
| Dallas, TX | `dallas_tx` |
| Fort Worth, TX | `fort_worth_tx` |
| Houston, TX | `houston_tx` |
| San Antonio, TX | `san_antonio_tx` |

#### You can run the backtest for the relevant jurisdiction with:
```bash
uv run python core_model/run_backtest.py <jurisdiction-code>
```
This will run various backtests and print the results, identifying the best model.

#### You can run a forecast for the next month for the relevant jurisdiction with:
```bash
uv run python core_model/run_forecast.py <jurisdiction-code>
```
This will run a forecast with the best model identified by the backtest. It is currently only able to forecast the May 2026 sales tax revenue for Cook County, LA County, and NYC as this process is being updated.
