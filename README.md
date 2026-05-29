# NORWELL

NORWELL is a well forecasting and analytics system for the Norwegian Continental Shelf (NCS). It parses LAS and PDF well data, enriches it with NOD Factpages public data, and produces petrophysical statistics, production forecasts, and an interactive dashboard.

---

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/solmoy/Public--NORWELL.git
cd Public--NORWELL
```

### 2. Install dependencies

Python 3.10+ is required. From the `norwell_project/` directory:

```bash
cd norwell_project
pip install -e .
pip install -r requirements.txt
```

### 3. Run the pipeline

From the `norwell_project/` directory:

```bash
python -m norwell.bin.run_pipeline
```

This builds `master_metadata.csv`, `master_production_monthly.csv`, and `master_production_monthly_extended.csv` covering all NCS production wells.

### 4. Run the dashboard

```bash
streamlit run gui/dashboard/app.py
```

---

## Data availability

**PDF or LAS well data is NOT included in this public repository.**

In the public repository the full dataset (LAS logs, PDF reports, and derived outputs) are NOT included. Production and NOD Factpages data are 
shipped with the package for BOTH the public and private repository. 
---

## License

See [LICENSE](LICENSE).
