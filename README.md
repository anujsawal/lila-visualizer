# LILA BLACK — Player Journey Visualization Tool

A web-based tool for Level Designers to explore player behavior on LILA BLACK maps.

## Live Demo
[Add your Streamlit URL here after deployment]

## Tech Stack
- Python + Streamlit (UI)
- Plotly (interactive maps & heatmaps)
- Pandas + PyArrow (data processing)
- Hosted on Streamlit Cloud

## Setup
1. Clone the repo
2. Run `pip install -r requirements.txt`
3. Place `processed_data.parquet` in `/data/` folder
4. Run `streamlit run app.py`

## Features
- Player paths on minimap (humans vs bots)
- Event markers: kills, deaths, loot, storm deaths
- Filter by map / date / match
- Heatmaps: kill zones, death zones, traffic, loot
- Timeline playback per matchgit --version