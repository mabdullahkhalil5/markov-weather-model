from pathlib import Path

# 1. Project Paths
# Path(__file__) is src/config.py -> .parent is src/ -> .parent.parent is markov-weather-model/
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = BASE_DIR / "images"
HEATMAP_PATH = IMAGES_DIR / "transition_heatmap.png"
FORECAST_PLOT_PATH = IMAGES_DIR / "prediction_vs_actual.png"

HISTORICAL_CSV = DATA_DIR / "historical_weather.csv"
PREDICTION_LOG_CSV = DATA_DIR / "prediction_log.csv"
README_PATH = BASE_DIR / "README.md"

HEATMAP_PATH = IMAGES_DIR / "transition_heatmap.png"
FORECAST_PLOT_PATH = IMAGES_DIR / "prediction_vs_actual.png"

# 2. Location Settings (Multan, Pakistan)
CITY_NAME = "Multan"
LATITUDE = 30.1575
LONGITUDE = 71.5249
TIMEZONE = "Asia/Karachi"

# 3. Open-Meteo API Endpoints
ARCHIVE_API_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_API_URL = "https://api.open-meteo.com/v1/forecast"
HISTORY_START_DATE = "2015-01-01"
API_TIMEOUT_SECONDS = 15

# 4. Markov Model Settings
STATES = ["Sunny", "Cloudy", "Rainy"]
FORECAST_DAYS = 7

# 5. Live Report Markers inside README.md
REPORT_START_MARKER = "<!-- START_LIVE_REPORT -->"
REPORT_END_MARKER = "<!-- END_LIVE_REPORT -->"