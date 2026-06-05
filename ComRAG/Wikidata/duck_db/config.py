import os

# Database configuration. Override WIKIDATA_BASE_FOLDER for local datasets.
base_folder = os.getenv(
    "WIKIDATA_BASE_FOLDER",
    os.path.join(os.path.dirname(__file__), "..", "wikidata_test"),
)

# Database file path.
db_path = os.path.join(base_folder, 'wikidata.duckdb')
