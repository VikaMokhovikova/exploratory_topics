import pandas as pd
import yaml


def load_config(path: str = "config.yaml") -> dict:
    """Reads the pipeline configuration."""
    with open(path) as f:
        return yaml.safe_load(f)


def load_data(path: str) -> pd.DataFrame:
    """Load the raw dataset from a CSV file."""
    return pd.read_csv(path)
