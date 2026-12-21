"""Loading the CSV files and adding the customer columns of clientes.csv to each purchase."""
import pandas as pd
from pathlib import Path


def load_data(path: str | Path) -> pd.DataFrame:
    """Load the raw dataset from a CSV file."""
    return pd.read_csv(path)


def join_clients(purchases: pd.DataFrame, clients: pd.DataFrame, key: str, prefix: str) -> pd.DataFrame:
    """
    Adds the customer columns of `clients` to each purchase (left join on `key`), renamed with
    `prefix` so their origin stays visible. Every purchase is kept, in the same order; the join
    fails if a customer appears more than once in `clients`.
    """
    clients = clients.rename(columns={col: f"{prefix}{col}" for col in clients.columns if col != key})
    return purchases.merge(clients, on=key, how="left", validate="many_to_one")
