"""Create the olist schema and load the Kaggle CSVs into PostgreSQL.

Usage:
    python scripts/olist_load_data.py
"""

from pathlib import Path

import psycopg2
from dotenv import load_dotenv
import os

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "olist_ecommerce"
SCHEMA_FILE = PROJECT_ROOT / "scripts" / "olist_schema.sql"

# (table_name, csv_filename) in FK-safe load order
TABLES = [
    ("product_category_name_translation", "product_category_name_translation.csv"),
    ("customers", "olist_customers_dataset.csv"),
    ("geolocation", "olist_geolocation_dataset.csv"),
    ("sellers", "olist_sellers_dataset.csv"),
    ("products", "olist_products_dataset.csv"),
    ("orders", "olist_orders_dataset.csv"),
    ("order_items", "olist_order_items_dataset.csv"),
    ("order_payments", "olist_order_payments_dataset.csv"),
    ("order_reviews", "olist_order_reviews_dataset.csv"),
]


def get_connection():
    load_dotenv(PROJECT_ROOT / ".env")
    return psycopg2.connect(
        host=os.environ["PGHOST"],
        port=os.environ["PGPORT"],
        dbname=os.environ["PGDATABASE"],
        user=os.environ["PGUSER"],
        password=os.environ["PGPASSWORD"],
    )


def create_schema(conn):
    with conn.cursor() as cur:
        cur.execute(SCHEMA_FILE.read_text(encoding="utf-8"))
    conn.commit()


def load_table(conn, table_name, csv_filename):
    csv_path = DATA_DIR / csv_filename
    with conn.cursor() as cur, open(csv_path, "r", encoding="utf-8") as f:
        cur.copy_expert(f"COPY {table_name} FROM STDIN WITH CSV HEADER", f)
    conn.commit()


def main():
    conn = get_connection()
    try:
        print("Creating schema...")
        create_schema(conn)

        for table_name, csv_filename in TABLES:
            print(f"Loading {table_name} <- {csv_filename}")
            load_table(conn, table_name, csv_filename)

        with conn.cursor() as cur:
            print("\nRow counts:")
            for table_name, _ in TABLES:
                cur.execute(f"SELECT count(*) FROM {table_name}")
                print(f"  {table_name}: {cur.fetchone()[0]}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
