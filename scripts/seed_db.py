"""Seed a deterministic e-commerce DuckDB database.

Usage:
    python -m scripts.seed_db                 # writes data/ecommerce.duckdb
    python -m scripts.seed_db --path x.duckdb --seed 7

Same seed -> byte-for-byte identical rows, so golden-query results stay stable.
"""
from __future__ import annotations

import argparse
import random
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import duckdb
import pandas as pd

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "ecommerce.duckdb"
DEFAULT_SEED = 42

N_CUSTOMERS = 300
N_ORDERS = 1500
DATA_START = date(2024, 1, 1)
DATA_END = date(2025, 6, 30)

DDL = """
CREATE TABLE categories (
    category_id   INTEGER PRIMARY KEY,
    name          VARCHAR NOT NULL,
    parent_name   VARCHAR
);
CREATE TABLE customers (
    customer_id   INTEGER PRIMARY KEY,
    first_name    VARCHAR NOT NULL,
    last_name     VARCHAR NOT NULL,
    email         VARCHAR NOT NULL UNIQUE,
    country       VARCHAR NOT NULL,
    city          VARCHAR NOT NULL,
    segment       VARCHAR NOT NULL,
    signup_date   DATE NOT NULL
);
CREATE TABLE products (
    product_id    INTEGER PRIMARY KEY,
    name          VARCHAR NOT NULL,
    category_id   INTEGER NOT NULL REFERENCES categories(category_id),
    price         DECIMAL(10, 2) NOT NULL,
    cost          DECIMAL(10, 2) NOT NULL,
    is_active     BOOLEAN NOT NULL
);
CREATE TABLE orders (
    order_id      INTEGER PRIMARY KEY,
    customer_id   INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date    DATE NOT NULL,
    status        VARCHAR NOT NULL,
    channel       VARCHAR NOT NULL,
    total_amount  DECIMAL(12, 2) NOT NULL
);
CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id      INTEGER NOT NULL REFERENCES orders(order_id),
    product_id    INTEGER NOT NULL REFERENCES products(product_id),
    quantity      INTEGER NOT NULL,
    unit_price    DECIMAL(10, 2) NOT NULL,
    discount      DECIMAL(4, 2) NOT NULL
);
"""

CATEGORIES = {
    "Electronics": ["Laptop", "Headphones", "Smartphone", "Monitor", "Keyboard", "Webcam"],
    "Home & Kitchen": ["Blender", "Coffee Maker", "Toaster", "Knife Set", "Air Fryer"],
    "Books": ["Novel", "Cookbook", "Biography", "Textbook", "Comic"],
    "Clothing": ["T-Shirt", "Jeans", "Jacket", "Sneakers", "Hoodie", "Dress"],
    "Sports": ["Yoga Mat", "Dumbbells", "Tennis Racket", "Bike Helmet", "Running Shoes"],
    "Toys": ["Puzzle", "Board Game", "Action Figure", "Building Blocks"],
}
PARENT = {"Electronics": "Tech", "Home & Kitchen": "Home", "Books": "Media",
          "Clothing": "Fashion", "Sports": "Outdoors", "Toys": "Kids"}
PRICE_RANGE = {"Electronics": (25, 1500), "Home & Kitchen": (15, 300), "Books": (8, 60),
               "Clothing": (12, 180), "Sports": (10, 250), "Toys": (8, 90)}
BRANDS = ["Acme", "Nova", "Zenith", "Orbit", "Pioneer", "Summit"]

FIRST = ["Alex", "Sam", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Jamie", "Avery",
         "Quinn", "Priya", "Wei", "Maria", "Liam", "Noah", "Emma", "Olivia", "Aarav", "Yuki",
         "Fatima", "Diego", "Chloe", "Mateo", "Zara"]
LAST = ["Smith", "Johnson", "Lee", "Garcia", "Brown", "Patel", "Nguyen", "Kim", "Martin",
        "Lopez", "Wilson", "Khan", "Silva", "Chen", "Müller", "Rossi", "Tanaka", "Okafor"]
GEO = {"USA": ["New York", "Austin", "Seattle", "Chicago"],
       "Canada": ["Toronto", "Vancouver"],
       "UK": ["London", "Manchester"],
       "Germany": ["Berlin", "Munich"],
       "India": ["Bengaluru", "Mumbai"],
       "Australia": ["Sydney", "Melbourne"]}
COUNTRY_W = [40, 10, 12, 10, 18, 10]
SEGMENTS = (["consumer", "corporate", "small_business"], [70, 15, 15])
STATUSES = (["completed", "pending", "cancelled", "refunded"], [78, 8, 9, 5])
CHANNELS = (["web", "mobile", "marketplace"], [50, 35, 15])
DISCOUNTS = ([Decimal("0.00"), Decimal("0.05"), Decimal("0.10"), Decimal("0.20")],
             [70, 15, 10, 5])

CENT = Decimal("0.01")


def _money(x: float) -> Decimal:
    return Decimal(str(round(x, 2))).quantize(CENT)


def _rows(rng: random.Random):
    days = (DATA_END - DATA_START).days

    categories = [(i, name, PARENT[name]) for i, name in enumerate(CATEGORIES, start=1)]

    products, pid = [], 0
    for cid, cname, _ in categories:
        lo, hi = PRICE_RANGE[cname]
        for base in CATEGORIES[cname]:
            for brand in rng.sample(BRANDS, 2):
                pid += 1
                price = _money(rng.uniform(lo, hi))
                cost = _money(float(price) * rng.uniform(0.45, 0.75))
                products.append((pid, f"{brand} {base}", cid, price, cost, rng.random() > 0.08))

    customers = []
    for cid in range(1, N_CUSTOMERS + 1):
        fn, ln = rng.choice(FIRST), rng.choice(LAST)
        country = rng.choices(list(GEO), COUNTRY_W)[0]
        customers.append((
            cid, fn, ln, f"{fn}.{ln}.{cid}@example.com".lower(), country,
            rng.choice(GEO[country]), rng.choices(*SEGMENTS)[0],
            DATA_START - timedelta(days=365) + timedelta(days=rng.randrange(days + 365)),
        ))

    active = [p for p in products if p[5]]
    orders, items, item_id = [], [], 0
    for oid in range(1, N_ORDERS + 1):
        cust = rng.choice(customers)
        odate = max(cust[7], DATA_START + timedelta(days=rng.randrange(days + 1)))
        total = Decimal("0.00")
        for prod in rng.sample(active, rng.choices([1, 2, 3, 4], [45, 30, 15, 10])[0]):
            item_id += 1
            qty = rng.choices([1, 2, 3, 5], [70, 20, 7, 3])[0]
            disc = rng.choices(*DISCOUNTS)[0]
            items.append((item_id, oid, prod[0], qty, prod[3], disc))
            # ROUND_HALF_UP matches SQL round(), so totals are reproducible from order_items
            total += (prod[3] * qty * (1 - disc)).quantize(CENT, rounding=ROUND_HALF_UP)
        orders.append((oid, cust[0], odate, rng.choices(*STATUSES)[0],
                       rng.choices(*CHANNELS)[0], total))

    return {"categories": categories, "products": products, "customers": customers,
            "orders": orders, "order_items": items}


def seed(path: str | Path = DEFAULT_PATH, rng_seed: int = DEFAULT_SEED) -> Path:
    """(Re)create the database at `path`. Existing file is replaced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for p in (path, path.with_name(path.name + ".wal")):
        p.unlink(missing_ok=True)

    data = _rows(random.Random(rng_seed))
    con = duckdb.connect(str(path))
    try:
        con.execute(DDL)
        # insert parents before children so FK checks pass
        for table in ("categories", "customers", "products", "orders", "order_items"):
            cols = [r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()]
            df = pd.DataFrame(data[table], columns=cols)  # noqa: F841 (read by DuckDB)
            con.execute(f"INSERT INTO {table} SELECT * FROM df")
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--path", default=str(DEFAULT_PATH))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)
    out = seed(args.path, args.seed)
    con = duckdb.connect(str(out), read_only=True)
    for t in ("categories", "customers", "products", "orders", "order_items"):
        print(f"{t:12s} {con.execute(f'SELECT count(*) FROM {t}').fetchone()[0]:>6d} rows")
    con.close()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
