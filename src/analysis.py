"""Data cleaning, business metrics and review classification."""
import re
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

# Order matters: the first matching category wins.
RULES = {
    "Billing": r"refund|charged|invoice|receipt|discount|payment|\bbill|additional fee|deducted",
    "Order Fulfillment": r"missing|wrong (product|item)|different (colou?r|product|item)|box was empty|incorrect (item|product|model)|ordered .*(received|included)",
    "Delivery": r"deliver|courier|parcel|shipment|track|arrived .*late|wrong (address|location)",
    "Product Defect": r"crack|broken|stop(ped|s)? (working|functioning)|switching off|overheat|becomes .*hot|does not work|noise|flicker|defect|damaged|faulty",
    "Positive Feedback": r"perfect|great|excellent|satisfied|happy|exceeded|recommend|as advertised|purchase again|good|love",
}


def classify(text: str) -> str:
    for category, pattern in RULES.items():
        if re.search(pattern, text.lower()):
            return category
    return "Unclassified"


def load():
    """Return cleaned orders (with revenue), classified reviews and a cleaning report."""
    raw = pd.read_csv(DATA / "orders.csv")
    products = pd.read_csv(DATA / "products.csv")
    reviews = pd.read_csv(DATA / "reviews.csv")

    orders = raw.drop_duplicates().copy()
    for col in ("city", "channel", "status"):
        orders[col] = orders[col].str.strip().str.title()
    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")

    valid = (
        orders["order_date"].notna()
        & (orders["units"] > 0)
        & orders["discount_pct"].between(0, 100)
        & orders["product_id"].isin(products["product_id"])
    )
    report = {
        "raw_rows": len(raw),
        "duplicates_removed": len(raw) - len(orders),
        "invalid_rows_removed": int((~valid).sum()),
        "missing_values": int(raw.isna().sum().sum()),
    }
    orders = orders[valid].merge(products, on="product_id", how="left", validate="many_to_one")
    report["clean_rows"] = len(orders)

    orders["gross_revenue"] = orders["units"] * orders["price_pkr"]
    orders["net_revenue"] = orders["gross_revenue"] * (1 - orders["discount_pct"] / 100)
    # Cancelled and returned orders earn nothing.
    orders.loc[orders["status"] != "Completed", "net_revenue"] = 0
    orders["month"] = orders["order_date"].dt.strftime("%Y-%m")

    reviews["category"] = reviews["review_text"].apply(classify)
    reviews = reviews.merge(
        orders[["order_id", "product_id", "product_name", "category", "city", "status"]].rename(
            columns={"category": "product_category"}),
        on="order_id", how="left", validate="many_to_one",
    )
    return orders, reviews, report


def product_summary(orders, reviews):
    done = orders[orders["status"] == "Completed"]
    table = done.groupby("product_name").agg(units_sold=("units", "sum"), net_revenue=("net_revenue", "sum"))
    # Defect rate = defect reviews / orders that were not cancelled.
    table["orders"] = orders[orders["status"] != "Cancelled"].groupby("product_name").size()
    table["returns"] = orders[orders["status"] == "Returned"].groupby("product_name").size()
    table["defects"] = reviews[reviews["category"] == "Product Defect"].groupby("product_name").size()
    table = table.fillna(0)
    table["defect_rate_pct"] = (100 * table["defects"] / table["orders"]).round(2)
    table["return_rate_pct"] = (100 * table["returns"] / table["orders"]).round(2)
    return table.sort_values("net_revenue", ascending=False)


def monthly_sales(orders):
    done = orders[orders["status"] == "Completed"]
    return done.groupby("month").agg(orders=("order_id", "count"), units=("units", "sum"), net_revenue=("net_revenue", "sum"))


def breakdown(orders, column):
    """Orders and completed revenue split by city, channel or status."""
    return orders.groupby(column).agg(orders=("order_id", "count"), net_revenue=("net_revenue", "sum")).sort_values(
        "net_revenue", ascending=False)


def category_feedback(reviews):
    """Review counts for each product category and complaint label."""
    return reviews.groupby(["product_category", "category"]).size().unstack(fill_value=0)


def priority_products(summary):
    """Rank by defect rate (50%), return rate (25%) and revenue at stake (25%)."""
    t = summary.copy()
    t["priority_score"] = (
        0.50 * t["defect_rate_pct"] / max(t["defect_rate_pct"].max(), 1e-9)
        + 0.25 * t["return_rate_pct"] / max(t["return_rate_pct"].max(), 1e-9)
        + 0.25 * t["net_revenue"] / max(t["net_revenue"].max(), 1e-9)
    ).round(3)
    return t.sort_values("priority_score", ascending=False)
