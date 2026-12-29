"""Creates the classified reviews CSV, summary tables and chart images in outputs/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import analysis

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

orders, reviews, report = analysis.load()
summary = analysis.product_summary(orders, reviews)
monthly = analysis.monthly_sales(orders)

reviews.to_csv(OUT / "classified_reviews.csv", index=False)
summary.to_csv(OUT / "product_summary.csv")
reviews[["review_id", "category"]].rename(columns={"category": "predicted_label"}).to_csv(
    OUT / "predictions.csv", index=False)
for column in ("city", "channel", "status"):
    analysis.breakdown(orders, column).to_csv(OUT / f"{column}_analysis.csv")
analysis.category_feedback(reviews).to_csv(OUT / "category_feedback.csv")
monthly.to_csv(OUT / "monthly_sales.csv")


def save(series, kind, title, ylabel, name):
    ax = series.plot(kind=kind, figsize=(10, 5), title=title, **({"marker": "o"} if kind == "line" else {}))
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150)
    plt.close()


save(monthly.net_revenue / 1e6, "line", "Monthly net revenue", "PKR million", "monthly_revenue.png")
save(summary.net_revenue / 1e6, "bar", "Net revenue by product", "PKR million", "product_revenue.png")
save(summary.defect_rate_pct.sort_values(ascending=False), "bar", "Defect complaint rate", "%", "defect_rate.png")
save(reviews.category.value_counts(), "bar", "Reviews by category", "Reviews", "review_categories.png")
save(orders.groupby("city").net_revenue.sum().sort_values(ascending=False) / 1e6, "bar",
     "Net revenue by city", "PKR million", "city_revenue.png")
save(orders.groupby("channel").net_revenue.sum() / 1e6, "bar", "Online vs store revenue", "PKR million",
     "channel_revenue.png")
save(orders.status.value_counts(), "bar", "Orders by status", "Orders", "order_status.png")
save(analysis.category_feedback(reviews), "bar", "Feedback by product category", "Reviews", "category_feedback.png")

examples = pd.read_csv(analysis.DATA / "examples.csv")
correct = (examples.review_text.apply(analysis.classify) == examples.label).sum()
print(f"Rules match {correct}/{len(examples)} examples (rules were tuned with them; not an independent score)")

print(report)
print(summary.to_string())
print(monthly.to_string())
print(reviews.category.value_counts().to_string())
