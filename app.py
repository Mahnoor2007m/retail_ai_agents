import html
import os
from datetime import datetime

import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Retail AI agents", page_icon="🤖", layout="wide")

try:  # Streamlit Cloud keeps the key in Secrets.
    for key in ("GROQ_API_KEY", "GROQ_MODEL"):
        if key in st.secrets:
            os.environ[key] = st.secrets[key]
except Exception:
    pass

from src import analysis, rag
from src.agents import RetailAgents

st.markdown("""<style>
[class*="st-key-card"]{background:#fff;border-radius:16px;box-shadow:0 6px 22px rgba(70,60,160,.09)}
.agent{background:#fff;border-radius:14px;padding:14px;box-shadow:0 6px 22px rgba(70,60,160,.09);height:100%}
.icon{display:inline-block;font-size:22px;padding:6px 10px;border-radius:14px;margin-right:8px}
.muted{color:#7b7fa6;font-size:12px}.big{font-size:19px;font-weight:700}
.row{display:flex;justify-content:space-between;gap:8px;padding:7px 0;border-bottom:1px solid #eeedf8;font-size:14px}
.bar{height:6px;border-radius:6px;background:#eceafb}.bar div{height:6px;border-radius:6px}
.tag{font-size:11px;padding:2px 10px;border-radius:8px;height:fit-content}
.High{background:#ffe3e3;color:#c92a2a}.Medium{background:#fff0d6;color:#b86e00}.Low{background:#ddf5e8;color:#177a4b}
.step{display:inline-block;background:#f4f3fd;border-radius:10px;padding:9px 12px;margin:3px;font-size:13px}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading data and building the policy index...")
def get_system():
    return RetailAgents()


system = get_system()
orders, reviews, summary = system.orders, system.reviews, system.summary
monthly = analysis.monthly_sales(orders).reset_index()
ranked = analysis.priority_products(summary)
state = st.session_state
state.setdefault("history", [])
COLORS = ["#6c4ee6", "#2f8fed", "#13a579", "#f0902c", "#d9568f"]


def html_block(text):
    st.markdown(text, unsafe_allow_html=True)


def card(key, title):
    box = st.container(border=True, key=f"card_{key}")
    box.markdown(f"**{title}**")
    return box


def style(fig, height=260):
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=None, yaxis_title=None,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def chart(fig, key, height=260):
    st.plotly_chart(style(fig, height), key=key, config={"displayModeBar": False})


def chat_panel(key):
    box = card(f"chat_{key}", "Agent chat")
    history = box.container(height=330)
    examples = ["Which product generated the highest revenue?", "Which product received the most defect complaints?",
                "What is the company's refund policy?", "Which products should management investigate first?",
                "Can a customer replace defective earbuds after five days?",
                "Analyze customer complaints and recommend improvements based on company policies."]
    with box.form(f"form_{key}", clear_on_submit=True):
        picked = st.selectbox("Example question", [""] + examples, key=f"pick_{key}")
        typed = st.text_input("Ask anything", key=f"text_{key}")
        sent = st.form_submit_button("Send", type="primary")
    query = typed.strip() or picked
    if sent and query:
        with st.spinner("Agents are working..."):
            result = system.run(query)
        state.history.append({"query": query, "time": datetime.now().strftime("%H:%M"), **result})
    with history:
        if not state.history:
            st.caption("Ask a question to see which agents answer it.")
        for item in state.history:
            st.chat_message("user").write(item["query"])
            with st.chat_message("assistant"):
                st.caption("Manager delegated to: " + ", ".join(item["plan"]))
                st.markdown(item["answer"])
                for s in item["sources"]:
                    st.caption(f"[{s['id']}] {s['source']}: {s['text']}")


with st.sidebar:
    st.markdown("## 🤖 Retail AI")
    page = st.radio("Menu", ["Overview", "Agent chat", "Analytics", "Reviews", "Knowledge"],
                    label_visibility="collapsed")
    st.divider()
    st.markdown("**System status**")
    st.caption("🟢 Groq key found" if os.getenv("GROQ_API_KEY") else "🟠 No Groq key: rule-based answers")
    st.caption(f"{len(orders):,} orders and {len(reviews):,} reviews loaded")

st.title(page)

if page == "Overview":
    st.caption("Sales, customer feedback and policies, handled by five AI agents.")
    agents = [
        ("🧭", "#e9e3ff", "Manager", "Questions", len(state.history), "Agents led", 4),
        ("📊", "#dcecff", "Data analyst", "Orders", f"{len(orders):,}", "Revenue (PKR)", f"{orders.net_revenue.sum()/1e6:.1f}M"),
        ("🏷️", "#d9f5ea", "Classification", "Reviews", f"{len(reviews):,}", "Labels", reviews.category.nunique()),
        ("📚", "#ffecd9", "Knowledge", "Documents", len({c[2] for c in rag.chunks()}), "Chunks", len(list(rag.chunks()))),
        ("💡", "#ffe1ee", "Recommendation", "Ranked", len(ranked), "Focus", ranked.index[0]),
    ]
    for col, (icon, color, name, a, av, b, bv) in zip(st.columns(5), agents):
        col.markdown(f'<div class="agent"><span class="icon" style="background:{color}">{icon}</span>'
                     f'<b>{name}</b><div class="row"><div><div class="muted">{a}</div><div class="big">{av}</div></div>'
                     f'<div><div class="muted">{b}</div><div class="big">{bv}</div></div></div></div>',
                     unsafe_allow_html=True)

    one, two, three = st.columns([1, 1, 1.4])
    with one, card("mix", "Review overview"):
        shares = reviews.category.value_counts(normalize=True)
        for (label, share), color in zip(shares.items(), COLORS):
            html_block(f'<div class="row" style="border:0"><span>{label}</span><span>{share:.0%}</span></div>'
                       f'<div class="bar"><div style="width:{share:.0%};background:{color}"></div></div>')
    with two, card("queue", "Investigation queue"):
        for i, (name, r) in enumerate(ranked.head(5).iterrows()):
            level = "High" if i < 2 else "Medium" if i < 4 else "Low"
            html_block(f'<div class="row"><div>{name}<div class="muted">defect {r.defect_rate_pct}%, '
                       f'return {r.return_rate_pct}%</div></div><span class="tag {level}">{level}</span></div>')
    with three, card("trend", "Sales performance"):
        chart(px.area(monthly, x="month", y="net_revenue", markers=True, color_discrete_sequence=COLORS), "trend")
        a, b, c = st.columns(3)
        a.metric("Revenue", f"{orders.net_revenue.sum()/1e6:.1f}M")
        b.metric("Completed", f"{(orders.status == 'Completed').sum():,}")
        c.metric("Returned", f"{(orders.status == 'Returned').sum():,}")

    left, right = st.columns([1.6, 1])
    with left:
        with card("flow", "Automation hub"):
            steps = ["❓ User query", "🧭 Manager", "📊 Analyst / 🏷️ Classifier / 📚 Knowledge", "💡 Recommendation", "✅ Answer"]
            html_block(" → ".join(f'<span class="step">{s}</span>' for s in steps))
        with card("activity", "Recent activity"):
            if not state.history:
                st.caption("No questions yet in this session.")
            for item in reversed(state.history[-4:]):
                html_block(f'<div class="row"><span>{html.escape(item["query"])}</span>'
                           f'<span class="muted">{item["time"]}</span></div>')
        with card("insights", "Insights"):
            city = analysis.breakdown(orders, "city")
            complaints = reviews[reviews.category != "Positive Feedback"].category.value_counts()
            a, b, c = st.columns(3)
            a.metric("Top product", summary.index[0])
            b.metric("Top city", city.index[0])
            c.metric("Top complaint", complaints.index[0])
    with right:
        chat_panel("overview")

elif page == "Agent chat":
    chat_panel("full")

elif page == "Analytics":
    table = summary.reset_index()
    by_channel = orders.groupby("channel", as_index=False).net_revenue.sum()
    by_city = orders.groupby("city", as_index=False).net_revenue.sum()
    charts = [
        ("Revenue by product", px.bar(table, x="product_name", y="net_revenue")),
        ("Defect complaint rate (%)", px.bar(table.sort_values("defect_rate_pct", ascending=False),
                                             x="product_name", y="defect_rate_pct")),
        ("Revenue by city", px.bar(by_city, x="city", y="net_revenue")),
        ("Online vs store", px.pie(by_channel, names="channel", values="net_revenue", hole=0.55)),
        ("Orders by status", px.bar(orders.status.value_counts().reset_index(), x="status", y="count")),
        ("Feedback by product category", px.bar(analysis.category_feedback(reviews))),
    ]
    cols = st.columns(2)
    for i, (title, fig) in enumerate(charts):
        with cols[i % 2], card(f"a{i}", title):
            chart(fig, f"a{i}", 300)
    st.dataframe(summary)

elif page == "Reviews":
    chosen = st.multiselect("Category", sorted(reviews.category.unique()))
    shown = reviews[reviews.category.isin(chosen)] if chosen else reviews
    st.dataframe(shown, hide_index=True)
    st.download_button("Download CSV", shown.to_csv(index=False), "classified_reviews.csv", "text/csv")

else:
    for chunk_id, text, source in rag.chunks():
        with st.expander(f"[{chunk_id}] {source}"):
            st.write(text)