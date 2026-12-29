"""Manager + four specialist agents, wired with LangGraph."""
import json
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import analysis, rag
from .llm import ask

ORDER = ["data_analyst", "classification", "knowledge", "recommendation"]


class State(TypedDict, total=False):
    query: str
    plan: list
    findings: dict
    sources: list
    answer: str


def keyword_plan(query):
    q = query.lower()
    plan = set()
    if re.search(r"revenue|sales|selling|sold|month|trend|units|city|perform|channel|online|store|cancel|returned|summary", q):
        plan.add("data_analyst")
    if re.search(r"summary|complain|defect.*(most|rate|highest)|(most|highest).*defect|review|feedback|categor", q):
        plan.add("classification")
    if re.search(r"polic|refund|return|warranty|replace|repair|deliver.*(take|time)|how long|report|can a customer", q):
        plan.add("knowledge")
    if re.search(r"recommend|improve|investigate|should|priorit|action", q):
        plan.update({"data_analyst", "classification", "recommendation"})
        if re.search(r"polic", q):
            plan.add("knowledge")
    return [a for a in ORDER if a in plan] or ["knowledge"]


class RetailAgents:
    def __init__(self):
        self.orders, self.reviews, self.report = analysis.load()
        self.summary = analysis.product_summary(self.orders, self.reviews)
        self.index = rag.build_index()
        self.graph = self._build()

    def manager(self, state):
        reply = ask(
            "You route retail questions to agents: data_analyst (sales, revenue, trends), classification (review "
            "complaints), knowledge (company policies), recommendation (advice; also needs data_analyst and "
            "classification). Reply with only a JSON list of agent names.",
            state["query"],
        )
        try:
            chosen = json.loads(re.search(r"\[.*\]", reply, re.S).group())
            plan = [a for a in ORDER if a in chosen]
        except (TypeError, AttributeError, ValueError):
            plan = []
        return {"plan": plan or keyword_plan(state["query"]), "findings": {}, "sources": []}

    def data_analyst(self, state):
        s, m = self.summary, analysis.monthly_sales(self.orders)
        top = s.iloc[0]
        money = lambda t: ", ".join(f"{n} PKR {v:,.0f}" for n, v in t.items())
        channel = analysis.breakdown(self.orders, "channel")
        status = analysis.breakdown(self.orders, "status")
        lines = [
            f"Total net revenue: **PKR {self.orders.net_revenue.sum():,.0f}**.",
            f"Top revenue product: **{s.index[0]}**, PKR {top.net_revenue:,.0f} from {int(top.units_sold):,} units.",
            f"Top 5 by revenue: {money(s.net_revenue.head(5))}.",
            f"Monthly net revenue: {money(m.net_revenue)}.",
            f"Revenue by city: {money(analysis.breakdown(self.orders, 'city').net_revenue)}.",
            f"Online vs store: {money(channel.net_revenue)}.",
            "Orders by status: " + ", ".join(f"{n} {v}" for n, v in status.orders.items()) + ".",
        ]
        return {"findings": {**state["findings"], "Sales analysis": "\n".join(f"- {x}" for x in lines)}}

    def classification(self, state):
        s = self.summary
        counts = self.reviews.category.value_counts()
        by_count, by_rate = s.defects.idxmax(), s.defect_rate_pct.idxmax()
        complaints = self.reviews[self.reviews.category != "Positive Feedback"].review_text.value_counts().head(5)
        lines = [
            f"Most defect complaints: **{by_count}** ({int(s.defects[by_count])}).",
            f"Highest defect complaint rate: **{by_rate}** ({s.defect_rate_pct[by_rate]}% of non-cancelled orders).",
            f"Most common complaint category: **{counts.drop('Positive Feedback').idxmax()}**.",
            "Reviews by category: " + ", ".join(f"{k} {v}" for k, v in counts.items()) + ".",
            "Feedback by product category: " + "; ".join(
                f"{cat} ({', '.join(f'{k} {v}' for k, v in row.items())})"
                for cat, row in analysis.category_feedback(self.reviews).iterrows()) + ".",
            "Commonest complaints: " + "; ".join(f"{k} ({v})" for k, v in complaints.items()),
        ]
        return {"findings": {**state["findings"], "Complaint analysis": "\n".join(f"- {x}" for x in lines)}}

    def knowledge(self, state):
        query = state["query"]
        for name, category in self.orders[["product_name", "category"]].drop_duplicates().itertuples(index=False):
            if name.lower() in query.lower():
                query += f" ({category} product)"
        questions = [query]
        if "recommendation" in state["plan"]:
            # Search policies for the complaint categories found in the data, commonest first.
            counts = self.reviews.category.value_counts().drop("Positive Feedback")
            questions = [f"{label} {' '.join(self.reviews[self.reviews.category == label].review_text.unique()[:5])}"
                         for label in counts.index]
        texts, sources = [], {}
        for q in questions:
            text, hits = rag.answer(self.index, q)
            texts.append(text)
            sources.update({h["id"]: h for h in hits})
        return {"findings": {**state["findings"], "Company policy": "\n\n".join(dict.fromkeys(texts))},
                "sources": list(sources.values())}

    def recommendation(self, state):
        ranked = analysis.priority_products(self.summary).head(3)
        evidence = "\n".join(
            f"- **{name}**: defect rate {r.defect_rate_pct}%, return rate {r.return_rate_pct}%, "
            f"revenue PKR {r.net_revenue:,.0f} (priority score {r.priority_score})"
            for name, r in ranked.iterrows())
        findings = {**state["findings"], "Products to investigate first": evidence}
        advice = ask(
            "You advise retail management. Give at most 5 specific actions based only on the findings. Cite policy "
            "chunk ids in square brackets when you use a policy. Do not invent numbers or policies.",
            f"Question: {state['query']}\n\nFindings:\n{json.dumps(findings)}",
        )
        if advice is None:
            advice = self._rule_advice(ranked, state["sources"])
        findings["Recommendations"] = advice
        return {"findings": findings}

    def _rule_advice(self, ranked, sources):
        """Without an LLM: build actions from the current numbers and the retrieved policy chunks."""
        worst = ranked.iloc[0]
        lines = [f"1. Investigate {ranked.index[0]} first: defect rate {worst.defect_rate_pct}%, "
                 f"return rate {worst.return_rate_pct}%."]
        complaints = self.reviews[self.reviews.category != "Positive Feedback"]
        for n, (label, count) in enumerate(complaints.category.value_counts().items(), start=2):
            issue = complaints[complaints.category == label].review_text.value_counts().index[0]
            words = rag._words(f"{label} {issue}")
            best = max(sources, key=lambda h: len(words & rag._words(h["source"] + " " + h["text"])), default=None)
            policy = f" Policy to apply: {best['text']} [{best['id']}]" if best else ""
            lines.append(f'{n}. {label} ({count} complaints): tackle "{issue}"{policy}')
        return "\n".join(lines)

    def compose(self, state):
        return {"answer": "\n\n".join(f"#### {k}\n{v}" for k, v in state["findings"].items())}

    def _build(self):
        g = StateGraph(State)
        g.add_node("manager", self.manager)
        for name in ORDER:
            g.add_node(name, getattr(self, name))
        g.add_node("compose", self.compose)

        def next_after(current):
            def route(state):
                later = ORDER[ORDER.index(current) + 1:] if current in ORDER else ORDER
                return next((a for a in later if a in state["plan"]), "compose")
            return route

        g.add_edge(START, "manager")
        for name in ["manager", *ORDER]:
            g.add_conditional_edges(name, next_after(name), [*ORDER, "compose"])
        g.add_edge("compose", END)
        return g.compile()

    def run(self, query):
        return self.graph.invoke({"query": query})
