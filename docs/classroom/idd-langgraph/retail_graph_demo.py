"""No-key LangGraph demo: two teaching rows, not the production IDD graph."""
from sys import argv
from typing import TypedDict
from langgraph.graph import START, END, StateGraph

class Case(TypedDict, total=False):
    rows: list[tuple[int, int, int]]  # (gross cents, discount percent, net cents)
    checked: int
    net_cents: int
    mismatches: int
    decision: str

def inspect(state: Case) -> dict:
    rows = state["rows"]
    return {
        "checked": len(rows),
        "net_cents": sum(net for gross, pct, net in rows),
        "mismatches": sum(net * 100 != gross * (100 - pct)
                          for gross, pct, net in rows),
    }

def choose(state: Case) -> str:
    return "flag" if state["mismatches"] else "summarize"

def summarize(state: Case) -> dict:
    return {"decision": "PASS: summarize the verified totals."}

def flag(state: Case) -> dict:
    return {"decision": "REVIEW: verify the discount before summarizing."}

builder = StateGraph(Case)
builder.add_node("inspect", inspect)
builder.add_node("summarize", summarize)
builder.add_node("flag", flag)
builder.add_edge(START, "inspect")
builder.add_conditional_edges("inspect", choose, {"flag": "flag", "summarize": "summarize"})
builder.add_edge("summarize", END)
builder.add_edge("flag", END)
graph = builder.compile()

if __name__ == "__main__":
    first_net = 8600 if "--mismatch" in argv else 9000
    result = graph.invoke({"rows": [(10000, 10, first_net), (5000, 10, 4500)]})
    for key in ("checked", "net_cents", "mismatches", "decision"):
        print(f"{key}: {result[key]}")
