"""CRM operations as plain Python functions.

They are the single source of truth: tools.py wraps them for LangChain, mcp_server.py
exposes the same functions over MCP. Each returns JSON-friendly dicts.
"""

from datetime import date, timedelta

from sqlalchemy import func, select

from agent_hub.db import Customer, Deal, Task, session

OPEN_STAGES = ("discovery", "proposal")


def _find(s, name: str) -> Customer | None:
    return s.scalar(
        select(Customer).where(func.lower(Customer.name).contains(name.lower().strip()))
    )


def find_customer(name: str) -> dict:
    """Look up a customer by (part of) its name."""
    with session() as s:
        c = _find(s, name)
        if c is None:
            return {"found": False, "query": name}
        return {
            "found": True,
            "id": c.id,
            "name": c.name,
            "industry": c.industry,
            "country": c.country,
            "owner": c.owner,
        }


def list_open_deals(customer_name: str | None = None) -> list[dict]:
    """List open deals (discovery or proposal), optionally for one customer."""
    with session() as s:
        q = select(Deal, Customer).join(Customer).where(Deal.stage.in_(OPEN_STAGES))
        if customer_name:
            q = q.where(func.lower(Customer.name).contains(customer_name.lower().strip()))
        rows = s.execute(q.order_by(Deal.amount_eur.desc())).all()
        return [
            {"customer": c.name, "deal": d.title, "stage": d.stage, "amount_eur": d.amount_eur}
            for d, c in rows
        ]


def create_follow_up_task(customer_name: str, description: str, due_in_days: int = 3) -> dict:
    """Create a follow-up task for a customer, due in N days."""
    with session() as s:
        c = _find(s, customer_name)
        if c is None:
            return {"created": False, "error": f"No customer matches {customer_name!r}"}
        t = Task(
            customer_id=c.id,
            description=description,
            due=date.today() + timedelta(days=max(0, due_in_days)),
        )
        s.add(t)
        s.commit()
        return {"created": True, "task_id": t.id, "customer": c.name, "due": t.due.isoformat()}


def list_customers() -> list[dict]:
    """All customers, by name (used by the demo page)."""
    with session() as s:
        rows = s.scalars(select(Customer).order_by(Customer.name)).all()
        return [
            {"name": c.name, "industry": c.industry, "country": c.country, "owner": c.owner}
            for c in rows
        ]


def list_tasks(limit: int = 20) -> list[dict]:
    """Most recent follow-up tasks (used by the demo page)."""
    with session() as s:
        rows = s.execute(
            select(Task, Customer).join(Customer).order_by(Task.id.desc()).limit(limit)
        ).all()
        return [
            {"customer": c.name, "description": t.description, "due": t.due.isoformat()}
            for t, c in rows
        ]
