"""A small CRM-style data model (customers, deals, tasks), similar to what a HubSpot
integration would sync into a shared database."""

from datetime import date

from sqlalchemy import ForeignKey, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from agent_hub.config import get_settings


class Base(DeclarativeBase):
    pass


class Customer(Base):
    __tablename__ = "customers"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120), unique=True)
    industry: Mapped[str] = mapped_column(String(80))
    country: Mapped[str] = mapped_column(String(60))
    owner: Mapped[str] = mapped_column(String(80))


class Deal(Base):
    __tablename__ = "deals"
    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"))
    title: Mapped[str] = mapped_column(String(160))
    stage: Mapped[str] = mapped_column(String(40))  # e.g. discovery, proposal, won, lost
    amount_eur: Mapped[int]


class Task(Base):
    __tablename__ = "tasks"
    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"))
    description: Mapped[str] = mapped_column(String(300))
    due: Mapped[date]


_engine = None
_SessionLocal: sessionmaker[Session] | None = None


def init_db(url: str | None = None, seed: bool = True) -> None:
    """Create tables (and demo data) for the given database URL."""
    global _engine, _SessionLocal
    _engine = create_engine(url or get_settings().database_url)
    _SessionLocal = sessionmaker(_engine, expire_on_commit=False)
    Base.metadata.create_all(_engine)
    if seed:
        seed_demo_data()


def session() -> Session:
    if _SessionLocal is None:
        init_db()
    assert _SessionLocal is not None
    return _SessionLocal()


DEMO_CUSTOMERS = [
    ("Nordwind Logistik", "Logistics", "Germany", "Anna"),
    ("Fjord Energy", "Energy", "Norway", "Lars"),
    ("Alpen Medtech", "Healthcare", "Austria", "Jonas"),
    ("Helix Retail", "Retail", "Switzerland", "Anna"),
    ("Saga Software", "Software", "Sweden", "Lars"),
]

DEMO_DEALS = [
    ("Nordwind Logistik", "HubSpot Service Hub rollout", "proposal", 48000),
    ("Nordwind Logistik", "AI ticket triage agent", "discovery", 22000),
    ("Fjord Energy", "CRM migration from Salesforce", "won", 95000),
    ("Alpen Medtech", "Sales Hub onboarding", "lost", 18000),
    ("Helix Retail", "Customer support chatbot", "proposal", 36000),
    ("Saga Software", "Partner portal integration", "discovery", 27000),
]


def seed_demo_data() -> None:
    with session() as s:
        if s.scalar(select(Customer).limit(1)):
            return
        by_name = {}
        for name, industry, country, owner in DEMO_CUSTOMERS:
            c = Customer(name=name, industry=industry, country=country, owner=owner)
            s.add(c)
            by_name[name] = c
        s.flush()
        for cname, title, stage, amount in DEMO_DEALS:
            s.add(Deal(customer_id=by_name[cname].id, title=title, stage=stage, amount_eur=amount))
        s.commit()
