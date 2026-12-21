"""LangChain tools: thin wrappers around the CRM functions, with descriptions the model reads."""

from langchain_core.tools import BaseTool, tool

from agent_hub import crm


@tool
def find_customer(name: str) -> dict:
    """Look up a customer in the CRM by name (partial names work).
    Returns industry, country and account owner."""
    return crm.find_customer(name)


@tool
def list_open_deals(customer_name: str | None = None) -> list[dict]:
    """List open deals (stage discovery or proposal) with amounts in EUR.
    Pass customer_name to filter to one customer, or leave it empty for all."""
    return crm.list_open_deals(customer_name)


@tool
def create_follow_up_task(customer_name: str, description: str, due_in_days: int = 3) -> dict:
    """Create a follow-up task for a customer. Use only when the user asks to
    schedule, remind or follow up."""
    return crm.create_follow_up_task(customer_name, description, due_in_days)


LOCAL_TOOLS: list[BaseTool] = [find_customer, list_open_deals, create_follow_up_task]


async def load_tools(use_mcp: bool = False) -> list[BaseTool]:
    """Return the CRM tools, either in-process or loaded from the MCP server."""
    if not use_mcp:
        return LOCAL_TOOLS
    import sys

    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient(
        {
            "crm": {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-m", "agent_hub.mcp_server"],
            }
        }
    )
    return await client.get_tools()
