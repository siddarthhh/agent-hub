"""The same CRM functions exposed as an MCP server.

Any MCP client (this agent via langchain-mcp-adapters, Claude Desktop, an IDE) can use them.
Run it with:  python -m agent_hub.mcp_server
"""

from mcp.server.fastmcp import FastMCP

from agent_hub import crm

mcp = FastMCP("crm")


@mcp.tool()
def find_customer(name: str) -> dict:
    """Look up a customer in the CRM by name (partial names work)."""
    return crm.find_customer(name)


@mcp.tool()
def list_open_deals(customer_name: str | None = None) -> list[dict]:
    """List open deals (stage discovery or proposal), optionally for one customer."""
    return crm.list_open_deals(customer_name)


@mcp.tool()
def create_follow_up_task(customer_name: str, description: str, due_in_days: int = 3) -> dict:
    """Create a follow-up task for a customer, due in N days."""
    return crm.create_follow_up_task(customer_name, description, due_in_days)


if __name__ == "__main__":
    mcp.run()  # stdio transport
