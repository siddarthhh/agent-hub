import asyncio

from agent_hub.mcp_server import mcp


def test_mcp_server_exposes_crm_tools():
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert names == {"find_customer", "list_open_deals", "create_follow_up_task"}


def test_mcp_tool_returns_crm_data():
    result = asyncio.run(mcp.call_tool("find_customer", {"name": "Fjord"}))
    assert "Fjord Energy" in str(result)


def test_agent_loads_tools_over_mcp_stdio():
    """End to end: start the MCP server as a subprocess and load its tools as LangChain tools."""
    from agent_hub.tools import load_tools

    tools = asyncio.run(load_tools(use_mcp=True))
    assert {t.name for t in tools} == {"find_customer", "list_open_deals", "create_follow_up_task"}
