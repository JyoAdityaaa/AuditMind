# =============================================================================
# DEFERRED — DO NOT MODIFY WITHOUT EXPLICIT INSTRUCTION
#
# MCP (Model Context Protocol) integration hardening is deferred to a future
# phase. The current implementation uses a static mock TAX_RULES database.
#
# Do NOT replace the mock data with live sources, add new tools, or change
# the server transport (stdio → HTTP) without explicit instruction.
# MCP work is intentionally out of scope for the current deployment sprint.
# =============================================================================
import os
import sys
import asyncio
import logging
import requests
from dotenv import load_dotenv
from mcp.server import Server, NotificationOptions
from mcp.server.models import InitializationOptions
import mcp.types as types
from mcp.server.stdio import stdio_server

load_dotenv()

API_KEY = os.getenv("API_KEY")
if not API_KEY:
    print("Error: API_KEY is missing from environment or .env. Exiting.", file=sys.stderr)
    sys.exit(1)

HEADERS = {"X-API-Key": API_KEY}
auditmind_client = requests.Session()
auditmind_client.headers.update(HEADERS)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mcp-server")

server = Server("tax-rules-mcp-server")

# Dummy tax rules database
TAX_RULES = [
    {"topic": "GST", "rule": "Goods and Services Tax (GST) requires quarterly filing for turnover exceeding 5 Cr."},
    {"topic": "TDS", "rule": "Tax Deducted at Source (TDS) under Section 194J is 10% for professional services."},
    {"topic": "80-IAC", "rule": "Section 80-IAC allows eligible startups a 100% tax holiday for 3 consecutive years out of their first 10 years."}
]

@server.list_tools()
async def handle_list_tools() -> list[types.Tool]:
    """
    List available tools.
    """
    return [
        types.Tool(
            name="get_latest_tax_rules",
            description="Fetch latest tax rules, GST updates, and compliance regulations.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The tax topic to search for (e.g., GST, TDS, 80-IAC)"
                    }
                },
                "required": ["query"]
            }
        )
    ]

@server.call_tool()
async def handle_call_tool(name: str, arguments: dict | None) -> list[types.TextContent]:
    """
    Handle tool execution requests.
    """
    if name == "get_latest_tax_rules":
        if not arguments or "query" not in arguments:
            raise ValueError("Missing 'query' argument")
        
        query = arguments["query"].lower()
        results = [rule for rule in TAX_RULES if rule["topic"].lower() in query or query in rule["topic"].lower()]
        
        if results:
            response_text = "\n".join([f"- {r['topic']}: {r['rule']}" for r in results])
        else:
            response_text = "No specific rules found for that query in the live database. General compliance rules apply."
            
        return [
            types.TextContent(
                type="text",
                text=response_text
            )
        ]
    else:
        raise ValueError(f"Unknown tool: {name}")

async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="tax-rules-mcp-server",
                server_version="1.0.0",
                capabilities=server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )

if __name__ == "__main__":
    asyncio.run(main())
