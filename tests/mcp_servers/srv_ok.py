import asyncio, sys
from mcp.server.fastmcp import FastMCP
m = FastMCP("ok")
@m.tool()
async def slow(n: float) -> str:
    await asyncio.sleep(n); return f"slept {n}"
m.run()
