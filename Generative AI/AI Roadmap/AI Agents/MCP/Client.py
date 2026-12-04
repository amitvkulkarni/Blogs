import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_SCRIPT = Path(__file__).with_name("server.py")


async def main() -> None:
    # Tell the client how to launch the server (as a child process over stdio).
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            # 1. Handshake: negotiate protocol version and capabilities.
            await session.initialize()
            print("Connected to MCP server.\n")

            # 2. Discover what the server offers.
            tools = await session.list_tools()
            print("Tools:", [t.name for t in tools.tools])

            resources = await session.list_resource_templates()
            print(
                "Resource templates:",
                [r.uriTemplate for r in resources.resourceTemplates],
            )

            prompts = await session.list_prompts()
            print("Prompts:", [p.name for p in prompts.prompts], "\n")

            # 3. Call a tool.
            result = await session.call_tool("add", {"a": 2, "b": 3})
            print("add(2, 3) =", result.content[0].text)

            # 4. Read a resource.
            resource = await session.read_resource("greeting://Ada")
            print("Resource says:", resource.contents[0].text)

            # 5. Get a prompt.
            prompt = await session.get_prompt("review_code", {"code": "print('hi')"})
            print("Prompt message:", prompt.messages[0].content.text)


if __name__ == "__main__":
    asyncio.run(main())
