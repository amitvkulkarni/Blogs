from mcp.server.fastmcp import FastMCP

# The server name is shown to clients during the handshake.
mcp = FastMCP("learning-server")


# TOOL: an action the LLM can ask the client to run. Type hints and the
# docstring become the JSON schema and description the model sees.
@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two integers and return the sum."""
    return a + b


# RESOURCE: read-only data identified by a URI. The {name} part is a template variable.
@mcp.resource("greeting://{name}")
def get_greeting(name: str) -> str:
    """Return a personalised greeting."""
    return f"Hello, {name}! Welcome to MCP."


# PROMPT: a reusable prompt template the user can pick in the client.
@mcp.prompt()
def review_code(code: str) -> str:
    """Build a prompt asking the model to review some code."""
    return f"Please review this Python code and suggest improvements:\n\n{code}"


if __name__ == "__main__":
    # stdio transport: the client launches this script as a subprocess and
    # exchanges JSON-RPC messages over stdin/stdout.
    mcp.run(transport="stdio")
