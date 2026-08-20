# Personal agent setup

The personal layer is intentionally file-based and easy to inspect:

- `agent.md` — operating rules, safety boundaries, and planning behavior
- `soul.md` — tone, values, and personality
- `memory.md` — durable user-approved memories
- `memory/*.md` — optional additional notes, journals, project briefs, or reference files

Before each task, KZ retrieves relevant sections from these files and supplies
them as context to the model. Retrieval is local and transparent: it uses
keyword overlap, so it does not require an embedding API or a separate vector
database.

## MCP sources

Copy `mcp_servers.example.json` to `mcp_servers.json`, then add MCP servers
using the standard stdio format. KZ will initialize each server, discover its
tools, and expose them to the model with names like:

```text
mcp__notion__search
mcp__database__query
```

The server process runs locally with the permissions of your user account.
Only configure servers you trust. Keep credentials in the server's environment
or secret manager rather than in this repository.

For a Notion or database MCP server, the agent can search or fetch records only
when that server is configured and running. Without one, the local memory and
built-in tools continue to work.

## Useful commands

```text
/memory polymath
/remember The user prefers concise explanations
/persona
/mcp
```