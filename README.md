# KZ-Agent

A **personal AI agent** that runs locally in your terminal — combining a local LLM backend with tool calling, persistent memory, web search, and MCP server integration. KZ-Agent is designed to feel like a capable personal partner: calm, practical, and context-aware.

---

## What It Does

KZ-Agent connects to any **OpenAI-compatible API** (like [LM Studio](https://lmstudio.ai), [llama.cpp server](https://github.com/ggerganov/llama.cpp), or [Ollama](https://ollama.com)) and wraps it with an agentic layer:

- **Tool calling loop** — The model can call built-in tools (calculator, web search, time, shell) in a multi-step reasoning loop before giving you a final answer.
- **Personal memory (RAG)** — A lightweight local retrieval system reads your `memory.md`, `soul.md`, and `agent.md` files to inject personal context into every conversation. No external vector database required.
- **MCP integration** — Connect to any [Model Context Protocol](https://modelcontextprotocol.io) server for additional tools (Notion, databases, custom APIs).
- **Rich terminal UI** — Streaming markdown rendering, live stats, command autocompletion, and conversation history.

---

## Features

| Feature | Description |
|---|---|
| **Streaming chat** | Real-time token streaming with TTFT and throughput stats |
| **Agent tool loop** | Multi-step tool calling (up to N rounds) with duplicate detection |
| **Calculator** | Safe arithmetic evaluation without `eval()` |
| **Web search** | DuckDuckGo HTML search — no API key needed |
| **Time & timezone** | IANA timezone support via `zoneinfo` |
| **Shell commands** | Reviewed, non-chained shell execution with user confirmation |
| **Personal memory** | Keyword-based RAG over local Markdown files |
| **Remember** | Persist durable facts/preferences to `memory.md` |
| **MCP servers** | Discover and call tools from external MCP servers |
| **Session save/load** | Export conversations as JSONL |
| **Benchmarking** | Run prompt sets and measure latency/token throughput |
| **Configurable** | `.env` file, environment variables, or CLI flags |

---

## Project Structure

```
kz-agent/
  test_ai_chat.py          # Main application (full-featured agent)
  test_ai_chat_backup.py   # Minimal backup chat client (no tools)
  examples/                # Template files — copy these to set up your agent
    soul.md                # Personality template (edit with your own)
    memory.md              # Memory template (edit with your own)
    agent.md               # Operating rules template (edit with your own)
    PERSONAL_AGENT.md      # Agent setup documentation template
  prompts.jsonl            # Sample prompts for benchmarking
  mcp_servers.example.json # Example MCP server configuration
  .env                     # API keys and config (git-ignored)
  .gitignore               # Excludes .env and personal files from version control
```

> **Note:** Your personal files (`soul.md`, `memory.md`, `agent.md`, `PERSONAL_AGENT.md`) are **not included** in the repository. They are git-ignored to keep your private data out of public repos. The `examples/` folder contains templates you can customize.

---

## Quick Start

### Prerequisites

- **Python 3.10+**
- A running OpenAI-compatible API server (e.g., LM Studio on `http://127.0.0.1:8888`)

### 1. Install Dependencies

```bash
pip install requests
```

Optional (for rich terminal UI):

```bash
pip install rich prompt_toolkit
```

### 2. Set Up Your Personal Agent Files

The agent needs four personal Markdown files to function. Templates are provided in the `examples/` folder. Copy them to the project root and customize:

```bash
# Copy template files to the project root
cp examples/soul.md .
cp examples/memory.md .
cp examples/agent.md .
cp examples/PERSONAL_AGENT.md .
```

Now edit each file with your own information:

| File | What to put in it |
|---|---|
| **`soul.md`** | Your agent's personality — tone, values, how it should behave |
| **`memory.md`** | Your preferences, project details, goals — things the agent should remember |
| **`agent.md`** | Operating rules — safety boundaries, planning style, communication preferences |
| **`PERSONAL_AGENT.md`** | Documentation about the agent setup (optional, keep as-is or customize) |

**Why is this separate?** Your personal data (preferences, projects, personality) is private. These files are excluded from the git repository via `.gitignore` so you can safely customize them without pushing personal info to a public repo.

### 3. Configure the API

Create a `.env` file in the project root:

```env
KZ_API_URL=http://127.0.0.1:8888/v1/chat/completions
KZ_API_KEY=your-api-key
KZ_MODEL=your-model-name
KZ_TEMPERATURE=0.7
```

Or pass flags directly:

```bash
python test_ai_chat.py --model my-model --temperature 0.4
```

### 4. Run

```bash
python test_ai_chat.py
```

---

## Configuration Reference

All settings can be provided via `.env`, environment variables, or CLI flags.

| Env Variable | CLI Flag | Default | Description |
|---|---|---|---|
| `KZ_API_URL` | `--url` | `http://127.0.0.1:8888/v1/chat/completions` | API endpoint |
| `KZ_API_KEY` | `--api-key` | _(empty)_ | API key |
| `KZ_MODEL` | `--model` | `lmstudio-community/Qwen3.8-27B-GGUF:Q4_K_M` | Model identifier |
| `KZ_TEMPERATURE` | `--temperature` | `0.7` | Sampling temperature (0-2) |
| `KZ_MAX_TOKENS` | `--max-tokens` | _(server default)_ | Max output tokens |
| `KZ_SYSTEM_PROMPT` | `--system-prompt` | `"You are a helpful, precise assistant."` | System prompt |
| `KZ_TIMEOUT` | `--timeout` | `300` | Request timeout (seconds) |
| `KZ_CONTEXT_TOKENS` | `--context-tokens` | `12000` | Context budget before summarization |
| `KZ_TOOLS` | `--no-tools` | `true` | Enable/disable agent tools |
| `KZ_ALLOW_SHELL` | `--allow-shell` | `false` | Allow shell command execution |
| `KZ_MAX_AGENT_STEPS` | `--max-agent-steps` | `6` | Max tool-call rounds per message |
| `KZ_SAVE_DIR` | — | `conversations/` | Directory for saved sessions |
| `KZ_MCP_CONFIG` | — | `mcp_servers.json` | MCP server config path |

---

## Slash Commands

| Command | Description |
|---|---|
| `/help` | List all commands |
| `/clear` | Clear conversation history |
| `/history` | Show recent messages |
| `/save [path]` | Save conversation as JSONL |
| `/load [path]` | Load a saved conversation |
| `/models` | List available models from the server |
| `/model [name]` | Show or switch the active model |
| `/temp [value]` | Show or set temperature |
| `/maxtok [value]` | Show or set max output tokens |
| `/system [text]` | Show or replace the system prompt |
| `/context` | Show estimated context usage |
| `/memory <query>` | Search personal RAG memory |
| `/remember <fact>` | Save a durable memory |
| `/persona` | Show personal agent file info |
| `/mcp` | Show connected MCP servers and tools |
| `/tools [on\|off]` | Toggle agent tool calling |
| `/shell [on\|off]` | Toggle shell tool (requires confirmation) |
| `/stats` | Show session performance stats |
| `/exit` | Quit |

---

## Personal Agent System

KZ-Agent uses a file-based personal context system. Before each task, it retrieves relevant sections from local Markdown files and injects them as context:

| File | Purpose |
|---|---|
| `soul.md` | Personality, tone, and values — shapes how the agent responds |
| `memory.md` | Durable memories: preferences, project facts, decisions |
| `agent.md` | Operating rules, safety boundaries, and planning behavior |
| `memory/*.md` | Optional additional notes, journals, or reference files |

Retrieval uses **keyword overlap** — no embedding API or vector database needed. The agent never sends these files to external services; they stay local.

### Adding Memories

Use the `/remember` command or ask the agent naturally:

```
/remember I prefer concise explanations over verbose ones
```

The agent will reject entries that look like credentials or secrets.

---

## MCP (Model Context Protocol)

KZ-Agent can connect to external MCP servers for additional tools. Copy the example config:

```bash
cp mcp_servers.example.json mcp_servers.json
```

Edit `mcp_servers.json`:

```json
{
  "servers": {
    "notion": {
      "command": "npx",
      "args": ["-y", "@anthropic/mcp-notion"],
      "env": {
        "NOTION_API_KEY": "your-key"
      }
    }
  }
}
```

MCP tools are exposed with names like `mcp__notion__search`. They appear automatically in the agent's tool list.

> Only configure servers you trust. The server process runs with your user account permissions.

---

## Benchmarking

Run a set of prompts and measure performance:

```bash
python test_ai_chat.py --benchmark prompts.jsonl
```

Output format per prompt:

```
  1. TTFT 0.32s | total 2.14s | ~48 tok | 22.4 tok/s | Explain what a polymath...
```

The `prompts.jsonl` file accepts one JSON object per line with a `"prompt"` key, or plain text lines.

---

## Built-in Tools

| Tool | Description |
|---|---|
| `calculator` | Evaluate basic arithmetic (`+`, `-`, `*`, `/`, `//`, `%`, `**`) safely via AST parsing |
| `get_time` | Get current ISO timestamp in any IANA timezone |
| `search_web` | Search DuckDuckGo and return titles, URLs, and snippets (no API key) |
| `run_shell` | Execute a reviewed shell command with user confirmation |

The agent calls these automatically when it determines they're needed. Duplicate calls and excessive web searches are blocked by the agent loop.

---

## Keyboard Shortcuts

- **Ctrl+C** / **Esc** — Interrupt response generation
- **Ctrl+C** at prompt — Exit the chat

Multi-line input: end a line with `\` to continue on the next line.

---

## Safety

- Personal files (`soul.md`, `memory.md`, `agent.md`, `PERSONAL_AGENT.md`) are **git-ignored** — your private data never gets pushed to public repos.
- The `.env` file is also git-ignored to prevent credential leaks.
- The `remember` function rejects entries containing keywords like `api_key`, `password`, `secret`, `token`, `private key`, or `credential`.
- Shell commands require explicit user confirmation and reject dangerous operations (`rm`, `sudo`, command chaining, redirects).
- MCP servers run locally with your user permissions — only configure trusted servers.

---

## License

This project is for personal use. Adapt freely for your own workflows.
