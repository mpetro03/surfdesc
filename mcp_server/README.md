# surfdesc MCP server

An [MCP](https://modelcontextprotocol.io) server that lets an LLM agent call the
deployed surfdesc API as a tool. Ask an agent *"compare the roughness of these three
AFM scans"* and it uploads each file to the API, gets the descriptors back, and
reasons over them.

```
agent (Claude Desktop, Claude Code, ...)
  └─ stdio ─> mcp_server/server.py   (runs on your machine, reads the file)
                └─ HTTPS ─> surfdesc API on Azure Container Apps
```

## Tools

| Tool | What it does |
|---|---|
| `compute_surface_descriptors(file_path, pixel_size=1.0, level=True)` | Uploads a height map (`.npy`, `.txt`, `.csv`, `.tsv`, `.asc`) and returns every descriptor |
| `describe_descriptors()` | Meaning and units of each descriptor, so the agent can interpret the numbers |
| `check_service()` | Whether the API is up, and which version is deployed |

## Install

```bash
pip install -e ".[mcp]"      # or: pixi install (the dev environment includes it)
```

## Connect it to an agent

**Claude Code:**

```bash
claude mcp add surfdesc -- /path/to/python /path/to/surfdesc/mcp_server/server.py
```

**Claude Desktop**: add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "surfdesc": {
      "command": "/path/to/python",
      "args": ["/path/to/surfdesc/mcp_server/server.py"],
      "env": { "SURFDESC_ALLOWED_DIR": "/path/to/your/height-maps" }
    }
  }
}
```

Use the Python from the environment where you installed the `mcp` extra (with pixi:
`/path/to/surfdesc/.pixi/envs/default/bin/python`). Restart the app after editing the
config.

## Settings

| Variable | Default | Purpose |
|---|---|---|
| `SURFDESC_API_URL` | the Azure deployment | Point at another instance, e.g. `http://127.0.0.1:8000` for a local uvicorn |
| `SURFDESC_ALLOWED_DIR` | unset (any folder) | Only files inside this folder can be uploaded |

## Design notes

- **The file is read locally and sent to a remote API.** An agent can be steered into
  reading files it shouldn't (prompt injection), so the tool accepts only height-map
  file types, caps the size at 20 MB, and can be limited to one folder with
  `SURFDESC_ALLOWED_DIR`. Use it only with data you may send to the API; the public
  demo is for synthetic or public surfaces.
- **Errors reach the agent as tool errors with a reason** (e.g. the API's 422 message
  for a file with NaN values), so the agent can fix its call or explain the problem.
  Unexpected crashes stay generic, so internal details don't leak to the model.
- **Cold starts:** the API scales to zero, so the first call after idle time can take
  10-20 s. The client timeout is 60 s.
- **Tests** (`tests/test_mcp_server.py`) run a real MCP client against the server, with
  the server's HTTP calls routed to the FastAPI app in-process, so they need no network.
