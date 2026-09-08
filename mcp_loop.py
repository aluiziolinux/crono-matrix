"""Optional LOOPENGT integration; no external dependency in the launcher."""
import json
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
import time

KEYS = ("mcp_loop_enabled", "mcp_loop_python", "mcp_loop_workspace")


def defaults(root):
    root = Path(root).resolve()
    interpreter = root / "mcp-loop" / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return dict(zip(KEYS, ("n", str(interpreter), str(root / ".crono-runtime" / "loops"))))


def normalize(root, values):
    result = defaults(root)
    result.update({key: str(values[key]).strip() for key in KEYS if key in values})
    if result[KEYS[0]] not in {"y", "n"}:
        raise ValueError("MCP Loop: ativação deve ser y ou n.")
    for key in KEYS[1:]:
        if not result[key]:
            raise ValueError("MCP Loop: informe o Python e a pasta de trabalho.")
        result[key] = str(Path(result[key]).expanduser().absolute())
    return result


def configuration(root, values):
    settings = normalize(root, values)
    interpreter = Path(settings["mcp_loop_python"])
    entry = Path(root).resolve() / "mcp-loop" / "loopengt-stdio.py"
    if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
        raise ValueError("MCP Loop: ambiente ausente. Execute python scripts/setup_mcp_loop.py ou selecione o Python do ambiente instalado.")
    if not entry.is_file():
        raise ValueError(f"Adaptador MCP Loop ausente: {entry}")
    return {"command": str(interpreter), "args": [str(entry), "--workspace", settings["mcp_loop_workspace"]]}


def attach(root, values):
    """Compose with existing MCP JSON; keep the injection out of saved settings."""
    settings = normalize(root, values)
    values.update(settings)
    values.pop("mcp_loop_json", None)
    if settings["mcp_loop_enabled"] != "y":
        return
    if str(values.get("host", "127.0.0.1")) not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("MCP Loop exige host loopback.")
    try:
        config = json.loads(values.get("mcp_config_json") or '{"mcpServers": {}}')
        servers = config.setdefault("mcpServers", {})
        if not isinstance(servers, dict):
            raise ValueError("mcpServers deve ser um objeto")
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f"MCP JSON inválido: {exc}") from exc
    loop = configuration(root, settings)
    if "loopengt" in servers and servers["loopengt"] != loop:
        raise ValueError("Já existe loopengt no MCP JSON. Remova a duplicação ou desative o controle MCP Loop.")
    config_file = values.get("mcp_config_file")
    if config_file:
        try:
            file_config = json.loads(Path(config_file).expanduser().read_text(encoding="utf-8"))
            if "loopengt" in file_config.get("mcpServers", {}):
                raise ValueError("loopengt duplicado no arquivo MCP; use apenas uma configuração.")
        except (OSError, ValueError, AttributeError) as exc:
            raise ValueError(f"MCP Loop: {exc}") from exc
    servers["loopengt"] = loop
    values["mcp_loop_json"] = json.dumps(config, ensure_ascii=False)


def inline_config(final):
    """llama.cpp accepts one inline JSON flag; merge independent servers."""
    merged = {"mcpServers": {}}
    for value in (final.get("mcp_native_json"), final.get("mcp_loop_json"), final.get('hf_mcp_json')):
        if not value:
            continue
        try:
            servers = json.loads(value)["mcpServers"]
            for name, config in servers.items():
                if name in merged["mcpServers"]:
                    raise ValueError(f"MCP duplicado: {name}")
                merged["mcpServers"][name] = config
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"Configuração MCP inválida: {exc}") from exc
    return json.dumps(merged, ensure_ascii=False)


def client_exports(root, values):
    """Separate MCP transport from the model's inference capabilities."""
    enabled = normalize(root, values)["mcp_loop_enabled"] == "y"
    if not enabled:
        return {"enabled": False, "mcp_servers": {}, "opencode_mcp": {}}
    config = configuration(root, values)
    return {
        "enabled": True,
        "source": "configured_stdio", "runtime_verified": False,
        "mcp_servers": {"loopengt": config},
        "opencode_mcp": {"crono_loop": {
            "type": "local", "command": [config["command"], *config["args"]],
            "enabled": True, "timeout": 25000,
        }},
    }


def sync_opencode_mcp(current, previous, desired, backup):
    """Merge only owned MCP entries, refusing external edits before any write."""
    if not previous and not desired:
        return
    servers = current.get("mcp", {})
    original = backup.get("mcp", {})
    if not isinstance(servers, dict) or not isinstance(original, dict):
        raise ValueError("mcp em opencode.jsonc deve ser um objeto.")
    servers = dict(servers)
    for name in previous.keys() | desired.keys():
        if name in previous:
            if servers.get(name) != previous[name]:
                raise ValueError(f"MCP '{name}' alterado externamente; não sobrescrevi suas mudanças.")
        elif name in servers and servers[name] != desired[name]:
            raise ValueError(f"Já existe um MCP '{name}' do usuário; não sobrescrevi sua configuração.")
        if name in desired:
            servers[name] = desired[name]
        elif name in original:
            servers[name] = original[name]
        else:
            servers.pop(name, None)
    if servers or "mcp" in backup:
        current["mcp"] = servers
    else:
        current.pop("mcp", None)


class StdioSession:
    """Bounded JSON-RPC diagnostic; always reaps its own child process."""
    def __init__(self, config, timeout=25):
        self.config, self.timeout = config, timeout
        self.responses = queue.Queue()
        self.sequence = 0

    def __enter__(self):
        self.errors = tempfile.TemporaryFile(mode="w+t")
        try:
            self.proc = subprocess.Popen(
                [self.config["command"], *self.config["args"]],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors,
                text=True, encoding="utf-8", bufsize=1,
            )
        except OSError:
            self.errors.close()
            raise
        def read():
            try:
                for line in self.proc.stdout:
                    self.responses.put(line)
            finally:
                self.responses.put(None)
        self.reader = threading.Thread(target=read, daemon=True)
        self.reader.start()
        try:
            self.call("initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "crono-diagnostic", "version": "1"}})
            self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def send(self, message):
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def call(self, method, params=None):
        self.sequence += 1
        self.send({"jsonrpc": "2.0", "id": self.sequence, "method": method, "params": params or {}})
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                line = self.responses.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                raise ValueError(f"MCP Loop: timeout durante {method}.") from None
            if line is None:
                self.errors.seek(0)
                raise ValueError("MCP Loop encerrou: " + self.errors.read()[-1800:])
            try:
                reply = json.loads(line)
            except ValueError:
                raise ValueError("MCP Loop enviou texto fora do protocolo JSON-RPC.") from None
            if reply.get("id") != self.sequence:
                continue
            if "error" in reply:
                raise ValueError(str(reply["error"]))
            return reply["result"]

    def __exit__(self, *_):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3)
        self.reader.join(timeout=1)
        self.proc.stdin.close()
        self.proc.stdout.close()
        self.errors.close()


def probe(root, values):
    config = configuration(root, values)
    with tempfile.TemporaryDirectory(prefix="crono-loop-check-") as directory:
        config["args"][-1] = directory
        with StdioSession(config) as session:
            names = sorted(tool["name"] for tool in session.call("tools/list").get("tools", []))
            if set(names) != {"create_loop", "list_runs", "inspect_trace", "evaluate_run"}:
                raise ValueError(f"Catálogo MCP Loop inesperado: {names}")
            result = session.call("tools/call", {"name": "list_runs", "arguments": {}})
            if result.get("isError"):
                raise ValueError(f"MCP Loop: list_runs falhou: {result}")
    return "MCP Loop conectado: 4 ferramentas verificadas. Planejamento pelo harness; execução/retomada automáticas indisponíveis."
