import json
import asyncio
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from urllib.parse import urlencode

import mcp_loop

ROOT = Path(__file__).resolve().parents[1]


class LoopIntegrationTests(unittest.TestCase):
    def settings(self):
        settings = mcp_loop.defaults(ROOT)
        # A real Python executable suffices for command assembly tests.
        import sys
        settings.update(mcp_loop_enabled="y", mcp_loop_python=sys.executable)
        return settings

    def test_enable_disable_preserves_other_servers(self):
        original = json.dumps({"mcpServers": {"other": {"command": "external"}}})
        values = {**self.settings(), "mcp_config_json": original,
                  "mcp_native_json": json.dumps({"mcpServers": {"crono-matrix": {"command": "native"}}})}
        mcp_loop.attach(ROOT, values)
        self.assertEqual(set(json.loads(mcp_loop.inline_config(values))["mcpServers"]), {"loopengt", "other", "crono-matrix"})
        self.assertEqual(values["mcp_config_json"], original)
        values["mcp_loop_enabled"] = "n"
        mcp_loop.attach(ROOT, values)
        self.assertNotIn("mcp_loop_json", values)
        self.assertEqual(values["mcp_config_json"], original)

    def test_conflicting_config_is_not_overwritten(self):
        values = {**self.settings(), "mcp_config_json": '{"mcpServers":{"loopengt":{"command":"mine"}}}'}
        with self.assertRaisesRegex(ValueError, "duplicação"):
            mcp_loop.attach(ROOT, values)

    def test_missing_optional_runtime_fails_only_when_enabled(self):
        values = {**self.settings(), "mcp_loop_python": str(ROOT / "not-installed"), "mcp_loop_enabled": "n"}
        mcp_loop.attach(ROOT, values)
        values["mcp_loop_enabled"] = "y"
        with self.assertRaisesRegex(ValueError, "ambiente ausente"):
            mcp_loop.attach(ROOT, values)

    def test_settings_survive_new_launcher_instance(self):
        from web.services import LauncherWebState
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            state = LauncherWebState(settings_file=path)
            settings = self.settings()
            settings["mcp_loop_workspace"] = str(Path(directory) / "my plans")
            state.configure_mcp_loop(settings)
            fresh = LauncherWebState(settings_file=path)
            self.assertEqual(fresh.mcp_loop_settings, settings)
            settings["mcp_loop_enabled"] = "n"
            fresh.configure_mcp_loop(settings)
            self.assertEqual(LauncherWebState(settings_file=path).mcp_loop_settings["mcp_loop_enabled"], "n")

    def test_command_keeps_native_tools_and_sampling_on_toggle(self):
        from launch_model_core import OptimalParams
        from web.services import LauncherWebState
        if __package__:
            from .test_launcher_runtime import LauncherRuntimeTests
        else:
            from test_launcher_runtime import LauncherRuntimeTests
        hardware, metadata = LauncherRuntimeTests._qwen35_fixture()
        optimal = OptimalParams(hardware, metadata)
        with tempfile.TemporaryDirectory() as directory:
            state = LauncherWebState(settings_file=Path(directory) / "settings.json")
            final = state._optimal_values(optimal, metadata)
            final.update(self.settings())
            final.update(model_path=metadata.path, agentic="y",
                         mcp_native_json='',
                         mcp_config_json='{"mcpServers":{"other":{"command":"external"}}}')
            mcp_loop.attach(ROOT, final)
            enabled = optimal.build_cmd(final)
            self.assertEqual(enabled.count("--mcp-servers-json"), 1)
            config = json.loads(enabled[enabled.index("--mcp-servers-json") + 1])
            self.assertEqual(set(config["mcpServers"]), {"other", "loopengt"})
            self.assertEqual(Path(config["mcpServers"]["loopengt"]["args"][0]), ROOT / "mcp-loop" / "loopengt-stdio.py")
            final["mcp_loop_enabled"] = "n"
            mcp_loop.attach(ROOT, final)
            disabled = optimal.build_cmd(final)
            config = json.loads(disabled[disabled.index("--mcp-servers-json") + 1])
            self.assertEqual(set(config["mcpServers"]), {"other"})
            self.assertIn("--agent", enabled)
            self.assertIn("--agent", disabled)
            for flag in ("--temp", "--top-p", "--cache-type-k", "--cache-type-v", "--n-gpu-layers"):
                self.assertEqual(enabled[enabled.index(flag) + 1], disabled[disabled.index(flag) + 1])

    def test_web_form_saves_and_reports_invalid_runtime(self):
        from web import app as web_app
        from web.services import LauncherWebState
        async def post(data):
            messages = []
            async def receive():
                return {"type": "http.request", "body": urlencode(data).encode(), "more_body": False}
            async def send(message):
                messages.append(message)
            await web_app.app({
                "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                "method": "POST", "scheme": "http", "path": "/mcp-loop/configure",
                "query_string": b"", "root_path": "",
                "headers": [(b"content-type", b"application/x-www-form-urlencoded")],
                "client": ("127.0.0.1", 10000), "server": ("127.0.0.1", 7860),
            }, receive, send)
            status = next(m["status"] for m in messages if m["type"] == "http.response.start")
            body = b"".join(m.get("body", b"") for m in messages).decode()
            self.assertEqual(status, 200)
            return body
        with tempfile.TemporaryDirectory() as directory:
            state = LauncherWebState(settings_file=Path(directory) / "settings.json")
            with mock.patch.object(web_app, "state", state):
                # No lifespan: do not start/stop the user's server or evaluator.
                response = asyncio.run(post({**self.settings(), "loop_action": "save"}))
                self.assertIn("MCP Loop salvo", response)
                self.assertEqual(state.mcp_loop_settings["mcp_loop_enabled"], "y")
                response = asyncio.run(post({"mcp_loop_python": str(Path(directory) / "missing"), "loop_action": "save"}))
                self.assertIn("ambiente ausente", response)
                self.assertEqual(state.mcp_loop_settings["mcp_loop_python"], self.settings()["mcp_loop_python"])
                response = asyncio.run(post({"mcp_loop_enabled": "n", "loop_action": "save"}))
                self.assertIn("MCP Loop salvo", response)
                self.assertEqual(state.mcp_loop_settings["mcp_loop_enabled"], "n")


class ExternalLoopTests(unittest.TestCase):
    def agent_info(self):
        return {"model": "test-model", "endpoint": "http://127.0.0.1:8080/v1",
                "context_window": 262144, "modalities": ["text", "image", "audio"],
                "reasoning_enabled": True, "opencode_mcp": {"crono_loop": {
                    "type": "local", "command": ["python", "loop.py"], "enabled": True}}}

    def test_global_sync_preserves_other_mcps_and_removes_only_owned_entry(self):
        from web import services
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "opencode.jsonc"
            original = {"mcp": {"other": {"type": "local", "command": ["other"]}}}
            config.write_text(json.dumps(original))
            state = services.LauncherWebState(settings_file=root / "settings.json")
            state.agent_info = self.agent_info()
            with mock.patch.multiple(services, OPENCODE_GLOBAL_CONFIG=config, OPENCODE_GLOBAL_STATE=root / "ownership.json"):
                state._activate_opencode_global()
                active = json.loads(config.read_text())
                self.assertEqual(set(active["mcp"]), {"other", "crono_loop"})
                self.assertEqual(active["provider"]["crono"]["models"]["test-model"]["modalities"]["input"], ["text", "image", "audio"])
                active["theme"] = "user-change"
                config.write_text(json.dumps(active))
                # A model switch must replace, not retain, the previous capabilities.
                state.agent_info.update(model="plain-model", modalities=["text"], reasoning_enabled=False, opencode_mcp={})
                state._activate_opencode_global()
                changed = json.loads(config.read_text())
                model = changed["provider"]["crono"]["models"]["plain-model"]
                self.assertNotIn("variants", model)
                self.assertFalse(model["attachment"])
                self.assertEqual(changed["mcp"], original["mcp"])
                state._deactivate_opencode_global()
                restored = json.loads(config.read_text())
                self.assertEqual(restored["mcp"], original["mcp"])
                self.assertEqual(restored["theme"], "user-change")

    def test_external_loop_edits_are_not_overwritten(self):
        from web import services
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "opencode.jsonc"
            state = services.LauncherWebState(settings_file=root / "settings.json")
            state.agent_info = self.agent_info()
            with mock.patch.multiple(services, OPENCODE_GLOBAL_CONFIG=config, OPENCODE_GLOBAL_STATE=root / "ownership.json"):
                state._activate_opencode_global()
                current = json.loads(config.read_text())
                current["mcp"]["crono_loop"]["command"] = ["my-custom-command"]
                edited = json.dumps(current)
                config.write_text(edited)
                for action in (state._activate_opencode_global, state._deactivate_opencode_global):
                    with self.assertRaisesRegex(ValueError, "alterado externamente"):
                        action()
                    self.assertEqual(config.read_text(), edited)

    def test_existing_unmanaged_loop_is_preserved(self):
        current = {"mcp": {"crono_loop": {"command": ["mine"]}}}
        with self.assertRaisesRegex(ValueError, "não sobrescrevi"):
            mcp_loop.sync_opencode_mcp(current, {}, self.agent_info()["opencode_mcp"], current)
        self.assertEqual(current["mcp"]["crono_loop"]["command"], ["mine"])

    def test_profile_exports_connection_without_inventing_model_capabilities(self):
        from web import services
        import sys
        exports = mcp_loop.client_exports(ROOT, {"mcp_loop_enabled": "y", "mcp_loop_python": sys.executable})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = services.LauncherWebState(settings_file=root / "settings.json")
            with mock.patch.multiple(services, AGENT_METADATA_FILE=root / "agent-local.json", AGENT_ENV_FILE=root / "agent-local.env.sh"):
                state._write_universal_agent_profile("http://127.0.0.1:8080", "plain", 4096, 3276, ["text"], False, "local", capabilities={"tool_call": False}, server_capabilities={"mcp_loop": exports})
                profile = json.loads((root / "agent-local.json").read_text())
                self.assertFalse(profile["capabilities"]["tool_call"])
                self.assertFalse(profile["reasoning_enabled"])
                self.assertEqual(profile["mcp_servers"], exports["mcp_servers"])
                self.assertEqual(json.loads((root / "opencode-mcp.json").read_text())["mcp"], exports["opencode_mcp"])
                self.assertIn("CRONO_MCP_CONFIG", (root / "agent-local.env.sh").read_text())
                state._write_universal_agent_profile("http://127.0.0.1:8080", "plain", 4096, 3276, ["text"], False, "local")
                self.assertEqual(json.loads((root / "mcp-servers.json").read_text()), {"mcpServers": {}})

    def test_desktop_error_is_visible_in_loop_panel(self):
        from launch_model_ctk import CronoDesktop
        desktop = CronoDesktop.__new__(CronoDesktop)
        desktop._collect_form = lambda: {}
        desktop.loop_status_label = mock.Mock()
        desktop._set_status = mock.Mock()
        desktop.backend = mock.Mock()
        desktop.backend.configure_mcp_loop.side_effect = ValueError("ambiente ausente")
        desktop._run_task = lambda action, done, status: done(action())
        desktop._configure_loop(True)
        self.assertEqual(desktop.loop_status_label.configure.call_args.kwargs["text"], "ambiente ausente")


@unittest.skipUnless(os.environ.get("CRONO_TEST_LOOP_PYTHON"), "Real MCP test: set CRONO_TEST_LOOP_PYTHON to the installed environment")
class RealLoopTests(unittest.TestCase):
    def test_stdio_catalog_plans_and_read_tools(self):
        values = {"mcp_loop_python": os.environ["CRONO_TEST_LOOP_PYTHON"]}
        with tempfile.TemporaryDirectory(prefix="crono-loop-real-") as directory:
            values["mcp_loop_workspace"] = directory
            with mcp_loop.StdioSession(mcp_loop.configuration(ROOT, values)) as session:
                names = {item["name"] for item in session.call("tools/list")["tools"]}
                self.assertEqual(names, {"create_loop", "list_runs", "inspect_trace", "evaluate_run"})
                paths = []
                for _ in range(2):
                    result = session.call("tools/call", {"name": "create_loop", "arguments": {"name": "test-plan", "goal": "Inspect project and report findings"}})
                    self.assertFalse(result.get("isError"), result)
                    payload = result.get("structuredContent") or json.loads(result["content"][0]["text"])
                    self.assertEqual(payload["status"], "planned")
                    self.assertFalse(payload["executed"])
                    plan = Path(payload["spec_path"])
                    self.assertTrue(plan.is_file())
                    self.assertTrue(plan.is_relative_to(Path(directory)))
                    paths.append(plan)
                self.assertNotEqual(paths[0], paths[1])
                self.assertTrue(paths[0].is_file())
                for name, arguments in (("list_runs", {}), ("inspect_trace", {"run_id": "missing"}), ("evaluate_run", {"run_id": "missing"})):
                    result = session.call("tools/call", {"name": name, "arguments": arguments})
                    self.assertFalse(result.get("isError"), result)
                    payload = result.get("structuredContent") or json.loads(result["content"][0]["text"])
                    if name == "list_runs":
                        self.assertEqual(payload["count"], 0)
                    else:
                        self.assertIn("error", payload)
                proc = session.proc
            self.assertIsNotNone(proc.poll())


if __name__ == "__main__":
    unittest.main()
