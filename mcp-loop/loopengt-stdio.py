"""Crono stdio adapter for the separately installed LOOPENGT package."""
import argparse
import contextlib
import os
from pathlib import Path
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    workspace = args.workspace.expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    os.chdir(workspace)

    import structlog
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(file=sys.stderr))
    with contextlib.redirect_stdout(sys.stderr):
        from loopengt.mcp.server.server import create_server
        server = create_server()
    # 0.1.0 can report stub execution as success; resume loads no checkpoint.
    for name in ("run_loop", "resume_loop", "create_loop"):
        server.local_provider.remove_tool(name)
    server.instructions = (
        "Create template-based agent plans and inspect existing traces. "
        "The connected harness executes and verifies the work. "
        "This server does not execute agents or resume checkpoints. "
        "A created plan is not a completed task."
    )

    @server.tool()
    async def create_loop(name: str, goal: str, pattern: str = "sequential") -> dict:
        """Save a template plan for the harness to execute, without overwriting plans.

        No LLM generation or task execution takes place in this tool.
        """
        import yaml
        from loopengt.cli.commands.design import _generate_stub_spec, _generate_stub_design
        from loopengt.core.models.loop_spec import LoopSpec

        spec = _generate_stub_spec(goal, template=None)
        spec.update(name=name, pattern=pattern)
        validated = LoopSpec.model_validate(spec).model_dump(mode="json")
        directory = Path(tempfile.mkdtemp(prefix="plan-", dir=workspace))
        spec_path = directory / "loop.yaml"
        design_path = directory / "loopengt.md"
        spec_path.write_text(yaml.safe_dump(validated, sort_keys=False), encoding="utf-8")
        design_path.write_text(_generate_stub_design(goal, spec), encoding="utf-8")
        return {
            "status": "planned", "executed": False,
            "spec_path": str(spec_path), "design_path": str(design_path),
            "spec": validated,
            "message": "Read the plan, execute its steps using your harness tools, and verify the results.",
        }

    server.run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()
