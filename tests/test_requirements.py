from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "context-engine"


def _lines(name: str) -> set[str]:
    return {
        line.strip()
        for line in (ENGINE / name).read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }


def test_mcp_requirements_share_the_rest_service_pins():
    """The MCP venv is installed from requirements-mcp.txt alone but imports the REST app's modules."""
    shared = {line for line in _lines("requirements.txt") if line.startswith(("fastapi==", "httpx=="))}
    assert len(shared) == 2
    assert shared <= _lines("requirements-mcp.txt")


def test_mcp_installer_does_not_install_conflicting_rest_pins():
    installer = (ENGINE.parent / "scripts" / "install-mcp.sh").read_text()
    commands = [line for line in installer.splitlines() if "pip install" in line and not line.startswith("#")]
    assert len(commands) == 1
    assert "requirements-mcp.txt" in commands[0]
