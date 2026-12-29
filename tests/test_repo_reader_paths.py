import os
import sys

import pytest
from fastapi import HTTPException

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

from app import repo_reader


def test_normalize_repo_path_accepts_common_caller_forms(monkeypatch, tmp_path):
    repo_root = tmp_path / "owner" / "repo"
    repo_root.mkdir(parents=True)
    monkeypatch.setattr(repo_reader.config, "REPO_ROOT", repo_root)

    assert repo_reader.normalize_repo_path("src/app.py") == "src/app.py"
    assert repo_reader.normalize_repo_path("./src/app.py") == "src/app.py"
    assert repo_reader.normalize_repo_path("repo/src/app.py") == "src/app.py"
    assert repo_reader.normalize_repo_path("owner/repo/src/app.py") == "src/app.py"
    assert repo_reader.normalize_repo_path(str(repo_root / "src" / "app.py")) == "src/app.py"


def test_safe_resolve_rejects_absolute_paths_outside_repo(monkeypatch, tmp_path):
    repo_root = tmp_path / "owner" / "repo"
    repo_root.mkdir(parents=True)
    monkeypatch.setattr(repo_reader.config, "REPO_ROOT", repo_root)

    with pytest.raises(HTTPException):
        repo_reader.safe_resolve(str(tmp_path / "outside.py"))


def test_walk_repo_treats_a_file_path_as_a_one_file_scope(monkeypatch, tmp_path):
    from app import config
    from app.repo_reader import walk_repo

    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    code = tmp_path / "owner" / "repo" / "factory.py"
    code.parent.mkdir(parents=True)
    code.write_text("def create_provider():\n    pass\n")
    secret = code.parent / ".env"
    secret.write_text("KEY=1")
    image = code.parent / "logo.png"
    image.write_bytes(b"\x89PNG")
    skipped = tmp_path / "owner" / "repo" / "node_modules" / "x.js"
    skipped.parent.mkdir()
    skipped.write_text("x")

    assert walk_repo(code) == [code]
    assert walk_repo(secret) == []
    assert walk_repo(image) == []
    assert walk_repo(skipped) == []


def test_walk_repo_prunes_skipped_and_installed_package_dirs(monkeypatch, tmp_path):
    from app import config
    from app.repo_reader import walk_repo

    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    repo = tmp_path / "owner" / "repo"
    keep = repo / "app" / "main.py"
    vendored = repo / ".mcp-venv" / "lib" / "python3.13" / "site-packages" / "pkg" / "mod.py"
    modules = repo / "web" / "node_modules" / "lib" / "index.js"
    for path in (keep, vendored, modules):
        path.parent.mkdir(parents=True)
        path.write_text("x = 1\n")

    assert walk_repo(repo) == [keep]


def test_find_in_repo_ranks_files_matching_more_query_terms_first(monkeypatch, tmp_path):
    from app import config
    from app.search_worker import find_in_repo

    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    repo = tmp_path / "owner" / "repo"
    repo.mkdir(parents=True)
    # Alphabetically first files mention only the common term.
    for name in ("a.py", "b.py", "c.py"):
        (repo / name).write_text("from pathlib import Path\n" * 30)
    (repo / "z_reader.py").write_text(
        "def safe_resolve(p):\n    # path traversal guard\n    return p\n"
    )

    matches = find_in_repo("path traversal guard", "owner/repo")

    assert matches[0]["path"] == "owner/repo/z_reader.py"
    assert matches[0]["line_no"] == 2
    assert {m["path"] for m in matches} == {
        "owner/repo/a.py", "owner/repo/b.py", "owner/repo/c.py", "owner/repo/z_reader.py",
    }


SECRET = [
    ".env", ".env.local", ".env.production", ".env.production.local", ".env.prod", "prod.env", ".envrc",
    ".ENV", ".Env.Local", "server.pem", "Server.KEY", "id_ed25519", "credentials.json", "secrets.yaml",
    "client_secret_123.json", "service-account-prod.json", ".npmrc",
]
NOT_SECRET = [
    ".env.example", ".env.local.example", ".env.template", "credentials.sample.json", "credentials.py", "credentials.md",
    "credential-parity.json", "secrets.md", "secret-scan.ts", "next-env.d.ts", "environment.json", "keys.ts",
]


@pytest.mark.parametrize("name", SECRET)
def test_safe_resolve_refuses_secret_files(monkeypatch, tmp_path, name):
    from app import config

    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    (tmp_path / "owner" / "repo").mkdir(parents=True)

    with pytest.raises(HTTPException) as excinfo:
        repo_reader.safe_resolve(f"owner/repo/{name}")
    assert excinfo.value.status_code == 403


@pytest.mark.parametrize("name", NOT_SECRET)
def test_safe_resolve_allows_examples_and_code_about_secrets(monkeypatch, tmp_path, name):
    from app import config

    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    assert repo_reader.safe_resolve(f"owner/repo/{name}").name == name


def test_a_link_does_not_get_around_the_secret_file_rule(monkeypatch, tmp_path):
    from app import config

    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    repo = tmp_path / "owner" / "repo"
    repo.mkdir(parents=True)
    (repo / ".env").write_text("KEY=x")
    (repo / "values.txt").write_text("KEY=x")
    (repo / "settings.json").symlink_to(repo / ".env")
    (repo / ".env.local").symlink_to(repo / "values.txt")
    (repo / "ok.json").write_text("{}")
    for name in ("settings.json", ".env.local"):
        with pytest.raises(HTTPException):
            repo_reader.safe_resolve(f"owner/repo/{name}")
    assert [item.name for item in repo_reader.walk_repo(repo)] == ["ok.json"]


def test_walks_and_file_lists_leave_secret_files_out(monkeypatch, tmp_path):
    from app import config, direct_answers

    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    repo = tmp_path / "owner" / "repo"
    repo.mkdir(parents=True)
    for name in ("credentials.json", "secrets.yaml", "server.pem", ".env.prod", "credentials.py"):
        (repo / name).write_text("x = 1")
    assert [item.name for item in repo_reader.walk_repo(repo)] == ["credentials.py"]
    assert direct_answers._file_paths(repo) == ["owner/repo/credentials.py"]


def test_enclosing_definition_names_the_function_around_a_docstring_hit():
    from app.search_worker import enclosing_definition

    lines = [
        "import os",
        "",
        "def safe_resolve(rel_path):",
        '    """',
        "    Raises HTTP 400 (path traversal guard).",
        '    """',
        "    return rel_path",
        "",
        "TOP_LEVEL = 1",
    ]

    assert enclosing_definition(lines, 4) == ("safe_resolve", 3)
    assert enclosing_definition(lines, 2) == ("safe_resolve", 3)
    assert enclosing_definition(lines, 8) is None
    assert enclosing_definition(["export async function load(x) {", "  return guard(x)", "}"], 1) == ("load", 1)


def test_find_in_repo_reports_lines_tied_for_best(monkeypatch, tmp_path):
    from app import config
    from app.search_worker import find_in_repo

    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    repo = tmp_path / "owner" / "repo"
    repo.mkdir(parents=True)
    (repo / "mcp.py").write_text(
        'REQUEST_TIMEOUT = getenv("REQUEST_TIMEOUT", "120")\n'
        'RUN_TIMEOUT = getenv("RUN_TIMEOUT", "900")\n'
        "POLL = 1\n"
    )

    match = find_in_repo("timeout", "owner/repo")[0]

    assert match["line_no"] == 1
    assert match["also"] == [{"line_no": 2, "line": 'RUN_TIMEOUT = getenv("RUN_TIMEOUT", "900")'}]
