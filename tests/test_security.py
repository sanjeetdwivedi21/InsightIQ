"""
tests/test_security.py  -  run with:  python -m pytest tests/test_security.py -v

Automated security hygiene checks. They do NOT replace a professional security review; they catch the common
mistakes (a key committed by accident, a missing .gitignore line, a key echoed in an error, an unused
dependency, a missing requirement).
"""
import ast
import io
import logging
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from src.ai.llm_client import LLMClient, LLMError
from src.utils.logger import RedactingFilter, redact

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "data", "node_modules", ".pytest_cache"}
SECRET = re.compile(r"(nvapi-[A-Za-z0-9_\-]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|"
                    r"api[_-]?key\s*=\s*['\"][A-Za-z0-9_\-]{20,})")
KEY_HERE = "nvapi-" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"        # a fake key, built so this file holds no key-like text


def project_files(suffixes):
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            if f.endswith(suffixes) and f != "test_security.py":
                yield Path(base) / f


def test_no_secret_like_strings_anywhere_in_the_repository():
    hits = [str(p.relative_to(ROOT)) for p in project_files((".py", ".md", ".toml", ".txt", ".example", ".json", ".sql", ".cfg"))
            if SECRET.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert hits == [], f"possible secrets in: {hits}"


def test_gitignore_protects_secrets_and_generated_files():
    lines = {ln.strip() for ln in (ROOT / ".gitignore").read_text().splitlines()}
    for needed in [".env", ".streamlit/secrets.toml", "*.zip", ".venv/", "__pycache__/", "data/processed/*.db"]:
        assert needed in lines, f".gitignore is missing {needed}"


def test_env_example_contains_no_real_secret_values():
    for line in (ROOT / ".env.example").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            name, value = line.split("=", 1)
            if any(w in name.upper() for w in ("KEY", "SECRET", "TOKEN", "PASSWORD")):
                assert value.strip() == "", f"{name} must be empty in .env.example"


def test_redaction_removes_keys_from_text_and_log_lines():
    for text in [f"key is {KEY_HERE} ok", "api_key=abcdef123456", "Authorization: Bearer abcdefghijklmnop1234",
                 "sk-" + "A" * 30, "token: 'abcdefghi'"]:
        cleaned = redact(text)
        assert "[REDACTED]" in cleaned and "ABCDEFGH" not in cleaned and "abcdef123456" not in cleaned, text
    assert redact("max_tokens=4096 and revenue is 5") == "max_tokens=4096 and revenue is 5"      # normal text untouched
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(RedactingFilter())
    log = logging.getLogger("security-test")
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.info("calling with %s and api_key=%s", KEY_HERE, "supersecretvalue")
    log.removeHandler(handler)
    assert "ABCDEFGH" not in stream.getvalue() and "supersecretvalue" not in stream.getvalue()


def test_error_messages_shown_to_users_never_contain_a_key():
    class ProviderError(Exception):
        status_code = 400

    class Completions:
        def create(self, **kw):
            raise ProviderError(f"Incorrect API key provided: {KEY_HERE}")

    c = LLMClient()
    c._client, c.provider, c._settings = SimpleNamespace(chat=SimpleNamespace(completions=Completions())), "nvidia", SimpleNamespace()
    try:
        c.generate("s", [{"role": "user", "content": "x"}])
    except LLMError as exc:
        assert "ABCDEFGH" not in str(exc) and "[REDACTED]" in str(exc)
        return
    raise AssertionError("expected LLMError")


def test_user_interface_code_never_handles_api_keys():
    files = [ROOT / "app.py"] + list((ROOT / "pages").glob("*.py")) + list((ROOT / "views").glob("*.py")) \
        + list((ROOT / "src" / "ui").glob("*.py"))
    for p in files:
        text = p.read_text(encoding="utf-8").lower()
        assert "api_key" not in text and "secret" not in text, p.name


def test_settings_do_not_reveal_the_key_when_printed():
    try:
        import pydantic  # noqa: F401
    except ImportError:
        return
    from config.settings import get_settings
    old = os.environ.get("NVIDIA_API_KEY")
    os.environ["NVIDIA_API_KEY"] = KEY_HERE
    get_settings.cache_clear()
    try:
        s = get_settings()
        assert KEY_HERE not in repr(s) and KEY_HERE not in str(s) and "ABCDEFGH" not in s.model_dump_json()
    finally:
        if old is None:
            os.environ.pop("NVIDIA_API_KEY", None)
        else:
            os.environ["NVIDIA_API_KEY"] = old
        get_settings.cache_clear()


def imported_packages():
    names = set()
    for p in project_files((".py",)):
        rel = p.relative_to(ROOT).parts
        if rel[0] in ("tests", "scripts"):
            continue
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    local = {"src", "database", "config", "views", "pages", "app"}
    return {n for n in names if n not in sys.stdlib_module_names and n not in local and n != "__future__"}


def requirement_names(filename):
    out = set()
    for line in (ROOT / filename).read_text().splitlines():
        line = line.split("#")[0].strip()
        if line and not line.startswith("-"):
            out.add(re.split(r"[<>=!~\[ ]", line)[0].lower().replace("_", "-"))
    return out


def test_every_import_is_in_requirements_and_nothing_heavy_is_unused():
    mapping = {"dotenv": "python-dotenv", "PIL": "pillow"}
    needed = {mapping.get(n, n).lower().replace("_", "-") for n in imported_packages()}
    declared = requirement_names("requirements.txt")
    assert needed <= declared, f"missing from requirements.txt: {sorted(needed - declared)}"
    assert not (declared & {"sqlalchemy", "langchain", "langchain-core", "langchain-anthropic", "langsmith"}), \
        "unused packages are listed in requirements.txt"
    assert {"pytest", "pypdf"} <= requirement_names("requirements-dev.txt")