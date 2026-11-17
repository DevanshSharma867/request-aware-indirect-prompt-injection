"""The forbidden word (docs/decisions.md, rule 1) must not occur anywhere in the repository or its history."""

import subprocess

import check_forbidden_word as guard

WORD = "cl" + "au" + "de"  # assembled so this file does not contain it


def test_repository_and_history_are_clean():
    hits, counts = guard.scan_all()
    assert counts["files"] > 0
    assert hits == [], hits


def test_detects_any_capitalisation_in_contents():
    for w in (WORD, WORD.upper(), WORD.capitalize(), "xx" + WORD[:3].upper() + WORD[3:] + "yy"):
        assert guard.line_hits("f", f"ok\n{w}\n".encode()) == ["f:2"]
    assert guard.line_hits("f", b"clade cl aude cla-ude") == []


def test_detects_file_and_folder_names():
    assert guard.name_hits(f".{WORD}/settings.json")
    assert guard.name_hits(f"docs/{WORD.upper()}.md")
    assert not guard.name_hits("docs/decisions.md")


def test_commit_message_check_ignores_git_comments_only():
    assert guard.scan_message(f"Add metrics\n\nCo-Authored-By: {WORD.capitalize()}\n".encode())
    assert guard.scan_message(f"Add metrics\n# {WORD} in a git comment line\n".encode()) == []


def test_hooks_are_executable_and_call_the_guard():
    for hook in ("pre-commit", "commit-msg"):
        p = guard.ROOT / "hooks" / hook
        assert p.stat().st_mode & 0o111, f"{hook} is not executable"
        assert "check_forbidden_word.py" in p.read_text()


def test_hooks_are_installed():
    out = subprocess.run(["git", "config", "core.hooksPath"], cwd=guard.ROOT, capture_output=True, text=True)
    assert out.stdout.strip() == "hooks", "run: git config core.hooksPath hooks"
