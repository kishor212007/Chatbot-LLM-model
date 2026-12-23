"""Skills layer: every skills/*.md file is one skill (name + description + instructions)."""
import re
from pathlib import Path

SKILLS_DIR = Path(__file__).parent / "skills"


def _parse(path: Path):
    text = path.read_text(encoding="utf-8")
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, re.S)
    meta, body = {}, text
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        body = m.group(2)
    return meta.get("name", path.stem), meta.get("description", ""), body.strip()


def load_skills() -> dict:
    skills = {}
    for p in sorted(SKILLS_DIR.glob("*.md")):
        try:
            name, desc, body = _parse(p)
            skills[name] = {"description": desc, "body": body}
        except Exception as e:
            print(f"[skills] skipped {p.name}: {e}")
    return skills


SKILLS = load_skills()


def skills_index() -> str:
    if not SKILLS:
        return "No skills installed."
    return "\n".join(f"- {n}: {s['description']}" for n, s in SKILLS.items())


def use_skill(name: str) -> str:
    """Load the full instructions of a skill by name. Call this before doing a task a skill covers."""
    skill = SKILLS.get(name)
    if not skill:
        return f"Unknown skill '{name}'. Available: {', '.join(SKILLS) or 'none'}"
    return skill["body"]
