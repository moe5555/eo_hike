"""Film sketches: renderings of walks for the film, not experiments. Code here, renders in film/renders/ (git-ignored)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def renders(sketch: str, run: Path) -> Path:
    """film/renders/<sketch>/<run path below runs/, joined by _>, created."""
    run = Path(run).resolve()
    try:
        tag = "_".join(run.relative_to(ROOT / "runs").parts)
    except ValueError:
        tag = run.name
    out = ROOT / "film" / "renders" / sketch / tag
    out.mkdir(parents=True, exist_ok=True)
    return out
