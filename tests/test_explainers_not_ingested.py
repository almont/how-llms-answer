"""explainers/ is project documentation, not knowledge base: the documented ingest commands must never read it."""

import sys
from contextlib import nullcontext
from pathlib import Path

from rag import ingest, llamaindex_flow

ROOT = Path(__file__).resolve().parent.parent
EXPLAINERS = ROOT / "explainers"
CORPUS = ROOT / "plans/rag-local/corpus-v1.txt"
COUNTERFACTUAL = [ROOT / "docs-extra/counterfactual" / f"{name}.md"
                  for name in ("Blue_milk", "Bacta", "Mynock", "Thermal_detonator")]
DOCUMENTS = 104  # 100 articles in corpus-v1.txt plus the 4 invented documents


def _check(paths: list[Path]) -> None:
    resolved = [path.resolve() for path in paths]
    assert not [p for p in resolved if p.is_relative_to(EXPLAINERS)], "a file from explainers/ was ingested"
    assert len(set(resolved)) == DOCUMENTS


def test_the_explainers_folder_exists_so_this_test_means_something():
    assert any(EXPLAINERS.glob("*.md"))


def test_the_ingest_command_does_not_read_explainers(monkeypatch):
    read = []
    monkeypatch.setattr(ingest.store, "connect", lambda: nullcontext())
    monkeypatch.setattr(ingest.store, "init_schema", lambda conn: None)
    monkeypatch.setattr(ingest, "ingest_file", lambda conn, path, force=False: read.append(path) or "read")
    argv = ["--docs", str(ROOT / "docs"), "--list", str(CORPUS), *map(str, COUNTERFACTUAL)]
    assert ingest.main(argv) == 0
    _check(read)


def test_the_llamaindex_ingest_command_does_not_read_explainers(monkeypatch):
    read = []
    monkeypatch.setattr(llamaindex_flow, "ingest", lambda paths: read.extend(paths))
    monkeypatch.setattr(sys, "argv", ["llamaindex_flow", "ingest", "--docs", str(ROOT / "docs"),
                                      "--list", str(CORPUS), *map(str, COUNTERFACTUAL)])
    llamaindex_flow.main()
    _check(read)
