import json
import shutil

from conftest import ROOT


def test_redo_archives_dependents_once(monkeypatch):
    from common.runner import Job, redo_jobs
    from common.store import Store

    monkeypatch.setenv("PA4_STORE_DISABLE", "1")
    base = ROOT / "results_test" / "redo"
    if base.exists():
        shutil.rmtree(base)
    R = "results_test/redo"
    for d in ("select", "cond_a", "summary", "other"):
        (ROOT / R / d).mkdir(parents=True)
        (ROOT / R / d / "DONE.json").write_text("{}")
        (ROOT / R / d / "out.txt").write_text(f"old {d}")
    jobs = [Job("select", [], f"{R}/select/DONE.json"),
            Job("cond_a", [], f"{R}/cond_a/DONE.json", ["select"]),
            Job("other", [], f"{R}/other/DONE.json"),
            Job("summary", [], f"{R}/summary/DONE.json", ["cond_a", "other"])]
    st = Store()
    redone = redo_jobs(jobs, ["select"], st, "t1")
    assert redone == ["select", "cond_a", "summary"]                       # dependents included, "other" kept
    for d in ("select", "cond_a", "summary"):
        assert not (ROOT / R / d).exists()
        assert (ROOT / "results_test" / "_archive" / "t1" / "redo" / d / "out.txt").read_text() == f"old {d}"
    assert (ROOT / R / "other" / "DONE.json").exists()
    marker = ROOT / "results_test" / "_archive" / "t1" / "REDO.json"
    assert json.loads(marker.read_text())["redone"] == redone
    (ROOT / R / "select").mkdir()                                           # new result after the re-run
    (ROOT / R / "select" / "DONE.json").write_text("{}")
    assert redo_jobs(jobs, ["select"], st, "t1") == []                      # same tag again: no-op
    assert (ROOT / R / "select" / "DONE.json").exists()
    shutil.rmtree(base)
    shutil.rmtree(ROOT / "results_test" / "_archive")
