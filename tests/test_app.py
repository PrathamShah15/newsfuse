import json

import pytest
from fastapi.testclient import TestClient

from newsfuse import cli
from newsfuse.api import app

client = TestClient(app)
FLOOD = client.get("/api/examples").json()[0]["documents"]


def test_page():
    r = client.get("/")
    assert r.status_code == 200 and "NewsFuse" in r.text


def test_summary():
    r = client.post("/api/summarize", json={"documents": FLOOD, "words": 60})
    assert r.status_code == 200
    body = r.json()
    assert body["sentences"] and body["source_sentences"][body["sentences"][0]["source"]][0] in range(4)


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"documents": []}, 422),
        ({"documents": ["  "]}, 422),
        ({"documents": ["Hello there."], "words": 5}, 422),
        ({"documents": ["a" * 60_000]}, 422),
        ({"documents": ["a" * 49_000] * 5}, 413),
        ({"documents": ["Hello there."] * 31}, 422),
    ],
)
def test_bad_requests(body, status):
    assert client.post("/api/summarize", json=body).status_code == status


def test_cli_summarize(tmp_path, capsys):
    files = []
    for i, text in enumerate([*FLOOD, FLOOD[1]]):
        files.append(str(tmp_path / f"{i}.txt"))
        (tmp_path / f"{i}.txt").write_text(text)
    assert cli.main(["summarize", *files, "--words", "80"]) == 0
    out = capsys.readouterr()
    assert "[1]" in out.out and "article 5 repeats article 2" in out.err
    assert cli.main(["summarize", *files, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["sentences"]


def test_cli_benchmark_and_factcheck(tmp_path, capsys):
    data = tmp_path / "d.jsonl"
    row = {"documents": FLOOD, "summary": "Rain flooded Marlow Bay. 200 people left their homes."}
    data.write_text((json.dumps(row) + "\n") * 4)
    out = tmp_path / "r.json"
    assert cli.main(["benchmark", "--jsonl", str(data), "--workers", "1", "--out", str(out)]) == 0
    assert {r["system"] for r in json.loads(out.read_text())["systems"]} >= {"Lead", "Learned"}
    assert cli.main(["factcheck", "--jsonl", str(data)]) == 0
    assert "| faithful |" in capsys.readouterr().out
