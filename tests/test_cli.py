import json

import pytest

from model_probe.cli import main


def test_cli_lint_exit_codes(demo, capsys):
    with pytest.raises(SystemExit) as e:
        main(["lint", str(demo.root / "schemas" / "invoice.json")])
    assert e.value.code == 1 and "ORDER_TOTAL" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        main(["lint", str(demo.root / "schemas" / "id_card.json")])
    assert e.value.code == 0


def test_cli_diagnose_writes_json(demo, tmp_path, capsys):
    out = tmp_path / "d.json"
    with pytest.raises(SystemExit):
        main(["diagnose", str(demo.root), "--out", str(out)])
    assert json.loads(out.read_text())["shares"]["resolution"] > 0.5
    assert "toy reader" in capsys.readouterr().out
