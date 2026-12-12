import hashlib
import json

import pytest

from mlx_exl3 import cli
from mlx_exl3.dense_q6 import bundled_q6


def test_v2_missing_corrupt_and_valid(tmp_path):
    data = b"sentinel"
    manifest = {"format": "qwen4-exl3-mlx-v2", "overlay": {"sha256": hashlib.sha256(data).hexdigest()}}
    (tmp_path / "mlx-exl3-v2.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Missing or corrupt"):
        bundled_q6(tmp_path)
    path = tmp_path / "mlx" / "dense-q6.safetensors"
    path.parent.mkdir()
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Missing or corrupt"):
        bundled_q6(tmp_path)
    path.write_bytes(data)
    assert bundled_q6(tmp_path) == path


@pytest.mark.parametrize("command", ["serve", "generate"])
def test_prefill_cli(command, monkeypatch):
    args = [command, "dummy"] + (["-p", "ping"] if command == "generate" else [])
    monkeypatch.setattr(cli, "_cmd_" + command, lambda ns: ns.prefill_step_size)
    assert cli.main(args) == 1024
    with pytest.raises(SystemExit):
        cli.main([*args, "--prefill-step-size", "4096"])
    with pytest.raises(SystemExit):
        cli.main([*args, "--speculative", "mtp", "--prefill-step-size", "0"])
    assert cli.main([*args, "--speculative", "mtp", "--prefill-step-size", "4096"]) == 4096

@pytest.mark.parametrize("bundled", [False, True])
def test_checkpoint_layout(tmp_path, bundled):
    from mlx import core as mx

    from mlx_exl3.loader import inspect_checkpoint

    base = tmp_path
    if bundled:
        base = tmp_path / "exl3"
        base.mkdir()
        q6 = tmp_path / "mlx" / "dense-q6.safetensors"
        q6.parent.mkdir()
        q6.write_bytes(b"sample")
        manifest = {
            "format": "qwen4-exl3-mlx-v2",
            "overlay": {"sha256": hashlib.sha256(q6.read_bytes()).hexdigest()},
        }
        (tmp_path / "mlx-exl3-v2.json").write_text(json.dumps(manifest))
    (base / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    mx.save_safetensors(str(base / "model.safetensors"), {"layer.weight": mx.ones((2, 4))})
    info = inspect_checkpoint(tmp_path)
    assert info.model_path == tmp_path
    assert info.num_non_exl3_tensors == 1
    assert info.dense_q6_path == (q6 if bundled else None)
    if bundled:
        q6.write_bytes(b"changed")
        with pytest.raises(ValueError, match="Missing or corrupt"):
            inspect_checkpoint(tmp_path)


def test_malformed_bundle_metadata(tmp_path):
    (tmp_path / "mlx").mkdir()
    (tmp_path / "mlx" / "dense-q6.safetensors").write_bytes(b"sample")
    for bad in ([], {}, {"format": "qwen4-exl3-mlx-v2", "overlay": None}):
        (tmp_path / "mlx-exl3-v2.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="bundle"):
            bundled_q6(tmp_path)
