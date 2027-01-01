from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from tangor.config import load_config


def test_base_config():
    config = load_config(Path(__file__).resolve().parents[1] / "configs/base.yaml")
    assert config.seed == 82
    assert config.world_size == 1


@pytest.mark.parametrize("extra", ["batch_size: 0", "world_size: -1", "seq_len: nope", "typo: 2"])
def test_invalid_config_fails(tmp_path, extra):
    path = tmp_path / "run.yaml"
    path.write_text("model_id: example/model\nprecision: fp32\n" + extra + "\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)


def test_yaml_does_not_execute_objects(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text("!!python/object/apply:os.system ['echo unsafe']", encoding="utf-8")
    with pytest.raises(yaml.constructor.ConstructorError):
        load_config(path)
