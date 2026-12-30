from dataclasses import FrozenInstanceError

import pytest

from crashhunter.config import get_config, to_dict


@pytest.mark.parametrize("cp", [1, 2, 3])
def test_defaults(cp):
    config = get_config(cp)
    assert config.data.num_train_scenarios == 10000
    assert config.data.num_val_scenarios == 2000
    assert config.data.train_split != config.data.val_split
    assert config.data.data_path is None
    assert config.data.max_num_objects == 128
    assert config.tuning.rounds == 1
    assert to_dict(config) == get_config(f"CP{cp}").to_dict()
    with pytest.raises(FrozenInstanceError):
        config.data.horizon = 3
