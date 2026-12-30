import hashlib
import json

import pytest
import tensorflow as tf
from waymax.dataloader.dataloader_utils import generate_sharded_filenames

from crashhunter.config import DataConfig
from crashhunter.data.manifests import generate_manifest, load_manifest, scenario_id, shard_order
from crashhunter.data.womd import filtered_records, scenes


def record(name):
    return tf.train.Example(
        features=tf.train.Features(
            feature={
                "scenario/id": tf.train.Feature(
                    bytes_list=tf.train.BytesList(value=[name.encode()])
                ),
                "dummy": tf.train.Feature(int64_list=tf.train.Int64List(value=[1])),
            }
        )
    ).SerializeToString()


def test_local_records(tmp_path):
    pattern = str(tmp_path / "foo@5")
    cfg = DataConfig(
        training_path=pattern, num_train_scenarios=5, train_per_shard=4, shard_margin=0
    )
    order = shard_order(5, 5, cfg.train_seed, 4, 0)
    assert order == shard_order(5, 5, cfg.train_seed, 4, 0)
    assert order[:2] == sorted(order[:2]) and sorted(order) == list(range(5))
    files = generate_sharded_filenames(pattern)
    for i, name in enumerate(files):
        with tf.io.TFRecordWriter(name) as writer:
            for j in range(2):
                writer.write(record(f"{i}-{j}"))
    assert scenario_id(record("abc")).numpy() == b"abc"
    path = tmp_path / "subset.json"
    with pytest.raises(FileNotFoundError, match="pod"):
        next(scenes("training", path, cfg))
    m = generate_manifest(path, "training", cfg)
    assert m == load_manifest(path, "training", cfg)
    ids = [f"{i}-{j}" for i in order for j in range(2)][:5]
    assert m["shards"] == order[:3] and m["scenario_ids"] == ids
    assert m["sha256"] == hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
    records = filtered_records([files[i] for i in order], ids)
    assert [k.decode() for k, _ in records.as_numpy_iterator()] == ids
    for bad in (
        dict(count=4),
        dict(sha256="bad"),
        dict(scenario_ids=ids[:4] + ids[:1]),
        dict(shards=[99]),
    ):
        path.write_text(json.dumps(m | bad))
        with pytest.raises(ValueError):
            load_manifest(path, "training", cfg)


def test_mock_loader(tmp_path, monkeypatch):
    from crashhunter.data import womd

    pattern = str(tmp_path / "mock@1")
    cfg = DataConfig(training_path=pattern, num_train_scenarios=1, max_num_objects=2)
    filename = generate_sharded_filenames(pattern)[0]
    with tf.io.TFRecordWriter(filename) as writer:
        writer.write(record("a"))
        writer.write(record("b"))
    path = tmp_path / "training.json"
    generate_manifest(path, "training", cfg)

    def fake(raw, config):
        return {
            "state/is_sdc": tf.constant([0, 0, 1, 0]),
            "state/all/x": tf.constant(
                [[0.0] * 10 + [20.0], [0.0] * 11, [0.0] * 11, [30.0] * 10 + [1.0]]
            ),
            "state/all/y": tf.zeros((4, 11)),
            "state/all/valid": tf.constant([[1] * 11, [0] * 11, [1] * 11, [1] * 11]),
            "state/id": tf.range(4),
            "key": scenario_id(raw),
        }

    monkeypatch.setattr(womd.womd_dataloader, "preprocess_serialized_womd_data", fake)
    monkeypatch.setattr(womd, "initial_state", lambda fields: fields["state/id"].tolist())
    assert list(scenes("training", path, cfg)) == [("a", [2, 3])]
    with tf.io.TFRecordWriter(filename) as writer:
        writer.write(record("b"))
    with pytest.raises(ValueError, match="Missing"):
        list(scenes("training", path, cfg))


def test_pod_manifests():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "manifests"
    if not all((root / f"{split}.json").exists() for split in ("training", "validation")):
        pytest.skip("Pod manifests absent")
    train = load_manifest(root / "training.json", "training")
    val = load_manifest(root / "validation.json", "validation")
    assert train["sha256"].startswith("51249c24") and train["count"] == 10000
    assert val["sha256"].startswith("43c9c814") and val["count"] == 2000
    assert set(train["scenario_ids"]).isdisjoint(val["scenario_ids"])
