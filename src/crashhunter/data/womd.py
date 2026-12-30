"""Read selected records in order, with TensorFlow confined to CPU."""

from bisect import bisect_right

import jax
import tensorflow as tf
from waymax import datatypes
from waymax.config import DatasetConfig
from waymax.dataloader import dataloader_utils, womd_dataloader, womd_factories

from crashhunter.data.manifests import DEFAULT_DATA, load_manifest, scenario_id, split_spec


def filtered_records(files, ids):
    table = tf.lookup.StaticHashTable(
        tf.lookup.KeyValueTensorInitializer(tf.constant(ids), tf.ones(len(ids), tf.int32)), 0
    )
    records = tf.data.TFRecordDataset(files, buffer_size=16 << 20)
    return records.map(lambda raw: (scenario_id(raw), raw)).filter(
        lambda key, raw: table.lookup(key) > 0
    )


def preprocess(raw, cfg, limit):
    # Waymax's built-in truncation can drop the SDC. Put it first before slicing.
    fields = womd_dataloader.preprocess_serialized_womd_data(raw, cfg)
    mask = tf.equal(fields["state/is_sdc"], 1)
    tf.debugging.assert_equal(tf.reduce_sum(tf.cast(mask, tf.int32)), 1)
    if limit < 1:
        raise ValueError("Object cap must include the SDC")
    if limit >= mask.shape[0]:
        return fields
    ego = tf.argmax(tf.cast(mask, tf.int32))
    xy = tf.stack([fields[f"state/all/{axis}"][:, 10] for axis in ("x", "y")], axis=1)
    distance = tf.reduce_sum(tf.square(xy - xy[ego]), axis=1)
    score = tf.where(fields["state/all/valid"][:, 10] == 1, distance, float("inf"))
    idx = tf.argsort(tf.where(mask, -1.0, score), stable=True)[:limit]
    return {
        k: tf.gather(v, idx) if k.startswith("state/") and k != "state/which_time" else v
        for k, v in fields.items()
    }


@jax.jit
def initial_state(fields):
    state = womd_factories.simulator_state_from_womd_dict(fields)
    return datatypes.update_state_by_log(state, 10)


def scenes(split, manifest, config=DEFAULT_DATA, *, ids=None):
    m = load_manifest(manifest, split, config)
    pattern, *_ = split_spec(split, config)
    files = dataloader_utils.generate_sharded_filenames(pattern)
    cfg = DatasetConfig(path=pattern)
    files = [files[i] for i in m["shards"]]
    names = m["scenario_ids"]
    if ids is not None:
        # Manifests preserve record order but omit shard lengths. Probe boundaries.
        positions = {name: i for i, name in enumerate(names)}
        if not set(ids) <= positions.keys():
            raise ValueError("Scenario absent from manifest")
        starts = [0]
        for path in files[1:]:
            first = next(iter(tf.data.TFRecordDataset(path).take(1)))
            starts.append(positions[scenario_id(first).numpy().decode()])

        selected = {bisect_right(starts, positions[name]) - 1 for name in ids}
        files = [files[i] for i in sorted(selected)]
        names = list(ids)
    pending = set(names)
    ds = filtered_records(files, names)
    ds = ds.map(
        lambda key, raw: (key, preprocess(raw, cfg, config.max_num_objects)), num_parallel_calls=4
    )
    for key, fields in ds.prefetch(8).as_numpy_iterator():
        name = key.decode()
        if name not in pending:
            raise ValueError("Duplicate scenario record")
        pending.remove(name)
        yield name, initial_state(fields)
    if pending:
        raise ValueError(f"Missing {len(pending)} manifest records")


def batches(iterator, size):
    from itertools import islice

    iterator = iter(iterator)
    while batch := list(islice(iterator, size)):
        ids, states = zip(*batch, strict=True)
        yield ids, jax.tree.map(lambda *x: jax.numpy.stack(x), *states)
