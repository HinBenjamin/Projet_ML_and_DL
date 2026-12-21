import pandas as pd

from amr.data.make_splits import group_labels


def test_group_labels_uses_sra_for_unknown():
    meta = pd.DataFrame(
        {"mlst_group": ["ST131", "unknown", "unknown"], "sra": ["a", "b", "c"]}
    )
    assert list(group_labels(meta)) == ["ST131", "b", "c"]


def test_committed_splits_have_no_group_overlap():
    metas = {
        split: pd.read_parquet(f"data/splits_snp_3way/metadata_{split}.parquet")
        for split in ("train", "val", "test")
    }
    assert [len(m) for m in metas.values()] == [4074, 932, 929]
    assert [int(m["y"].sum()) for m in metas.values()] == [975, 156, 154]
    groups = {
        split: set(group_labels(m).tolist()) for split, m in metas.items()
    }
    assert groups["train"].isdisjoint(groups["val"])
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["val"].isdisjoint(groups["test"])
    for split, m in metas.items():
        y = pd.read_parquet(f"data/splits_snp_3way/y_{split}.parquet")["y"]
        assert (m["y"].to_numpy() == y.to_numpy()).all()
