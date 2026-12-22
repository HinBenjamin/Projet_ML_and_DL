from __future__ import annotations

from pathlib import Path

import pytest

from amr.serving.ingest import IngestError, read_mutation_list, unknown_features

SCHEMA = ["SNP_gyrA_Ser83Leu", "SNP_parC_Ser80Ile", "cluster_1"]


def test_text_file_one_mutation_per_line(tmp_path: Path) -> None:
    path = tmp_path / "isolate.txt"
    path.write_text(
        "# isolate 42\nSNP_gyrA_Ser83Leu\n\n  cluster_1  \n", encoding="utf-8"
    )
    assert read_mutation_list(path) == ["SNP_gyrA_Ser83Leu", "cluster_1"]


def test_repeated_lines_collapse_in_file_order(tmp_path: Path) -> None:
    path = tmp_path / "isolate.txt"
    path.write_text("cluster_1\nSNP_parC_Ser80Ile\ncluster_1\n", encoding="utf-8")
    assert read_mutation_list(path) == ["cluster_1", "SNP_parC_Ser80Ile"]


def test_csv_with_feature_column(tmp_path: Path) -> None:
    path = tmp_path / "isolate.csv"
    path.write_text("feature\nSNP_gyrA_Ser83Leu\ncluster_1\n", encoding="utf-8")
    assert read_mutation_list(path) == ["SNP_gyrA_Ser83Leu", "cluster_1"]


def test_csv_presence_column_filters_absent_mutations(tmp_path: Path) -> None:
    path = tmp_path / "isolate.csv"
    path.write_text(
        "feature,present\nSNP_gyrA_Ser83Leu,1\nSNP_parC_Ser80Ile,0\ncluster_1,yes\n",
        encoding="utf-8",
    )
    assert read_mutation_list(path) == ["SNP_gyrA_Ser83Leu", "cluster_1"]


def test_csv_with_non_binary_presence_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "isolate.csv"
    path.write_text("feature,present\ncluster_1,maybe\n", encoding="utf-8")
    with pytest.raises(IngestError, match="non-binary"):
        read_mutation_list(path)


def test_csv_without_feature_column_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "isolate.csv"
    path.write_text("mutation\ncluster_1\n", encoding="utf-8")
    with pytest.raises(IngestError, match="feature"):
        read_mutation_list(path)


def test_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match="No such file"):
        read_mutation_list(tmp_path / "absent.txt")


def test_unsupported_extension_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "isolate.vcf"
    path.write_text("##fileformat=VCFv4.2\n", encoding="utf-8")
    with pytest.raises(IngestError, match="Unsupported extension"):
        read_mutation_list(path)


def test_unknown_features_are_listed_sorted() -> None:
    found = unknown_features(["cluster_1", "zzz", "aaa"], SCHEMA)
    assert found == ["aaa", "zzz"]
