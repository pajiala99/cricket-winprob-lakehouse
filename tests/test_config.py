import os

import pyspark

from cricklake.config import PROJECT_ROOT, load_config
from cricklake.spark import _ignore_other_spark


def test_real_profile_overrides_paths_and_inherits_the_rest():
    real = load_config(PROJECT_ROOT / "conf" / "real.yaml")
    base = load_config(PROJECT_ROOT / "conf" / "pipeline.yaml")
    assert "extends" not in real
    assert real["paths"]["lakehouse"] == "data/real/lakehouse"
    assert real["paths"]["lakehouse"] != base["paths"]["lakehouse"]
    assert real["model"] == base["model"] and real["spark"] == base["spark"]
    assert real["source"]["base_url"] == base["source"]["base_url"]  # nested dicts merge key by key
    assert "ipl_json" in real["source"]["competitions"]


def test_spark_home_of_another_install_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))          # a folder without this project's Spark, or no folder at all
    _ignore_other_spark()
    assert "SPARK_HOME" not in os.environ
    (tmp_path / "jars").mkdir()
    (tmp_path / "jars" / f"spark-core_2.13-{pyspark.__version__}.jar").touch()
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))          # the same version, as on a cluster: kept
    _ignore_other_spark()
    assert os.environ["SPARK_HOME"] == str(tmp_path)
