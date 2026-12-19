"""Delta Lake execution layer with two interchangeable engines.

- ``SparkDeltaLayer`` — PySpark + delta-spark (the Databricks runtime
  pattern: Spark SQL over Delta tables, MERGE upserts, time travel).
- ``LocalDeltaLayer`` — delta-rs (``deltalake``) + pandas, for machines
  without a JVM. Same Delta format, same table layout, same MERGE and
  time-travel semantics.

``LAKEHOUSE_ENGINE=auto`` prefers Spark and falls back to local. Both write
real Delta Lake tables; the pipeline code above this layer does not change.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import pandas as pd


class DeltaLayer(Protocol):
    name: str

    def write(self, df: pd.DataFrame, path: Path, mode: str = "overwrite") -> None: ...

    def read(self, path: Path, version: int | None = None) -> pd.DataFrame: ...

    def merge_upsert(self, df: pd.DataFrame, path: Path, key: str) -> None: ...

    def history(self, path: Path) -> list[dict]: ...


class LocalDeltaLayer:
    """Delta Lake via delta-rs. No JVM required."""

    name = "delta-rs (local)"

    def write(self, df: pd.DataFrame, path: Path, mode: str = "overwrite") -> None:
        from deltalake import write_deltalake

        path.parent.mkdir(parents=True, exist_ok=True)
        write_deltalake(str(path), df, mode=mode, schema_mode="overwrite")

    def read(self, path: Path, version: int | None = None) -> pd.DataFrame:
        from deltalake import DeltaTable

        table = DeltaTable(str(path), version=version)
        return table.to_pandas()

    def merge_upsert(self, df: pd.DataFrame, path: Path, key: str) -> None:
        from deltalake import DeltaTable

        if not (path / "_delta_log").exists():
            self.write(df, path)
            return
        table = DeltaTable(str(path))
        (
            table.merge(
                source=df,
                predicate=f"target.{key} = source.{key}",
                source_alias="source",
                target_alias="target",
            )
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute()
        )

    def history(self, path: Path) -> list[dict]:
        from deltalake import DeltaTable

        return list(DeltaTable(str(path)).history())


class SparkDeltaLayer:
    """Delta Lake via PySpark + delta-spark (Databricks runtime pattern).

    Data crosses the Python/JVM boundary through Parquet exchange files so
    every Spark task (Delta write, MERGE, time-travel read) executes
    JVM-side. That keeps the layer working in restricted sandboxes where
    Spark's Python-worker sockets are unreliable, while the Delta
    operations themselves are exactly the ones a Databricks runtime runs.
    """

    name = "delta-spark (PySpark)"

    def __init__(self) -> None:
        os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
        # Workers must run the same interpreter as the driver (venv-safe).
        import sys

        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
        from pyspark.sql import SparkSession

        builder = (
            SparkSession.builder.appName("clinical-lakehouse-evals")
            .master("local[2]")
            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
            .config(
                "spark.sql.catalog.spark_catalog",
                "org.apache.spark.sql.delta.catalog.DeltaCatalog",
            )
            .config("spark.driver.memory", "1g")
            .config("spark.ui.enabled", "false")
            # Bind RPC to loopback: in proxied sandboxes the default host
            # resolution can land on a proxy address and break Spark RPC.
            .config("spark.driver.host", "127.0.0.1")
            .config("spark.driver.bindAddress", "127.0.0.1")
        )
        # Prefer locally provisioned Delta jars (DELTA_JARS_DIR or ./delta-jars)
        # so the session works in network-restricted environments; otherwise
        # resolve the Delta jars from Maven via delta-spark's helper.
        jars = self._local_delta_jars()
        if jars:
            # Local mode runs driver+executor in one JVM, so the classpath
            # alone is enough; spark.jars would additionally ship the jars
            # over RPC, which restricted sandboxes can interfere with.
            builder = builder.config(
                "spark.driver.extraClassPath", ":".join(str(j) for j in jars)
            ).config(
                "spark.executor.extraClassPath", ":".join(str(j) for j in jars)
            )
            self.spark = builder.getOrCreate()
        else:
            from delta import configure_spark_with_delta_pip

            self.spark = configure_spark_with_delta_pip(builder).getOrCreate()
        self.spark.sparkContext.setLogLevel("ERROR")

    @staticmethod
    def _local_delta_jars() -> list[Path]:
        candidates = []
        env_dir = os.environ.get("DELTA_JARS_DIR")
        if env_dir:
            candidates.append(Path(env_dir))
        candidates.append(Path.cwd() / "delta-jars")
        for directory in candidates:
            jars = sorted(directory.glob("delta-*.jar")) if directory.exists() else []
            if jars:
                extra = sorted(directory.glob("antlr4-runtime-*.jar"))
                return jars + extra
        return []

    def _to_spark(self, df: pd.DataFrame):
        """pandas -> Spark DataFrame via a Parquet exchange file (JVM-side)."""
        import tempfile

        tmp = Path(tempfile.mkdtemp(prefix="lakehouse-exchange-")) / "data.parquet"
        df.to_parquet(tmp)
        return self.spark.read.parquet(str(tmp))

    def _to_pandas(self, sdf) -> pd.DataFrame:
        """Spark DataFrame -> pandas via a Parquet exchange file (JVM-side)."""
        import tempfile

        tmp = Path(tempfile.mkdtemp(prefix="lakehouse-exchange-")) / "out"
        sdf.write.mode("overwrite").parquet(str(tmp))
        return pd.read_parquet(tmp)

    def write(self, df: pd.DataFrame, path: Path, mode: str = "overwrite") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        sdf = self._to_spark(df)
        writer = sdf.write.format("delta").mode(mode)
        if mode == "overwrite":
            writer = writer.option("overwriteSchema", "true")
        writer.save(str(path))

    def read(self, path: Path, version: int | None = None) -> pd.DataFrame:
        reader = self.spark.read.format("delta")
        if version is not None:
            reader = reader.option("versionAsOf", version)
        return self._to_pandas(reader.load(str(path)))

    def merge_upsert(self, df: pd.DataFrame, path: Path, key: str) -> None:
        from delta.tables import DeltaTable

        if not (path / "_delta_log").exists():
            self.write(df, path)
            return
        target = DeltaTable.forPath(self.spark, str(path))
        source = self._to_spark(df)
        (
            target.alias("target")
            .merge(source.alias("source"), f"target.{key} = source.{key}")
            .whenMatchedUpdateAll()
            .whenNotMatchedInsertAll()
            .execute()
        )

    def history(self, path: Path) -> list[dict]:
        from delta.tables import DeltaTable

        rows = DeltaTable.forPath(self.spark, str(path)).history().collect()
        return [row.asDict() for row in rows]

    def stop(self) -> None:
        self.spark.stop()


def get_layer(engine: str = "auto") -> DeltaLayer:
    """Resolve the execution layer. ``auto`` prefers Spark, falls back local."""
    if engine == "local":
        return LocalDeltaLayer()
    if engine == "spark":
        return SparkDeltaLayer()
    # auto
    java_home = os.environ.get("JAVA_HOME")
    try:
        import delta  # noqa: F401
        import pyspark  # noqa: F401

        if not java_home:
            # Look for a JDK in the usual local spots before giving up on Spark.
            for candidate in (Path.home() / "workspace/bin/jdk-17",):
                if (candidate / "bin/java").exists():
                    os.environ["JAVA_HOME"] = str(candidate)
                    java_home = str(candidate)
                    break
        if java_home:
            return SparkDeltaLayer()
    except Exception:
        pass
    return LocalDeltaLayer()
