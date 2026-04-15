"""Telemetry service for disTensor cloud.

Handles metrics and logs ingestion and querying.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class Metric:
    """A single metric data point.

    Example:
        >>> from distensor.cloud.services.telemetry import Metric
        >>> metric = Metric(name="loss", value=1.23)
        >>> metric.name
        'loss'
    """

    name: str
    value: float
    timestamp: float | None = None
    labels: dict[str, str] | None = None


@dataclass
class LogEntry:
    """A log entry.

    Example:
        >>> from distensor.cloud.services.telemetry import LogEntry
        >>> entry = LogEntry(level="INFO", message="run started")
        >>> entry.level
        'INFO'
    """

    level: str  # "DEBUG", "INFO", "WARNING", "ERROR"
    message: str
    timestamp: float | None = None
    labels: dict[str, str] | None = None


@dataclass
class DataPoint:
    """A metric data point for queries.

    Example:
        >>> from distensor.cloud.services.telemetry import DataPoint
        >>> point = DataPoint(timestamp=1700000000.0, value=0.5, labels={})
        >>> point.value
        0.5
    """

    timestamp: float
    value: float
    labels: dict[str, str]


@dataclass
class TimeWindow:
    """Time window for queries.

    Example:
        >>> from distensor.cloud.services.telemetry import TimeWindow
        >>> window = TimeWindow(start=0.0, end=10.0, step_seconds=5)
        >>> window.step_seconds
        5
    """

    start: float  # Unix timestamp
    end: float  # Unix timestamp
    step_seconds: int = 60  # Resolution


class TelemetryService:
    """Service for metrics and logs ingestion.

    MVP: In-memory storage with size limits.
    Production would use Prometheus/InfluxDB for metrics and
    Loki/Elasticsearch for logs.

    Example:
        >>> from distensor.cloud.services.telemetry import TelemetryService
        >>> service = TelemetryService()
        >>> isinstance(service, TelemetryService)
        True
    """

    def __init__(
        self,
        max_metrics_per_run: int = 10000,
        max_logs_per_run: int = 10000,
    ) -> None:
        """Initialize the telemetry service.

        Args:
            max_metrics_per_run: Max metrics to store per run.
            max_logs_per_run: Max logs to store per run.

        Example:
            >>> from distensor.cloud.services.telemetry import TelemetryService
            >>> service = TelemetryService(max_metrics_per_run=100)
        """
        self._max_metrics = max_metrics_per_run
        self._max_logs = max_logs_per_run

        # In-memory storage (MVP)
        # run_id -> list of metrics/logs
        self._metrics: dict[str, list[dict]] = {}
        self._logs: dict[str, list[dict]] = {}

    def ingest_metrics(self, run_id: str, metrics: list[Metric]) -> int:
        """Ingest metrics for a run.

        Args:
            run_id: Run ID.
            metrics: List of metrics.

        Returns:
            Number of metrics ingested.

        Example:
            >>> from distensor.cloud.services.telemetry import Metric, TelemetryService
            >>> service = TelemetryService()
            >>> count = service.ingest_metrics("run-1", [Metric(name="loss", value=1.0)])
        """
        if run_id not in self._metrics:
            self._metrics[run_id] = []

        now = time.time()
        count = 0

        for metric in metrics:
            if len(self._metrics[run_id]) >= self._max_metrics:
                # Evict oldest
                self._metrics[run_id] = self._metrics[run_id][len(metrics) :]

            self._metrics[run_id].append(
                {
                    "name": metric.name,
                    "value": metric.value,
                    "timestamp": metric.timestamp or now,
                    "labels": metric.labels or {},
                }
            )
            count += 1

        logger.debug(f"Ingested {count} metrics for run {run_id}")
        return count

    def ingest_logs(self, run_id: str, logs: list[LogEntry]) -> int:
        """Ingest logs for a run.

        Args:
            run_id: Run ID.
            logs: List of log entries.

        Returns:
            Number of logs ingested.

        Example:
            >>> from distensor.cloud.services.telemetry import LogEntry, TelemetryService
            >>> service = TelemetryService()
            >>> count = service.ingest_logs("run-1", [LogEntry(level="INFO", message="ok")])
        """
        if run_id not in self._logs:
            self._logs[run_id] = []

        now = time.time()
        count = 0

        for log in logs:
            if len(self._logs[run_id]) >= self._max_logs:
                # Evict oldest
                self._logs[run_id] = self._logs[run_id][len(logs) :]

            self._logs[run_id].append(
                {
                    "level": log.level,
                    "message": log.message,
                    "timestamp": log.timestamp or now,
                    "labels": log.labels or {},
                }
            )
            count += 1

        logger.debug(f"Ingested {count} logs for run {run_id}")
        return count

    def query_metrics(
        self,
        run_id: str,
        metric_name: str,
        window: TimeWindow,
    ) -> list[DataPoint]:
        """Query metrics for a run.

        Args:
            run_id: Run ID.
            metric_name: Metric name to query.
            window: Time window.

        Returns:
            List of data points.

        Example:
            >>> from distensor.cloud.services.telemetry import Metric, TelemetryService, TimeWindow
            >>> service = TelemetryService()
            >>> service.ingest_metrics("run-1", [Metric(name="loss", value=1.0, timestamp=1.0)])
            1
            >>> points = service.query_metrics("run-1", "loss", TimeWindow(start=0.0, end=2.0))
            >>> len(points)
            1
        """
        if run_id not in self._metrics:
            return []

        results = []
        for m in self._metrics[run_id]:
            if m["name"] != metric_name:
                continue
            if m["timestamp"] < window.start or m["timestamp"] > window.end:
                continue

            results.append(
                DataPoint(
                    timestamp=m["timestamp"],
                    value=m["value"],
                    labels=m["labels"],
                )
            )

        # Sort by timestamp
        results.sort(key=lambda x: x.timestamp)
        return results

    def query_logs(
        self,
        run_id: str,
        window: TimeWindow,
        levels: list[str] | None = None,
        search: str | None = None,
        limit: int = 100,
    ) -> list[dict]:
        """Query logs for a run.

        Args:
            run_id: Run ID.
            window: Time window.
            levels: Optional filter by log levels.
            search: Optional search string.
            limit: Maximum logs to return.

        Returns:
            List of log entries.

        Example:
            >>> from distensor.cloud.services.telemetry import (
            ...     LogEntry,
            ...     TelemetryService,
            ...     TimeWindow,
            ... )
            >>> service = TelemetryService()
            >>> service.ingest_logs(
            ...     "run-1", [LogEntry(level="INFO", message="hello", timestamp=1.0)]
            ... )
            1
            >>> logs = service.query_logs("run-1", TimeWindow(start=0.0, end=2.0))
        """
        if run_id not in self._logs:
            return []

        results = []
        for log in self._logs[run_id]:
            if log["timestamp"] < window.start or log["timestamp"] > window.end:
                continue
            if levels and log["level"] not in levels:
                continue
            if search and search.lower() not in log["message"].lower():
                continue

            results.append(log)
            if len(results) >= limit:
                break

        # Sort by timestamp descending (newest first)
        results.sort(key=lambda x: x["timestamp"], reverse=True)
        return results[:limit]

    def get_metric_names(self, run_id: str) -> list[str]:
        """Get available metric names for a run.

        Args:
            run_id: Run ID.

        Returns:
            List of unique metric names.

        Example:
            >>> from distensor.cloud.services.telemetry import Metric, TelemetryService
            >>> service = TelemetryService()
            >>> service.ingest_metrics("run-1", [Metric(name="loss", value=1.0)])
            1
            >>> service.get_metric_names("run-1")
            ['loss']
        """
        if run_id not in self._metrics:
            return []

        return list({m["name"] for m in self._metrics[run_id]})

    def get_latest_metrics(self, run_id: str) -> dict[str, float]:
        """Get the latest value for each metric.

        Args:
            run_id: Run ID.

        Returns:
            Dict of metric name to latest value.

        Example:
            >>> from distensor.cloud.services.telemetry import Metric, TelemetryService
            >>> service = TelemetryService()
            >>> service.ingest_metrics("run-1", [Metric(name="loss", value=1.0, timestamp=1.0)])
            1
            >>> service.get_latest_metrics("run-1")["loss"]
            1.0
        """
        if run_id not in self._metrics:
            return {}

        latest: dict[str, tuple[float, float]] = {}  # name -> (timestamp, value)

        for m in self._metrics[run_id]:
            name = m["name"]
            if name not in latest or m["timestamp"] > latest[name][0]:
                latest[name] = (m["timestamp"], m["value"])

        return {name: val for name, (_, val) in latest.items()}

    def delete_run_data(self, run_id: str) -> bool:
        """Delete all telemetry data for a run.

        Args:
            run_id: Run ID.

        Returns:
            True if data existed.

        Example:
            >>> from distensor.cloud.services.telemetry import TelemetryService
            >>> service = TelemetryService()
            >>> service.delete_run_data("run-1")
            False
        """
        had_data = run_id in self._metrics or run_id in self._logs

        self._metrics.pop(run_id, None)
        self._logs.pop(run_id, None)

        return had_data

    def get_storage_stats(self) -> dict[str, Any]:
        """Get storage statistics.

        Returns:
            Storage statistics dict.

        Example:
            >>> from distensor.cloud.services.telemetry import TelemetryService
            >>> service = TelemetryService()
            >>> stats = service.get_storage_stats()
            >>> "total_metrics" in stats
            True
        """
        return {
            "total_runs_with_metrics": len(self._metrics),
            "total_runs_with_logs": len(self._logs),
            "total_metrics": sum(len(m) for m in self._metrics.values()),
            "total_logs": sum(len(v) for v in self._logs.values()),
        }
