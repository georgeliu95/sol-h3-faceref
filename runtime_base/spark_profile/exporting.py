"""Exclusive, unit-explicit serialization of closed observation records."""

import json
from pathlib import Path

from spark_profile.recording import SpanRecord


def write_records(destination: Path, records: tuple[SpanRecord, ...]) -> None:
    """Write one immutable sample; never replace evidence from an earlier run."""
    payload = {
        "schema": "h3-spark-spans/v1",
        "clock": "perf_counter_ns",
        "gpu_unit": "ms",
        "ranges": [
            {
                "span_id": record.span_id,
                "parent_id": record.parent_id,
                "label": record.label,
                "start_ns": record.start_ns,
                "end_ns": record.end_ns,
                "failed": record.failed,
                "gpu_ms": record.gpu_ms,
            }
            for record in records
        ],
    }
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        _ = handle.write("\n")
