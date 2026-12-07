"""Performance summaries from prediction records; no model dependencies."""

import math
import statistics

PERFORMANCE_FIELDS = (
    "preprocessing_seconds", "generation_seconds", "total_seconds",
    "peak_gpu_allocated_bytes",
)


def performance_metrics(records):
    """Ignore absent measurements, including legacy CSVs; never treat them as zero.

    Standard deviation is population SD. P95 linearly interpolates sorted values
    at index 0.95 * (n - 1). Empty statistics are None; singleton SD is zero.
    """
    records = list(records)
    result = {}
    for field in PERFORMANCE_FIELDS:
        values = []
        for record in records:
            value = record.get(field)
            if value is None or value == "":
                continue
            value = float(value)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field} must be finite and nonnegative")
            values.append(value)
        values.sort()
        summary = dict.fromkeys(("mean", "median", "std", "min", "max", "p95"))
        if values:
            position = 0.95 * (len(values) - 1)
            lower = math.floor(position)
            p95 = values[lower] + (values[math.ceil(position)] - values[lower]) * (position - lower)
            summary.update(mean=statistics.mean(values), median=statistics.median(values),
                           std=statistics.pstdev(values), min=values[0], max=values[-1], p95=p95)
        result[field] = {
            "unit": "bytes" if field.endswith("_bytes") else "seconds",
            "count": len(values), "unavailable_count": len(records) - len(values), **summary,
        }
    return result
