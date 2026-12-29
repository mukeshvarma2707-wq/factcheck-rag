from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

_SERVICE_NAME = os.getenv("OTEL_SERVICE_NAME", "factcheck-gateway")
_OTLP_ENDPOINT = os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "")
_CONSOLE_EXPORT = os.getenv("OTEL_CONSOLE_EXPORT", "false").lower() == "true"

_tracer_initialized = False


def init_telemetry() -> None:
    """Initialize OpenTelemetry tracer provider once per process."""
    global _tracer_initialized
    if _tracer_initialized:
        return

    resource = Resource.create({"service.name": _SERVICE_NAME})
    provider = TracerProvider(resource=resource)

    if _OTLP_ENDPOINT:
        exporter = OTLPSpanExporter(endpoint=_OTLP_ENDPOINT)
        provider.add_span_processor(BatchSpanProcessor(exporter))
    elif _CONSOLE_EXPORT:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(provider)
    _tracer_initialized = True


def get_tracer() -> trace.Tracer:
    return trace.get_tracer(_SERVICE_NAME)


@contextmanager
def start_verify_span(
    *,
    request_id: str,
    use_nli: bool,
    check_math: bool,
    allow_derived_numbers: bool,
    source_count: int,
) -> Iterator[trace.Span]:
    """Start an OTel span for a single /v1/verify invocation."""
    tracer = get_tracer()
    with tracer.start_as_current_span("factcheck.verify") as span:
        span.set_attribute("gen_ai.operation.name", "verify")
        span.set_attribute("factcheck.request_id", request_id)
        span.set_attribute("factcheck.use_nli", use_nli)
        span.set_attribute("factcheck.check_math", check_math)
        span.set_attribute("factcheck.allow_derived_numbers", allow_derived_numbers)
        span.set_attribute("factcheck.source_count", source_count)
        yield span


def record_verdict_on_span(
    span: trace.Span,
    *,
    action: str,
    passed: bool,
    score: float,
    issue_count: int,
    latency_ms: float,
    violation_types: list[str],
) -> None:
    """Attach structured factcheck.* verdict attributes to the active span."""
    span.set_attribute("factcheck.action", action)
    span.set_attribute("factcheck.passed", passed)
    span.set_attribute("factcheck.score", round(score, 4))
    span.set_attribute("factcheck.issue_count", issue_count)
    span.set_attribute("factcheck.latency_ms", round(latency_ms, 3))
    if violation_types:
        span.set_attribute("factcheck.violation_types", ",".join(sorted(set(violation_types))))