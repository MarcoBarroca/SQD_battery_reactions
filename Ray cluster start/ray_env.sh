#!/usr/bin/env bash
# This file sets environment variables for Ray observability and embedding Grafana dashboards.

export RAY_GCS_SERVICE_ENABLED=1
export RAY_DASHBOARD_PORT=8265
export RAY_METRICS_EXPORT_PORT=8945

export RAY_GRAFANA_HOST=":3000"
export RAY_PROMETHEUS_HOST=":9090"
export RAY_PROMETHEUS_NAME="prometheus"
export RAY_GRAFANA_IFRAME_HOST=":3000"
export RAY_ADDRESS=":20022"

echo "Sourced environment for Ray + Grafana integration."
