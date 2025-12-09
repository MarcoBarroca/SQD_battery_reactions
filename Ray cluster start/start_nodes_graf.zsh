#!/usr/bin/env zsh
set -euo pipefail

# -------------------------------------------------------------------------
# 1. CONFIGURATION
# -------------------------------------------------------------------------
NUM_CPUS=32
RAY_PORT=20022
DASHBOARD_PORT=8265
METRICS_EXPORT_PORT=8945
CONDA_ENV="qiskit_1.2"
GRAFANA_PORT=3000
PROMETHEUS_PORT=9090

host_prefix=""
host_suffix=""
head_node=1
head_host="${host_prefix}${head_node}${host_suffix}"
HEAD_NODE_IP="${host_prefix}${head_node}${host_suffix}"

# -------------------------------------------------------------------------
# 2. ENVIRONMENT VARIABLES FOR OBSERVABILITY & GRAFANA
# -------------------------------------------------------------------------
export RAY_GCS_SERVICE_ENABLED=1
export RAY_DASHBOARD_PORT="$DASHBOARD_PORT"
export RAY_METRICS_EXPORT_PORT="$METRICS_EXPORT_PORT"

export RAY_GRAFANA_HOST="http://:${GRAFANA_PORT}"
export RAY_PROMETHEUS_HOST="http://${HEAD_NODE_IP}:${PROMETHEUS_PORT}"
export RAY_PROMETHEUS_NAME="prometheus"
export RAY_GRAFANA_IFRAME_HOST="http://:${GRAFANA_PORT}"

# -------------------------------------------------------------------------
# 3. CREATE A FILE WITH THESE ENV VARS FOR LOCAL SOURCING IF NEEDED
# -------------------------------------------------------------------------
ENV_FILE_PATH="$HOME/ray_env.sh"
cat <<EOF > "$ENV_FILE_PATH"
#!/usr/bin/env bash
# This file sets environment variables for Ray observability and embedding Grafana dashboards.

export RAY_GCS_SERVICE_ENABLED=1
export RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT}
export RAY_METRICS_EXPORT_PORT=${RAY_METRICS_EXPORT_PORT}

export RAY_GRAFANA_HOST="${RAY_GRAFANA_HOST}"
export RAY_PROMETHEUS_HOST="${RAY_PROMETHEUS_HOST}"
export RAY_PROMETHEUS_NAME="${RAY_PROMETHEUS_NAME}"
export RAY_GRAFANA_IFRAME_HOST="${RAY_GRAFANA_IFRAME_HOST}"
export RAY_ADDRESS="${HEAD_NODE_IP}:${RAY_PORT}"

echo "Sourced environment for Ray + Grafana integration."
EOF

chmod +x "$ENV_FILE_PATH"

# -------------------------------------------------------------------------
# 4. REMOTE FUNCTION TO RUN CONDA & ENVVARS
# -------------------------------------------------------------------------
run_remote_with_conda() {
    local remote_host=$1
    local cmd=$2
    # We inject all environment variables plus the conda env. 
    # Using env, we pass them along to the remote shell:
    ssh "$remote_host" "
        source ~/miniforge3/etc/profile.d/conda.sh && \
        conda activate ${CONDA_ENV} && \
        $cmd
    "
}

# -------------------------------------------------------------------------
# 5. START HEAD NODE
# -------------------------------------------------------------------------
echo "Starting head node on ${head_host}..."
run_remote_with_conda "$head_host" "ray stop --force || true"

run_remote_with_conda "$head_host" "env \
  RAY_GCS_SERVICE_ENABLED=${RAY_GCS_SERVICE_ENABLED} \
  RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT} \
  RAY_METRICS_EXPORT_PORT=${RAY_METRICS_EXPORT_PORT} \
  RAY_GRAFANA_HOST='${RAY_GRAFANA_HOST}' \
  RAY_PROMETHEUS_HOST='${RAY_PROMETHEUS_HOST}' \
  RAY_PROMETHEUS_NAME='${RAY_PROMETHEUS_NAME}' \
  RAY_GRAFANA_IFRAME_HOST='${RAY_GRAFANA_IFRAME_HOST}' \
  ray start --head \
    --port=${RAY_PORT} \
    --dashboard-host=0.0.0.0 \
    --dashboard-port=${RAY_DASHBOARD_PORT} \
    --metrics-export-port=${RAY_METRICS_EXPORT_PORT} \
    --num-cpus=${NUM_CPUS} \
    --temp-dir='/disk1/mabarroca/tmp/ray' \
"

# Give the head node a little time to come up
sleep 5

# -------------------------------------------------------------------------
# 6. START WORKER NODES
# -------------------------------------------------------------------------
for i in {4,5}; do
    worker_host="${host_prefix}${i}${host_suffix}"
    echo "Starting worker node on ${worker_host}..."
    run_remote_with_conda "$worker_host" "ray stop --force || true"

    run_remote_with_conda "$worker_host" "env \
      RAY_GCS_SERVICE_ENABLED=${RAY_GCS_SERVICE_ENABLED} \
      RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT} \
      RAY_METRICS_EXPORT_PORT=${RAY_METRICS_EXPORT_PORT} \
      RAY_GRAFANA_HOST='${RAY_GRAFANA_HOST}' \
      RAY_PROMETHEUS_HOST='${RAY_PROMETHEUS_HOST}' \
      RAY_PROMETHEUS_NAME='${RAY_PROMETHEUS_NAME}' \
      RAY_GRAFANA_IFRAME_HOST='${RAY_GRAFANA_IFRAME_HOST}' \
      ray start \
        --address='${head_host}:${RAY_PORT}' \
        --metrics-export-port=${RAY_METRICS_EXPORT_PORT} \
        --num-cpus=${NUM_CPUS}
    "
done

echo "Ray cluster setup complete with observability environment variables set."
echo "If you want to source these environment variables locally, run:"
echo "  source ${ENV_FILE_PATH}"
