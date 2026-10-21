#!/bin/sh
# Start script of the container (see the Dockerfile).
#
# 1. If DEMO_SEED_REGISTRY=true and there is no registry yet, fill it from the CUAD
#    gold labels, so that a public demo has contracts to query. Seeded records are
#    marked "cuad-gold-seed" in the audit log: they are never mistaken for real reviews.
#    Note: the container disk is not persistent, so a fresh container (new revision,
#    restart, scale from zero) starts again from this seed.
# 2. Start the Streamlit app on 0.0.0.0:8501 (the port of the Container Apps ingress).

# Stop at the first failing command.
set -e

cd /app

REGISTRY_FILE="${DATA_DIR:-/app/data}/registry.sqlite"

if [ "${DEMO_SEED_REGISTRY:-false}" = "true" ] && [ ! -f "$REGISTRY_FILE" ]; then
    echo "Seeding the demo registry $REGISTRY_FILE from the CUAD gold labels..."
    python scripts/seed_registry.py
fi

# `exec` replaces this shell by Streamlit, so Streamlit receives the stop signal
# (SIGTERM) directly when the platform stops the container, and shuts down cleanly.
exec streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0
