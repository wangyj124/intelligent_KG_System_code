#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /home/sjtu26/miniconda3/etc/profile.d/conda.sh
conda activate sjtu26
exec python -B -u "$SCRIPT_DIR/batch_upload_md_external.py" "$@"
