#!/bin/bash
{{SBATCH_HEADERS}}

{{MODULE_LOADS}}
{{ENV_ACTIVATE_LINE}}

echo "Starting colvar_fill enrichment..."
{{PYTHON_BIN}} -m leyla.blocks.colvar_fill.worker --config "{{CONFIG_FILE}}" --root "{{ROOT_DIR}}" --work-dir "{{WORK_DIR}}"
echo "colvar_fill finished."
