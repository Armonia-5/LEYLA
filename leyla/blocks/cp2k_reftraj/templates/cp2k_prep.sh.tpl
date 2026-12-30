#!/bin/bash
{{SBATCH_HEADERS}}

{{MODULE_LOADS}}
{{ENV_ACTIVATE_LINE}}

echo "Starting deferred cp2k_prep chunk splitting..."
{{PYTHON_BIN}} -m leyla.blocks.cp2k_reftraj.prep_worker --config "{{CONFIG_FILE}}" --root "{{ROOT_DIR}}" --work-dir "{{WORK_DIR}}" --traj "{{TRAJ_SRC}}"
echo "cp2k_prep completed."
