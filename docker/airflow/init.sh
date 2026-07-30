#!/bin/sh
set -eu

password_file=${AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_PASSWORDS_FILE:?}
admin_username=${AIRFLOW_ADMIN_USERNAME:?}
admin_password=${AIRFLOW_ADMIN_PASSWORD:?}

python - "${password_file}" "${admin_username}" "${admin_password}" <<'PY'
import json
import os
import sys
from pathlib import Path

path = Path(sys.argv[1])
path.parent.mkdir(parents=True, exist_ok=True)
temporary_path = path.with_suffix(".tmp")
temporary_path.write_text(json.dumps({sys.argv[2]: sys.argv[3]}) + "\n", encoding="utf-8")
os.chmod(temporary_path, 0o600)
temporary_path.replace(path)
PY

exec airflow db migrate
