# Используйте run_training.py в корне репозитория:
#   python run_training.py --protocol loso
#
# Этот файл оставлен для совместимости.
import subprocess, sys
from pathlib import Path
root = str(Path(__file__).parent.parent)
sys.exit(subprocess.run([sys.executable, root + '/run_training.py'] + sys.argv[1:]).returncode)
