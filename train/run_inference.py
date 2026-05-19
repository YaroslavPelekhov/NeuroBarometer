# Используйте run_inference.py в корне репозитория:
#   python run_inference.py --model models/deap_loso.pt --epochs data/epochs/...
#
# Этот файл оставлен для совместимости.
import subprocess, sys
from pathlib import Path
root = str(Path(__file__).parent.parent)
sys.exit(subprocess.run([sys.executable, root + '/run_inference.py'] + sys.argv[1:]).returncode)
