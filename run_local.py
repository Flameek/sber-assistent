"""Start the knowledge workspace on the local interface."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true', help='Показать учебные профили')
    parser.add_argument('--port', type=int, default=8501)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    env = os.environ.copy()
    if args.demo:
        env.update(KB_DEMO_MODE='true')
        env.setdefault('KB_DB', str(root / '.local' / 'demo-handbook.sqlite'))
    raise SystemExit(subprocess.call([
        sys.executable, '-m', 'uvicorn', 'app:app', '--host', '127.0.0.1', '--port', str(args.port),
    ], cwd=root, env=env))
