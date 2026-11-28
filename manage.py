"""
Single-entry CLI launcher for KHOR GLOBAL workflows (Windows PowerShell, macOS, Linux).

Usage:
    python manage.py app        # Launch KHOR GLOBAL Streamlit web platform
    python manage.py etl        # Refresh live 5-city APIs & ECB FX rates
    python manage.py train      # Re-train all 8 global & city ML models + metrics.json
    python manage.py test       # Compile-check all Python modules + run pytest suite
    python manage.py notebook   # Execute main.ipynb top-to-bottom in-place
    python manage.py all        # Run full pipeline: etl -> train -> notebook -> test
"""

from __future__ import annotations
import argparse
import pathlib
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parent


def _run(cmd: list[str], label: str) -> None:
    print(f"\n==> [{label}] {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        sys.exit(res.returncode)


def cmd_app() -> None:
    _run([sys.executable, "-m", "streamlit", "run", "app.py"], "Launch Streamlit Platform")


def cmd_etl() -> None:
    _run([sys.executable, "-m", "data_connectors.global_etl"], "5-City Live ETL")


def cmd_train() -> None:
    _run([sys.executable, "train_models.py"], "Train 8 ML Pipelines")


def cmd_test() -> None:
    py_files = [
        str(p)
        for p in sorted(
            [
                ROOT / "app.py",
                ROOT / "analytics_core.py",
                ROOT / "data_validation.py",
                ROOT / "train_models.py",
                ROOT / "manage.py",
                ROOT / "data_connectors" / "global_etl.py",
                ROOT / "utils" / "i18n.py",
                ROOT / "utils" / "ui_helpers.py",
                *(ROOT / "core").glob("*.py"),
                *(ROOT / "app_pages").glob("*.py"),
            ]
        )
        if p.exists()
    ]
    _run([sys.executable, "-m", "py_compile", *py_files], "Static Syntax Check")
    _run([sys.executable, "-m", "pytest", "-v"], "Unit & Headless AppTest Suite")


def cmd_notebook() -> None:
    script = (
        "import nbformat; from nbclient import NotebookClient; "
        "nb = nbformat.read('main.ipynb', as_version=4); "
        "NotebookClient(nb, timeout=480, kernel_name='python3').execute(); "
        "nbformat.write(nb, 'main.ipynb'); "
        "print('Executed main.ipynb cleanly!')"
    )
    _run([sys.executable, "-c", script], "Execute main.ipynb End-to-End")


def main() -> None:
    parser = argparse.ArgumentParser(description="KHOR GLOBAL project task runner")
    parser.add_argument(
        "task",
        choices=["app", "etl", "train", "test", "notebook", "all"],
        help="Task to execute",
    )
    args = parser.parse_args()
    if args.task == "app":
        cmd_app()
    elif args.task == "etl":
        cmd_etl()
    elif args.task == "train":
        cmd_train()
    elif args.task == "test":
        cmd_test()
    elif args.task == "notebook":
        cmd_notebook()
    elif args.task == "all":
        cmd_etl()
        cmd_train()
        cmd_notebook()
        cmd_test()


if __name__ == "__main__":
    main()
