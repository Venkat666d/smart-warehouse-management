import json
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "review_1_training.ipynb"
nb = json.loads(path.read_text(encoding="utf-8"))
nb["cells"].extend([
    {"cell_type": "markdown", "metadata": {}, "source": ["## Save training evidence to Google Drive\n", "\n", "Colab local storage disappears when the runtime is reset. This copies the run folder, including weights, `results.csv`, count metrics, and plots, back to Drive."]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "if IN_COLAB:\n",
        "    drive_run = DRIVE_PROJECT / 'runs' / 'detect' / 'outputs' / 'yolo' / RUN_DIR.name\n",
        "    drive_run.parent.mkdir(parents=True, exist_ok=True)\n",
        "    if drive_run.exists(): shutil.rmtree(drive_run)\n",
        "    shutil.copytree(RUN_DIR, drive_run)\n",
        "    print('Saved review artifacts to:', drive_run)\n",
        "else:\n",
        "    print('Review artifacts are in:', RUN_DIR)"
    ]}
])
path.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(path)
