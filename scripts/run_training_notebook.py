"""Execute the training notebook and keep its rendered output for DVC."""
from pathlib import Path

import papermill
import yaml

if __name__ == "__main__":
    output = Path("experiments/out/train_uncertainty.ipynb")
    output.parent.mkdir(parents=True, exist_ok=True)
    parameters = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
    papermill.execute_notebook(
        "notebooks/train_uncertainty.ipynb", str(output), parameters=parameters, kernel_name="plant-expert"
    )
