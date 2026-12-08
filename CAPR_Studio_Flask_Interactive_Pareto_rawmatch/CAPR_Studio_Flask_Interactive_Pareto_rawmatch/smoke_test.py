from copy import deepcopy
import pandas as pd
from src.case_configs import CASE_CONFIGS, OUTPUT_DIR
from src.core import build_analysis, export_tables, ensure_dir
from src.plotting import generate_all_figures

for case_id in ["case1", "case2", "case3"]:
    cfg = deepcopy(CASE_CONFIGS[case_id])
    print(f"Running smoke test: {case_id}")
    df = pd.read_csv(cfg["data_path"])
    result = build_analysis(df, cfg)
    out = ensure_dir(OUTPUT_DIR / f"smoke_{case_id}")
    export_tables(result, out)
    generate_all_figures(result, cfg, out)
    print(result["summary"])
print("Smoke test finished.")
