"""Quick sanity check: is the local model the retrained 9-class version?

Run AFTER copying the retrained model from Google Drive over
models/improved_model_distilbert/.

    python scripts/check_model.py

Expected for the RETRAINED model:
    - label_encoder classes: 9  (NO 'Others')
    - config num_labels:      9
If you still see 10 classes / 'Others', the copy didn't take — re-copy.
"""
from pathlib import Path
import json
import joblib

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "improved_model_distilbert"

le = joblib.load(MODEL_DIR / "label_encoder.pkl")
classes = list(le.classes_)
cfg = json.load(open(MODEL_DIR / "config.json", encoding="utf-8"))
n_cfg = cfg.get("num_labels") or len(cfg.get("id2label", {}))

print(f"label_encoder classes ({len(classes)}): {classes}")
print(f"config num_labels: {n_cfg}")

ok = len(classes) == 9 and "Others" not in classes and n_cfg == 9
if ok:
    print("\n[OK] Retrained 9-class model detected. Proceed:")
    print("     python scripts/distilbert_infer.py && python scripts/hybrid_cascade.py")
else:
    print("\n[!] This still looks like the OLD 10-class model "
          "(has 'Others' / num_labels=10).")
    print("    Re-copy model.safetensors + label_encoder.pkl + config.json "
          "from Google Drive.")
