"""Replay the example in Section 3.5 from the saved 18% stopping rules."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax

from waiting_value import features

RESULTS = Path(__file__).resolve().parent / "results"
CAT_KEY = 5885911252336640


def replay(folder, name, archive):
    root = RESULTS / folder
    config = json.loads((root / (name + "_policy.json")).read_text(encoding="utf8"))
    policy = config["selections"]["18"]
    model_file = root / (name + "_models.joblib")
    with model_file.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == config["model_sha256"]
    gain, delay = joblib.load(model_file)["18"]
    with np.load(root / archive) as data:
        i, = np.flatnonzero(data["final_test_key"] == CAT_KEY)
        case = {k: data[k][i:i+1] for k in data.files if k.startswith("final_test_")}
    n = min(8, int(case["final_test_length"][0]))
    x = features(case, "final_test")[0, :n-1]
    p = softmax(case["final_test_logits"][0, :n].astype(float), axis=-1)
    benefit = gain.predict(x) / np.clip(delay.predict(x), 1, 7)
    c, b = (policy["waiting_value"][key] for key in ("cost", "band"))
    q = p.max(axis=1)
    gamma = policy["uniform"]
    stop = benefit <= c + np.where(q[:-1] < gamma, -b, b)
    t = int(np.flatnonzero(np.r_[stop, True])[0]) + 1
    assert p[2].argmax() == case["final_test_y"][0]
    print(f"{folder}  stroke 3  q={q[2]:.4f}  threshold={gamma:.2f}  "
          f"gain={benefit[2]:.4f}  band=({c-b:.4f}, {c+b:.4f}]  first answer={t}")


if __name__ == "__main__":
    replay("scale_wide-101", "scale_study", "scale_predictions.npz")
    replay("qwen_2b-101", "qwen_study", "qwen_predictions_complete.npz")

