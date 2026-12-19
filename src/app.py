"""Small Flask web UI: paste a URL, get a phishing probability."""
import os
import sys

import joblib
import pandas as pd
from flask import Flask, render_template_string, request

sys.path.insert(0, os.path.dirname(__file__))
from features import FEATURE_NAMES, extract_features  # noqa: E402

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "model.joblib")
app = Flask(__name__)
bundle = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

PAGE = """
<!doctype html><title>Phishing URL Checker</title>
<style>
 body{font-family:system-ui;max-width:640px;margin:60px auto;padding:0 16px}
 input{width:100%;padding:12px;font-size:16px;box-sizing:border-box}
 button{margin-top:10px;padding:10px 20px;font-size:16px;cursor:pointer}
 .box{margin-top:24px;padding:16px;border-radius:8px}
 .bad{background:#fde8e8;color:#9b1c1c}.good{background:#e6f4ea;color:#1e6b34}
 small{color:#666}
</style>
<h2>Phishing URL Checker</h2>
<form method="post"><input name="url" placeholder="https://example.com/login" value="{{url}}" required>
<button>Check</button></form>
{% if error %}<div class="box bad">{{error}}</div>{% endif %}
{% if prob is not none %}
<div class="box {{'bad' if prob>=0.5 else 'good'}}">
<b>{{'Likely phishing' if prob>=0.5 else 'Likely legitimate'}}</b> ({{'%.0f'%(prob*100)}}% phishing score)
</div>{% endif %}
<p><small>This is a learning project based on URL text patterns only. It can be wrong. Do not rely on it for real security decisions.</small></p>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    url, prob, error = "", None, None
    if request.method == "POST":
        url = request.form.get("url", "").strip()[:2000]
        if bundle is None:
            error = "No trained model found. Run: python src/train.py --data data/urls.csv"
        else:
            X = pd.DataFrame([extract_features(url)], columns=FEATURE_NAMES)
            prob = float(bundle["model"].predict_proba(X)[0][1])
    return render_template_string(PAGE, url=url, prob=prob, error=error)


if __name__ == "__main__":
    app.run(debug=False)
