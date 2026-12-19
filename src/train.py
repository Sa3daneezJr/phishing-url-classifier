"""Train a phishing-URL classifier.

Usage:  python src/train.py --data data/urls.csv
CSV needs a URL column and a label column. Accepted names:
  url / URL ; label / Label / status / result
Labels: 1/phishing/bad = phishing, 0/legitimate/good/benign = legitimate.
"""
import argparse
import os
import sys

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from features import FEATURE_NAMES, extract_features  # noqa: E402

PHISH = {"1", "phishing", "bad", "malicious", "phish"}


def load(path):
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    url_col = cols.get("url")
    label_col = next((cols[k] for k in ("label", "status", "result") if k in cols), None)
    if not url_col or not label_col:
        sys.exit(f"Need a url column and a label column. Found: {list(df.columns)}")
    y = df[label_col].astype(str).str.lower().str.strip().isin(PHISH).astype(int)
    return df[url_col].astype(str), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="models/model.joblib")
    ap.add_argument("--sample", type=int, default=0, help="use only N rows (fast tests)")
    args = ap.parse_args()

    urls, y = load(args.data)
    if args.sample:
        idx = urls.sample(min(args.sample, len(urls)), random_state=42).index
        urls, y = urls[idx], y[idx]
    urls, y = urls.drop_duplicates(), y[urls.drop_duplicates().index]
    print(f"{len(urls)} unique URLs | phishing share: {y.mean():.1%}")

    X = pd.DataFrame([extract_features(u) for u in urls], columns=FEATURE_NAMES)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    models = {
        "LogisticRegression (baseline)": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                               n_jobs=-1, random_state=42),
    }
    best, best_f1 = None, -1
    from sklearn.metrics import f1_score
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        pred = m.predict(X_te)
        f1 = f1_score(y_te, pred)
        print(f"\n=== {name} ===  F1={f1:.3f}")
        print(classification_report(y_te, pred, target_names=["legitimate", "phishing"]))
        print("Confusion matrix:\n", confusion_matrix(y_te, pred))
        if f1 > best_f1:
            best, best_f1, best_name = m, f1, name

    if hasattr(best, "feature_importances_"):
        imp = sorted(zip(FEATURE_NAMES, best.feature_importances_), key=lambda t: -t[1])[:8]
        print("\nTop features:", ", ".join(f"{n} ({v:.2f})" for n, v in imp))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump({"model": best, "features": FEATURE_NAMES}, args.out)
    print(f"\nSaved {best_name} to {args.out}")


if __name__ == "__main__":
    main()
