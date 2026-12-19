# Phishing URL Classifier

A machine learning project that predicts whether a URL is phishing or legitimate, using only the text of the URL (no website visits).

I compared two approaches: hand-made URL features with classic models, and a character n-gram model that learns patterns directly from the URL text. The n-gram model was far better.

## Results

**Data:** Kaggle *Phishing Site URLs*. 507,195 unique URLs after removing duplicates, 22.5% phishing. 80/20 stratified train/test split (101,439 test URLs).

| Model | Accuracy | Phishing precision | Phishing recall | Phishing F1 |
|---|---|---|---|---|
| Logistic Regression (19 hand-made features) | 0.78 | 0.51 | 0.58 | 0.54 |
| Random Forest (19 hand-made features) | 0.90 | 0.82 | 0.75 | 0.78 |
| **Character n-gram (3-5) TF-IDF + Logistic Regression** | **~0.97** | **~0.92** | **~0.95** | **~0.94** |

**Confusion matrix (Random Forest, test set):** 74,729 legitimate URLs correct, 3,840 wrongly flagged as phishing, 17,031 phishing URLs caught, 5,829 missed.
**Confusion matrix (n-gram model):** 76,746 legitimate URLs correct, 1,833 wrongly flagged as phishing, 21,734 phishing URLs caught, 1,126 missed.

**Most important hand-made features (Random Forest):** host entropy, path length, URL length, number of suspicious words (login, verify, ...), digit count.

**Takeaway:** the hand-made features missed about 1 in 4 phishing URLs. Letting the model read short character patterns in the URL cut the misses to about 1 in 20. It also stopped flagging clearly safe sites such as wikipedia.org.

## How it works
1. **Hand-made features** (`src/features.py`): turns a URL into 19 numbers: length, dots, hyphens, digit ratio, `@` symbol, IP-address host, HTTPS, subdomain count, suspicious words, host entropy, and more. Malformed URLs are handled without crashing.
2. **Character n-grams** (notebook): TF-IDF over 3-5 character sequences of the URL, fed to Logistic Regression.
3. **Training and comparison**: Logistic Regression baseline and Random Forest on the hand-made features, then the n-gram model.
4. **Web demo** (`src/app.py`): a small Flask page where you paste a URL and get a phishing score, using the hand-made-feature model.

## Run it

**Notebook (recommended):** open `phishing_url_classifier.ipynb` in Google Colab, choose Runtime → Run all, and upload the dataset CSV when asked.

**Locally:**
```bash
pip install -r requirements.txt
python src/train.py --data data/urls.csv    # hand-made-feature models
python src/app.py                           # open http://127.0.0.1:5000
python -m pytest tests
```

The dataset needs a `url` column and a `label` column (phishing = 1/bad, legitimate = 0/good). `python src/make_demo_data.py` creates a tiny synthetic file to check the pipeline runs; its scores mean nothing.

## Limitations
- The dataset is relatively easy. Its good and bad URLs come from different sources, so part of the score may come from style differences between sources. Real-world performance on other phishing data will likely be lower.
- URL text alone can miss phishing on legitimate-looking domains and flag safe but unusual URLs.
- The web demo uses the weaker hand-made-feature model, not the n-gram model.
- A learning project, not a security product.

## Ideas for next steps
- Test on a second, independent dataset to measure how well the model generalises.
- Use the n-gram model in the web app.
- Add domain-age and WHOIS features.
- Try gradient boosting and cross-validation, and explain predictions with SHAP.
