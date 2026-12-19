"""Generates a SMALL SYNTHETIC dataset to check the pipeline runs end to end.
Metrics on this data mean nothing. Train on a real dataset for real results."""
import random
import pandas as pd

random.seed(1)
good_hosts = ["google.com", "wikipedia.org", "github.com", "python.org", "bbc.co.uk", "amazon.com"]
paths = ["", "/about", "/docs/intro", "/news/today", "/products/item"]
words = ["login", "verify", "secure", "account", "update", "bank", "confirm"]
rows = []
for _ in range(400):
    rows.append((f"https://www.{random.choice(good_hosts)}{random.choice(paths)}", 0))
for _ in range(400):
    w1, w2 = random.sample(words, 2)
    host = random.choice([
        f"{w1}-{w2}-{random.randint(100,999)}.xyz",
        f"{random.randint(1,255)}.{random.randint(1,255)}.{random.randint(1,255)}.{random.randint(1,255)}",
        f"{w1}.{random.choice(good_hosts).split('.')[0]}.{w2}-site.top",
    ])
    rows.append((f"http://{host}/{w1}/{w2}.php?id={random.randint(1,99999)}&session={random.randint(1,99999)}", 1))
pd.DataFrame(rows, columns=["url", "label"]).sample(frac=1, random_state=1).to_csv("data/demo_urls.csv", index=False)
print("wrote data/demo_urls.csv")
