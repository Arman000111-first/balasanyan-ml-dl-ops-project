from pathlib import Path
import csv
import random

random.seed(42)
path = Path("data/demo.csv")
path.parent.mkdir(exist_ok=True)
with path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "amount", "category", "target"])
    for i in range(200):
        amount = random.uniform(0, 100)
        category = random.choice(["a", "b", "c"])
        target = int(amount + (15 if category == "b" else 0) > 55)
        writer.writerow([i, round(amount, 2), category, target])
print(path)
