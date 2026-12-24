
from experiment_db import get_experiments

results = get_experiments()

print("\nSaved Experiment History")
print("-" * 75)

for row in results:

    operation, size, block, time_ms, correct = row

    print(
        f"Operation: {operation:12} | "
        f"Size: {size:>9} | "
        f"Block: {block:>4} | "
        f"Time: {time_ms:.6f} ms | "
        f"Correct: {correct}"
    )

print("\nTotal experiments:", len(results))
