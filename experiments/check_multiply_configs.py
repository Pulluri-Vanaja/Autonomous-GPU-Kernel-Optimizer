
import sqlite3

connection = sqlite3.connect(
    "experiments/experiment_results.db"
)

cursor = connection.cursor()

cursor.execute("""
    SELECT
        input_size,
        block_size,
        ROUND(AVG(execution_time_ms), 6) AS avg_time
    FROM experiments
    WHERE operation = 'elementwise_multiply'
      AND correctness = 1
    GROUP BY input_size, block_size
    ORDER BY input_size, avg_time
""")

results = cursor.fetchall()

print("\nSAVED MULTIPLICATION CONFIGURATIONS")
print("-" * 55)

for row in results:
    print(
        f"Input Size: {row[0]:8} | "
        f"Block Size: {row[1]:4} | "
        f"Average Time: {row[2]} ms"
    )

connection.close()
