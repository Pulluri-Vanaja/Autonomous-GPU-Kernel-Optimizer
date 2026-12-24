
import sqlite3
from pathlib import Path
from datetime import datetime


# Database location
ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "experiments" / "experiment_results.db"


def create_database():

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS experiments (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            operation TEXT NOT NULL,

            input_size INTEGER NOT NULL,

            block_size INTEGER NOT NULL,

            execution_time_ms REAL NOT NULL,

            correctness BOOLEAN NOT NULL,

            gpu_name TEXT NOT NULL,

            created_at TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


def save_experiment(
    operation,
    input_size,
    block_size,
    execution_time_ms,
    correctness,
    gpu_name
):

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO experiments (
            operation,
            input_size,
            block_size,
            execution_time_ms,
            correctness,
            gpu_name,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        operation,
        input_size,
        block_size,
        execution_time_ms,
        correctness,
        gpu_name,
        datetime.now().isoformat()
    ))

    connection.commit()
    connection.close()


def get_experiments():

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        SELECT operation, input_size, block_size,
               execution_time_ms, correctness
        FROM experiments
        ORDER BY id DESC
    """)

    results = cursor.fetchall()

    connection.close()

    return results


def get_best_configuration(operation, input_size, gpu_name):

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            block_size,
            AVG(execution_time_ms) AS average_time
        FROM experiments
        WHERE operation = ?
          AND input_size = ?
          AND gpu_name = ?
          AND correctness = 1
        GROUP BY block_size
        ORDER BY average_time ASC
        LIMIT 1
    """, (operation, input_size, gpu_name))

    result = cursor.fetchone()

    connection.close()

    return result

    



def get_nearest_configuration(
    operation,
    input_size,
    gpu_name,
    max_relative_difference=0.25
):
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            input_size,
            block_size,
            AVG(execution_time_ms) AS average_time
        FROM experiments
        WHERE operation = ?
          AND gpu_name = ?
          AND correctness = 1
        GROUP BY input_size, block_size
    """, (operation, gpu_name))

    results = cursor.fetchall()
    connection.close()

    if not results:
        return None

    # Group configurations by input size
    configurations = {}

    for size, block_size, average_time in results:

        if size not in configurations:
            configurations[size] = {}

        configurations[size][block_size] = average_time

    # Find all suitable nearby input sizes
    suitable_sizes = []

    for size in configurations:

        relative_difference = (
            abs(size - input_size) / max(input_size, 1)
        )

        if relative_difference <= max_relative_difference:
            suitable_sizes.append(size)

    if not suitable_sizes:
        return None

    # Calculate normalized performance scores
    block_scores = {}

    for size in suitable_sizes:

        timings = configurations[size]

        best_time = min(timings.values())

        for block_size, execution_time in timings.items():

            normalized_score = execution_time / best_time

            if block_size not in block_scores:
                block_scores[block_size] = []

            block_scores[block_size].append(normalized_score)

    # Average normalized score for each block
    average_scores = {
        block: sum(scores) / len(scores)
        for block, scores in block_scores.items()
    }

    # Select block with lowest average normalized score
    best_block = min(
        average_scores,
        key=average_scores.get
    )

    # Find closest suitable saved input size
    nearest_size = min(
        suitable_sizes,
        key=lambda size: abs(size - input_size)
    )

    normalized_score = average_scores[best_block]

    return nearest_size, best_block, normalized_score
    



if __name__ == "__main__":

    create_database()

    print("Experiment database created successfully!")
    print("Database location:", DB_PATH)
