
def test_normalized_scoring_logic():

    # Controlled benchmark timings (milliseconds)
    configurations = {
        70000: {
            128: 0.014,
            256: 0.013,
            512: 0.012,
            1024: 0.011
        },

        90000: {
            128: 0.018,
            256: 0.016,
            512: 0.010,
            1024: 0.015
        }
    }

    block_scores = {}

    # Calculate normalized scores
    for size, timings in configurations.items():

        best_time = min(timings.values())

        for block_size, execution_time in timings.items():

            normalized_score = execution_time / best_time

            if block_size not in block_scores:
                block_scores[block_size] = []

            block_scores[block_size].append(normalized_score)

    # Calculate average normalized scores
    average_scores = {
        block: sum(scores) / len(scores)
        for block, scores in block_scores.items()
    }

    best_block = min(
        average_scores,
        key=average_scores.get
    )

    assert best_block == 512
