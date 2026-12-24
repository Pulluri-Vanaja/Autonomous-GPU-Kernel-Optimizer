# Autonomous GPU Kernel Optimizer

An adaptive GPU kernel optimization system built using **Python, NVIDIA CUDA, PyTorch, and Triton**. The project benchmarks different GPU kernel configurations, identifies efficient block sizes, stores experiment results in SQLite, and reuses previously learned configurations for future workloads.

## 1. Project Overview

GPU kernel performance depends on several factors, including input size and execution configuration.

A block size that performs well for one input may not be optimal for another.

This project addresses that challenge by implementing a benchmark-driven configuration selection system for two GPU operations:

- Vector Addition
- Element-wise Multiplication

The optimizer evaluates multiple block sizes, records their execution times, and uses historical experiment results to select configurations.

## 2. Key Features

- Custom GPU kernels implemented using Triton.
- Automatic block-size tuning.
- Benchmarking of multiple block-size configurations.
- Exact configuration lookup from previous experiments.
- Nearest-configuration selection for previously unseen input sizes.
- Normalized performance scoring for configuration selection.
- SQLite-based experiment tracking.
- Input validation and support for multiple data types in element-wise multiplication.
- Automated testing using Pytest.

## 3. System Architecture

The project follows a modular architecture.

```text
                 User Input
                     |
                     v
             GPU Operation
                     |
             +-------+-------+
             |               |
             v               v
         Vector Add     Multiplication
             |               |
             +-------+-------+
                     |
                     v
             Configuration Lookup
                     |
              +------+------+
              |             |
              v             v
         Exact Match    Nearest Match
              |             |
              +------+------+
                     |
              If unavailable
                     |
                     v
             Automatic Tuning
                     |
                     v
          Benchmark Block Sizes
                     |
                     v
              Select Best
                     |
                     v
             Execute GPU Kernel
                     |
                     v
          Save Results in SQLite
```

## 4. Project Structure

```text
Autonomous_GPU_Kernel_Optimizer/
│
├── src/
│   ├── vector_add.py
│   └── elementwise_multiply.py
│
├── benchmarks/
│   └── benchmark_vector_add.py
│
├── experiments/
│   ├── benchmark_multiply.py
│   ├── block_size_experiment.py
│   ├── check_multiply_configs.py
│   ├── compare_multiply_blocks.py
│   ├── evaluate_multiply_nearest.py
│   ├── evaluate_multiply_optimizer.py
│   ├── experiment_db.py
│   ├── experiment_results.db
│   └── view_experiments.py
│
├── tests/
│   ├── test_multiply_dtypes.py
│   ├── test_multiply_edge_cases.py
│   ├── test_multiply_large_input.py
│   ├── test_multiply_nearest_configuration.py
│   ├── test_multiply_new_configuration.py
│   ├── test_multiply_reuse.py
│   ├── test_nearest_configuration.py
│   ├── test_nearest_scoring.py
│   ├── test_new_configuration.py
│   ├── test_normalized_scoring_logic.py
│   └── test_vector_add.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 5. How It Works

### Step 1: GPU Kernel Execution

Triton JIT kernels perform element-wise GPU operations.

Two operations are implemented:

- Vector Addition: C = A + B
- Element-wise Multiplication: C = A × B

### Step 2: Block Size Tuning

The optimizer evaluates four block sizes:

- 128
- 256
- 512
- 1024

Each configuration is benchmarked, and execution time is measured.

The fastest measured configuration is selected.

### Step 3: Configuration Storage

Experiment results are stored in an SQLite database.

Each experiment records:

- Operation name
- Input size
- Block size
- Execution time
- Correctness status
- GPU information
- Experiment timestamp

### Step 4: Configuration Reuse

When a new operation is requested, the optimizer follows this selection strategy:

1. Search for an exact configuration matching the operation, input size, and GPU.
2. If unavailable, search for a suitable nearest configuration using normalized performance scoring.
3. If no suitable saved configuration exists, perform automatic block-size tuning.
4. Execute the operation using the selected configuration.

This reduces the need to repeat benchmarking when a suitable configuration is already available.

## 6. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Tensor operations and GPU management |
| Triton | Custom GPU kernel development |
| NVIDIA CUDA | GPU execution |
| SQLite | Experiment storage |
| NumPy | Numerical operations |
| Pytest | Automated testing |

## 7. Installation

### Prerequisites

- NVIDIA GPU with CUDA support
- Compatible NVIDIA driver
- Python
- Windows or another supported environment

### Step 1: Clone the repository

```powershell
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Autonomous_GPU_Kernel_Optimizer
```

### Step 2: Create a virtual environment

```powershell
python -m venv gpu_env
```

### Step 3: Activate the environment

```powershell
.\gpu_env\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```powershell
python -m pip install -r requirements.txt
```

Note: The installed PyTorch CUDA wheel and Triton Windows package require a compatible environment. Refer to their official installation documentation if your GPU or operating system differs.

## 8. Running the Project

### Run Vector Addition

```powershell
python src/vector_add.py
```

### Run Element-wise Multiplication

```powershell
python src/elementwise_multiply.py
```

### Run Vector Addition Benchmark

```powershell
python benchmarks/benchmark_vector_add.py
```

### Run Multiplication Benchmark

```powershell
python experiments/benchmark_multiply.py
```

### View Experiment History

```powershell
python experiments/view_experiments.py
```

### Check Saved Multiplication Configurations

```powershell
python experiments/check_multiply_configs.py
```

## 9. Testing

The project uses Pytest to validate GPU operations and optimizer behavior.

Run the complete test suite:

```powershell
python -m pytest tests/ -v
```

**Latest recorded test result:**

- Total tests: 29
- Passed: 29
- Failed: 0

Tests cover data types, edge cases, large inputs, configuration selection, configuration reuse, normalized scoring, and vector addition.

## 10. Development Environment

The project was developed and tested using:

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 2050 |
| Python | 3.13.5 |
| PyTorch | 2.14.1+cu132 |
| Triton | 3.8.0 |
| CUDA availability | True |
| Operating System | Windows |

## 11. Current Limitations

- The implementation currently supports vector addition and element-wise multiplication.
- The optimizer selects configurations from a predefined set of block sizes.
- Nearest-configuration reuse relies on historical benchmark results and may not always select the fastest configuration for a new input.
- Performance can vary depending on GPU hardware, workload size, and system conditions.
- The project currently provides a Python-based interface; a graphical user interface is not yet implemented.
- Benchmark results should be evaluated on the target hardware before making performance claims.

## 12. Future Enhancements

- Develop a Streamlit-based interactive dashboard.
- Extend support to additional GPU operations.
- Improve configuration selection strategies.
- Evaluate optimizer decisions across more unseen input sizes.
- Add detailed performance visualization and comparison reports.
- Explore more advanced adaptive tuning techniques.

## 13. Project Objective

The main objective is to develop an adaptive GPU kernel optimization system that learns from previous benchmark experiments and reuses performance configurations to make more informed execution decisions.

**Built with Python, PyTorch, Triton, and CUDA.**