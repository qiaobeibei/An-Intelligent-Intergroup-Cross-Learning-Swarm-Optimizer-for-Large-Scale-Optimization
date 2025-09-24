# ICLSO: Intergroup Cross-Learning Swarm Optimizer (MATLAB Implementation)

This repository hosts the official MATLAB implementation of the **Intergroup Cross-Learning Swarm Optimizer (ICLSO)** proposed in the paper *“An Intelligent Intergroup Cross-Learning Swarm Optimizer for Large-Scale Optimization”*. The code is designed to solve large-scale optimization problems (LSOPs) and supports direct reproduction of the paper’s experimental results.

## Table of Contents

- [Project Overview](https://www.doubao.com/chat/20858565357511426#project-overview)
- [Algorithm Core Mechanisms](https://www.doubao.com/chat/20858565357511426#algorithm-core-mechanisms)
- [Code Detailed Explanation](https://www.doubao.com/chat/20858565357511426#code-detailed-explanation)
- [Usage Guide](https://www.doubao.com/chat/20858565357511426#usage-guide)
- [Validation & Result Analysis](https://www.doubao.com/chat/20858565357511426#validation--result-analysis)
- [Copyright & Academic Integrity](https://www.doubao.com/chat/20858565357511426#copyright--academic-integrity)
- [Contact](https://www.doubao.com/chat/20858565357511426#contact)

## Project Overview

ICLSO is a swarm intelligence optimization algorithm tailored for LSOPs. It addresses the limitations of traditional optimizers (e.g., insufficient precision, slow convergence) by introducing a **6-particle subpopulation division** and **cross-learning competition mechanism**, balancing global exploration and local exploitation.

The core file `ICLSO.m` implements the full algorithm logic, including population initialization, iterative optimization, intergroup/intragroup learning, and boundary control.

## Algorithm Core Mechanisms

Derived directly from the `ICLSO.m` code, the algorithm’s key innovations are:

### 1. 6-Particle Subpopulation as Evolutionary Unit

- **Requirement**: Population size (`sizepop`) must be a multiple of 6 (enforced by grouping logic in code).
- **Purpose**: Avoids inefficiency of individual-particle evolution and complexity of large-group evolution, striking a balance between computational efficiency and search breadth.

### 2. Intergroup Cross-Learning (Tian Ji’s Horse-Racing Strategy)

Each 6-particle group is split into two 3-particle subgroups. Three cross-learning cases update underperforming particles by learning from superior ones:

| Case | Competitors                         | Update Logic                                                 |
| ---- | ----------------------------------- | ------------------------------------------------------------ |
| 1    | Subgroup1 Loser ↔ Subgroup2 Winner  | Underperformer (higher fitness) learns from top performer (lower fitness) |
| 2    | Subgroup1 Middle ↔ Subgroup2 Loser  | Middle performer learns from subgroup loser if it’s better   |
| 3    | Subgroup1 Winner ↔ Subgroup2 Middle | Top performer of one subgroup learns from middle performer of the other |

### 3. Intragroup Winner Competition Learning

After cross-learning, 3 winners from each group compete further:

- **Top Winner**: Serves as the learning benchmark.
- **Middle Winner**: Updates by learning from the Top Winner.
- **Bottom Winner**: Updates by learning from both Top and Middle Winners (with adjusted inertia weight for stronger exploitation).

### 4. Dynamic Inertia Weight

- Formula: `w = 2 - x1 - fai * x2` (where `x1 = c1*rand`, `x2 = c2*rand`).
- Role: Balances global exploration (large `w`) and local exploitation (small `w`).
- Key parameters: `c1 = 1.8` (learning factor for excellent individuals), `c2 = 1.8` (learning factor for population trends), `fai = 0.01` (domain control parameter).

### 5. Boundary Control

- **Position Bounds**: `popmin = -Max`, `popmax = Max` (clips positions exceeding bounds).
- **Velocity Bounds**: `Vmin = -2*Max`, `Vmax = 2*Max` (ensures stable particle movement).

## Code Detailed Explanation

The `ICLSO.m` function follows a 3-stage workflow, with clear modular logic:

### 1. Function Signature & Input/Output

```matlab
function y1 = ICLSO(n, maxgen, sizepop, Max, Index_fitness)
```

| Parameter       | Type    | Description                                                  |
| --------------- | ------- | ------------------------------------------------------------ |
| **Input**       |         |                                                              |
| `n`             | Integer | Dimension of the optimization problem (number of decision variables) |
| `maxgen`        | Integer | Maximum number of iterations                                 |
| `sizepop`       | Integer | Population size (**must be a multiple of 6** for grouping)   |
| `Max`           | Double  | Upper bound of decision variables (lower bound = `-Max`)     |
| `Index_fitness` | Integer | Index of the fitness function (selects test functions via `fitness_standard`) |
| **Output**      |         |                                                              |
| `y1`            | Double  | Optimal fitness value at the end of iterations               |

### 2. Key Initialization Steps

```matlab
% 1. Algorithm parameter initialization (Dim, fai, c1, c2, bounds)
% 2. Population/velocity initialization (uniform random distribution)
for i = 1:sizepop
    pop(i, :) = (popmax - popmin)*rand(1, Dim) + popmin;  % Position
    V(i, :) = (Vmax - Vmin)*rand(1, Dim) + Vmin;          % Velocity
    fitness(i, :) = fitness_standard(pop(i, :), Index_fitness);  % Initial fitness
end
% 3. Winner matrix initialization (stores 3 winners per group)
Winner = zeros(sizepop/6, 3);
% 4. Iteration record (stores optimal fitness per generation)
record_ICLSO = zeros(maxgen, 1);
```

### 3. Iterative Optimization Loop

For each generation (`t = 1:maxgen`):

1. **Dynamic Weight Calculation**: Compute `w`, `x1`, `x2`.
2. **Population Grouping**: Split `ORIGINAL` (particle indices) into `sizepop/6` groups (6 particles each).
3. **Intergroup Cross-Learning**: Execute 3 cases of competition-updating (Section 2.2).
4. **Intragroup Winner Learning**: Update Middle/Bottom Winners using Top Winner.
5. **Record Optimal Fitness**: `record_ICLSO(t) = min(fitness)`.

## Usage Guide

### 1. Environment Requirements

- **MATLAB Version**: R2020b or later (compatible with base MATLAB; no extra toolboxes needed).
- **Dependent Files**: Ensure `fitness_standard.m` (standard test function interface) is in the same directory as `ICLSO.m` (used to calculate fitness based on `Index_fitness`).

### 2. Step-by-Step Execution

#### Step 1: Prepare the Test Function Interface

`fitness_standard.m` should map `Index_fitness` to common LSOP test functions (e.g., CEC2010/2013). Example skeleton:

```matlab
function fit = fitness_standard(x, Index_fitness)
% x: Particle position (1×n vector)
% Index_fitness: Test function index (1=CEC2013 F1, 2=CEC2013 F2, ...)
switch Index_fitness
    case 1
        fit = cec2013(x, 1);  % Replace with actual CEC2013 F1 implementation
    case 2
        fit = cec2013(x, 2);
    % Add more cases for other test functions
end
```

#### Step 2: Call `ICLSO` in a Main Script

Create `main.m` to configure parameters and run the algorithm. Example for a 1000-dimensional LSOP:

```matlab
% Main script for ICLSO testing (CEC2013 F1, 1000 dimensions)
clear; clc; close all;

% 1. Parameter configuration
n = 1000;               % Problem dimension (LSOP: 1000/5000)
maxgen = 500;           % Maximum iterations
sizepop = 120;          % Population size (multiple of 6)
Max = 100;              % Upper bound of decision variables (adjust per test function)
Index_fitness = 1;      % Test function index (CEC2013 F1)

% 2. Run ICLSO
optimal_fitness = ICLSO(n, maxgen, sizepop, Max, Index_fitness);

% 3. Print and plot results
fprintf('Optimal Fitness: %.6e\n', optimal_fitness);
load('record_ICLSO.mat');  % If you save record_ICLSO in ICLSO.m
plot(1:maxgen, record_ICLSO, 'b-', 'LineWidth', 1.2);
xlabel('Iteration'); ylabel('Optimal Fitness');
title('ICLSO Convergence Curve (CEC2013 F1, 1000D)');
grid on;
```

#### Step 3: Save Iteration Records (Optional)

Add a line in `ICLSO.m` (after `record_ICLSO(t, :) = min(fitness)`) to save convergence data:

```matlab
save('record_ICLSO.mat', 'record_ICLSO');
```

## Validation & Result Analysis

To reproduce the paper’s results, use the following configurations for common benchmarks:

| Benchmark         | Parameter Configuration                                  |
| ----------------- | -------------------------------------------------------- |
| CEC2010 LSOP      | `n = 1000/5000`, `maxgen = 1000`, `sizepop = 120`        |
| CEC2013 LSOP      | `n = 1000/5000`, `maxgen = 1000`, `sizepop = 120`        |
| WSN Power Control | `n = number of sensors`, `Max = 5` (adjust per scenario) |

### Key Result Metrics

- **Convergence Curve**: Use `record_ICLSO` to plot fitness vs. iterations (evaluate convergence speed).
- **Statistical Results**: Run the algorithm 30 independent times, compute mean, standard deviation (std), and rank of fitness (compare with baseline algorithms like CSO, PSO).

## Copyright & Academic Integrity

- **Copyright Holder**: LEO Qian (author of the code).

- Usage Restrictions:

  1. This code is for **academic exchange and paper reproduction only**.
  2. Any modification, distribution, or commercial use requires **prior written authorization** from the author.
  3. Unauthorized misappropriation, tampering, or commercial use will result in legal liability.

- Citation Requirement: If you use this code in your research, cite the original paper:

  LEO Qian et al., “An Intelligent Intergroup Cross-Learning Swarm Optimizer for Large-Scale Optimization,” [Journal/Conference Name], [Year], [DOI/Volume/Page].

## Contact

For questions about algorithm logic, code debugging, or authorization:

- **Author**: LEO Qian
- **Email**: qianhanyu@mail.nwpu.edu.cn
- **Issue Tracking**: Submit questions via the [GitHub Issues](https://github.com/[your-username]/ICLSO-Implementation/issues) tab (preferred for public academic discussions).

------

*Last Updated: [2025.9.24]**Algorithm Version: 1.0 (consistent with the paper’s original implementation)*

