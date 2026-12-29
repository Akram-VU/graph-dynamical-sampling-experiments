# Reconstructing Graph Signals from Noisy Dynamical Samples: code for the numerical experiments

This repository contains the code and the results of the numerical experiments of the paper

> A. Aldroubi, V. Bailey, I. Krishtal, B. Miller, and A. Petrosyan,
> *Reconstructing Graph Signals from Noisy Dynamical Samples*.

The code selects the sampling nodes of a graph. It solves

    minimize tr( C_W(x)^{-1} )   subject to   sum(x) = s,  x binary,

where `C_W(x)` is the sum over the selected nodes `v` of the matrices `C_(W,{v})` of the paper
(infinitely many time samples).

The code is written in Python. One program, for the exhaustive search on graphs with 30 nodes, is written in C.

## Algorithms

All the algorithms are in `dsg.py`.

| Function | Algorithm |
|---|---|
| `wobi` | Worst-Out Best-In (Wo-Bi) greedy algorithm, Algorithm 1 of the paper |
| `relaxation` | convex relaxation of the binary constraint [BJ09] |
| `norm_penalty` | norm penalty, solved with the convex-concave procedure |
| `exp_penalty` | exponential penalty |
| `greedy` | greedy selection, one node at a time [CPR17] |
| `brute_force` | exhaustive search |
| `lower_bound` | lower bound for the optimal value, obtained from the convex relaxation |
| `round_to_binary` | rounding: the `s` largest entries are set to 1 |

The class `Problem` generates a test problem.

## Requirements

Python 3 with NumPy, SciPy and Matplotlib. Figure 1 also needs NetworkX and PyGSP (for the Minnesota road graph).

    pip install -r requirements.txt

The 30-node exhaustive search needs a C compiler.

The code was last run with Python 3.13, NumPy 2.5, SciPy 1.18, Matplotlib 3.11, NetworkX 3.7 and PyGSP 0.6.

## How to reproduce the figures and the tables

Run all the commands in the folder of the repository. The programs write their output in the same folder.

| In the paper | Commands | Output | Time |
|---|---|---|---|
| Figure 1 | `python3 fig1.py` | `Minnesota_rerun.png`, `Random_graph_rerun.png`, `fig1.json` | 10 seconds |
| Figure 3 | `python3 fig3.py` then `python3 fig3_plot.py` | `Uniform_rerun.png`, `Triangular_rerun.png`, `Beta_rerun.png`, `Exponential_rerun.png`, `fig3.json` | 1 minute |
| Figure 4 | `python3 fig4.py` then `python3 fig4_plot.py` | `Acc_small_graphs_rerun.png`, `Brute_force_time_rerun.png`, `fig4.json` | 1 minute |
| Figures 5 and 6 | `python3 figures.py` | `Accuracy_rerun.png`, `Time_rerun.png`, `Acc_after_wobi_rerun.png` | seconds |
| Tables 1, 2, 3 | `python3 analyze.py 15 30 45 60 75 100 200 400` then `python3 make_tables.py` | `summary.json`, `t1.tex`, `t2.tex`, `t3.tex` | seconds |

Figure 2 of the paper is a drawing of the clustered graph. It is not the output of a program.

Figures 5 and 6 and the three tables are computed from the result files `res_d*.npz`, which are in the repository.
So these commands reproduce exactly the numbers of the paper, CPU times included.

To compute the result files again (about 20 minutes on two cores for 15 to 200 nodes):

    python3 run_exp.py 15 4 6 0 100
    python3 run_exp.py 30 6 8 0 100
    python3 run_exp.py 45 10 12 0 100
    python3 run_exp.py 60 10 12 0 100
    python3 run_exp.py 75 10 12 0 100
    python3 run_exp.py 100 10 12 0 100
    python3 run_exp.py 200 10 12 0 100

The arguments are: number of nodes, dimension of the Paley-Wiener space, number of nodes to select, first test problem, last test problem.
The results for 400 nodes (20 test problems, used in the text of Section 3.3.4) take about 20 minutes:

    python3 run_exp.py 400 10 12 0 20

The stored results for 200 and 400 nodes are in two files each, because they were computed in two parts (for example `python3 run_exp.py 400 10 12 0 10` and `python3 run_exp.py 400 10 12 10 20`). Remove the old result files of a size before you compute it again.

The exhaustive search for 30 nodes is done by a C program. Its output `brute30.txt` is in the repository. To compute it again (about 3 minutes):

    python3 export_cv30.py
    gcc -O3 -march=native -o brute brute.c -lm
    ./brute cv30.bin 0 100 > brute30.txt

To check the code (gradient, formula for `C_(W,{v})`, comparison with the exhaustive search, monotonicity of Wo-Bi):

    python3 test_dsg.py

## What is reproducible

The test problems are generated from fixed random seeds, so every run sees the same problems.
The trace inverses, the lower bounds and the selected nodes are the same at each run.
The CPU times depend on the machine. They are the wall clock times of a single thread.
For this reason the two panels of Figure 4, which show CPU times, change a little at each run.
The two image files of Figure 4 in the repository are the ones of the paper, and `fig4.json` comes from a later run on another machine.

## Setup of the experiments

The paper states the setup in Section 3.3. We repeat it here with the details of the implementation.

1. **Graphs.** A random connected graph with `d` nodes has `3d` edges, unless stated otherwise. The edges are drawn uniformly, and the graph is drawn again until it is connected.
2. **Eigenvalues of the graph operator `A`.** They are drawn independently from the given distribution (uniform on (0,1), unless stated otherwise). They are attached to the eigenvectors of the Laplacian in increasing order. So `W = PW_k` is spanned by the `m` eigenvectors of the Laplacian with the lowest frequencies, and the eigenvalues of `A` in `W` are its `m` smallest eigenvalues.
3. **Sizes in Figures 5 and 6 and Tables 1 to 3.** 15 nodes: `s = 6`, `dim PW = 4`. 30 nodes: `s = 8`, `dim PW = 6`. 45 nodes and more: `s = 12`, `dim PW = 10`. There are 100 test problems for each size, and 20 for 400 nodes.
4. **Time samples.** Infinitely many time samples.
5. **Convex problems.** SciPy SLSQP with the exact gradient, starting from the uniform vector `s/d`.
6. **Norm penalty.** `lambda = s`. The iterations stop when two iterates differ by less than `1e-6` in every coordinate (at most 100 iterations).
7. **Exponential penalty.** `delta = 0.01`.
8. **Rounding.** The `s` largest entries are set to 1.
9. **Greedy [CPR17].** Nodes are added one at a time to minimize `tr (C + eps I)^{-1}`, with `eps = 1e-9`.
10. **Wo-Bi.** Algorithm 1 of the paper. Ties go to the smallest index. A singular matrix counts as +infinity.
11. **Lower bound.** `f(x) + (sum of the s smallest g_v) - <g, x>`, where `x` is the solution of the convex relaxation and `g` is the gradient of `f` at `x`. By convexity this is a lower bound for the optimal value, whatever the accuracy of the solver.
12. **Best value.** The optimum found by exhaustive search for 15 and 30 nodes. For more nodes, the smallest value found by any run of any algorithm.
13. **Comparison for equal CPU time.** Random restarts of Wo-Bi are added until their total time reaches the time of the penalty method followed by Wo-Bi (at least one restart, at most 100).
14. **Figure 1.** Wo-Bi from one random initialization selects 16 nodes, with `dim PW = 10`. Minnesota road graph from the PyGSP package (2642 nodes, 3304 edges), and a random connected graph with 200 nodes and 400 edges, drawn with the spring layout of NetworkX.
15. **Figure 3.** 45 nodes, `s = 12`, `dim PW = 10`, 100 test problems for each distribution and each graph. The clustered graph is made of two complete graphs with 38 and 7 nodes, with two random edges removed from each, joined by two random edges. The circulant graph is the cycle graph. The eigenvalues drawn from the exponential distribution are not rescaled.
16. **Figure 4.** 15 nodes with 45 edges and 20 nodes with 50 edges, `s = 6`, `dim PW = 5`, 100 test problems. For the CPU time of the exhaustive search: 15 to 35 nodes with `3d` edges, median of 10 test problems.

Test problem number `i` with `d` nodes in `run_exp.py` is generated from the seed `(20261223, d, i)`. The programs for Figures 1, 3 and 4 use the seed `20261227`.

## A second setup

The folder `variant_random_pairing` contains the summary of the same experiments when the eigenvalues of `A` are attached to the eigenvectors of the Laplacian in random order. These results are not in the paper. To compute them, add the arguments `100 random` to the commands of `run_exp.py`, for example

    python3 run_exp.py 45 10 12 0 100 100 random

## Files

| File | Content |
|---|---|
| `dsg.py` | test problems and algorithms |
| `test_dsg.py` | checks of the code |
| `run_exp.py` | runs all the algorithms on the same test problems, writes `res_d*.npz` |
| `export_cv30.py`, `brute.c` | exhaustive search for 30 nodes |
| `analyze.py` | reads `res_d*.npz`, prints all the tables, writes `summary.json` |
| `make_tables.py` | writes the three LaTeX tables of Section 3.3.4 |
| `figures.py` | Figures 5 and 6 |
| `fig1.py` | Figure 1 |
| `fig3.py`, `fig3_plot.py` | Figure 3 |
| `fig4.py`, `fig4_plot.py` | Figure 4 |
| `res_d*.npz`, `brute30.txt` | results of all the runs |
| `summary.json`, `results_all_tables.txt` | all the numbers, and the output of `analyze.py` |
| `fig1.json`, `fig3.json`, `fig4.json` | numbers behind Figures 1, 3 and 4 |
| `*_rerun.png` | the figures of the paper |

## References

[BJ09] S. Joshi and S. Boyd, *Sensor selection via convex optimization*, IEEE Transactions on Signal Processing 57 (2009), no. 2, 451–462.

[CPR17] L. F. O. Chamon, G. J. Pappas, and A. Ribeiro, *The mean square error in Kalman filtering sensor selection is approximately supermodular*, 2017 IEEE 56th Annual Conference on Decision and Control (CDC), 2017, 343–350.

## License and acknowledgment

The code is released under the MIT License (see `LICENSE`). To cite it, see `CITATION.cff`. The paper is available as arXiv:2411.12670.

This work was supported in part by the National Science Foundation under the collaborative grants DMS-2208030 and DMS-2208031.
