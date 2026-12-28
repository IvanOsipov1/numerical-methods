# Numerical methods for linear systems

[![tests](https://github.com/IvanOsipov1/numerical-methods/actions/workflows/tests.yml/badge.svg)](https://github.com/IvanOsipov1/numerical-methods/actions/workflows/tests.yml)

Five classic ways to solve **Ax = b**, written from scratch in C# without any math libraries.

I wrote the first versions by hand as university labs in the spring of 2024. They used to be five separate programs. Now
they are one project with shared code and tests, and the original commits are kept in the history.

| Method | Idea | When it works |
|---|---|---|
| **Jacobi** | every unknown is recomputed from the previous iteration | guaranteed with strict diagonal dominance |
| **Gauss–Seidel** | the same, but new values are used at once | also for symmetric positive definite matrices |
| **SOR** | a Gauss–Seidel step multiplied by ω | only for 0 < ω < 2, a good ω is much faster |
| **LU** | PA = LU with partial pivoting | any non-singular matrix |
| **QR** | A = QR by Householder reflections | any non-singular matrix |

LU and QR also give the determinant.

## The formulas

Jacobi:

$$x_i^{(k+1)} = \frac{1}{a_{ii}} \Big( b_i - \sum_{j \ne i} a_{ij} x_j^{(k)} \Big)$$

SOR (Gauss–Seidel is the case ω = 1):

$$x_i^{(k+1)} = (1 - \omega)\, x_i^{(k)} + \frac{\omega}{a_{ii}} \Big( b_i - \sum_{j < i} a_{ij} x_j^{(k+1)} - \sum_{j > i} a_{ij} x_j^{(k)} \Big)$$

Householder reflection, which turns a column into zeros below the diagonal:

$$H = I - 2 w w^T, \qquad \lVert w \rVert = 1$$

## Run it

You need the [.NET 10 SDK](https://dotnet.microsoft.com/download).

```
$ dotnet run --project src/Cli -- qr examples/A.txt examples/b.txt
Q:
   -0.7454   -0.6536   -0.1315
    0.5963   -0.7418    0.3069
   -0.2981    0.1503    0.9426

R:
   -6.7082    3.2796    1.3416
    0.0000   -6.8003   -0.9705
    0.0000    0.0000    4.8227

det A = 220

x1 = 1.731818182
x2 = 3.15
x3 = 2.959090909
```

Instead of `qr` you can use `jacobi`, `seidel`, `sor` or `lu`. The iterative methods also take the accuracy, and SOR
takes ω: `sor examples/A.txt examples/b.txt 1e-10 1.2`.

## When Jacobi fails

The matrix in `examples/A-jacobi-fails.txt` looks harmless:

```
2 1 1
1 2 1
1 1 2
```

Each diagonal element is *equal* to the sum of the others, which is not enough. Jacobi jumps between two vectors forever,
while Gauss–Seidel finds the answer in 24 iterations, because the matrix is symmetric positive definite.

## Tests

`dotnet test tests` checks that:

- all five methods find a solution that is known in advance, on 200 random systems;
- PA = LU, A = QR and QᵀQ = I on 200 random matrices, and both determinants agree;
- the hard cases work: a zero pivot, a singular matrix, zeros in the solution, divergence;
- with a good ω, SOR is at least five times faster than Gauss–Seidel on a discrete Poisson equation.

The tests and a second look at the code found errors in the first versions. For example, the QR determinant had the wrong
sign for matrices of even size, and QR divided by zero on the identity matrix. They are fixed now.
