using NumericalMethods;
using Xunit;
using static NumericalMethods.MatrixOperations;

public class MethodsTests
{
    private static readonly double[,] Example = { { 5, 2, -1 }, { -4, 7, 3 }, { 2, -2, 4 } };

    private static double[,] RandomMatrix(Random random, int size, bool dominant = false)
    {
        double[,] A = new double[size, size];
        for (int i = 0; i < size; i++)
        {
            double sum = 0;
            for (int j = 0; j < size; j++)
            {
                A[i, j] = random.NextDouble() * 20 - 10;
                sum += Math.Abs(A[i, j]);
            }
            if (dominant)
            {
                A[i, i] = (i % 2 == 0 ? 1 : -1) * (sum + 1);
            }
        }
        return A;
    }

    private static double[] RandomVector(Random random, int size) =>
        Enumerable.Range(0, size).Select(_ => random.NextDouble() * 20 - 10).ToArray();

    private static void AssertClose(double[] expected, double[] actual, double tolerance = 1e-6)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.InRange(actual[i], expected[i] - tolerance, expected[i] + tolerance);
        }
    }

    private static void AssertClose(double[,] expected, double[,] actual, double tolerance = 1e-9) =>
        AssertClose(expected.Cast<double>().ToArray(), actual.Cast<double>().ToArray(), tolerance);

    private static void AssertUpperTriangular(double[,] U)
    {
        for (int i = 0; i < U.GetLength(0); i++)
        {
            for (int j = 0; j < i; j++)
            {
                Assert.Equal(0, U[i, j]);
            }
        }
    }

    // The solution is chosen first and b is computed from it, so the right answer is known exactly.
    [Fact]
    public void EveryMethodFindsTheKnownSolution()
    {
        Random random = new(1);
        for (int test = 0; test < 200; test++)
        {
            int size = 1 + test % 10;
            double[,] A = RandomMatrix(random, size, dominant: true);
            double[] x = RandomVector(random, size);
            double[] b = Multiply(A, x);

            IterationResult[] results =
            {
                IterativeMethods.Jacobi(A, b, maxIterations: 10000),
                IterativeMethods.Seidel(A, b, maxIterations: 10000),
                IterativeMethods.Sor(A, b, 0.5, maxIterations: 10000),
                IterativeMethods.Sor(A, b, 0.9, maxIterations: 10000),
            };
            foreach (IterationResult result in results)
            {
                Assert.True(result.Converged);
                AssertClose(x, result.X);
            }
            AssertClose(x, new LuDecomposition(A).Solve(b));
            AssertClose(x, new QrDecomposition(A).Solve(b));
        }
    }

    [Fact]
    public void ZerosInTheSolutionDoNotBreakTheStoppingRule()
    {
        double[] x = { 0, 3, 0 };
        double[] b = Multiply(Example, x);
        foreach (IterationResult result in new[]
                 {
                     IterativeMethods.Jacobi(Example, b), IterativeMethods.Seidel(Example, b),
                     IterativeMethods.Sor(Example, b, 0.8), IterativeMethods.Seidel(Example, new double[3]),
                 })
        {
            Assert.True(result.Converged);
        }
        AssertClose(x, IterativeMethods.Seidel(Example, b).X);
    }

    [Fact]
    public void JacobiFailsWhereSeidelConverges()
    {
        double[,] A = { { 2, 1, 1 }, { 1, 2, 1 }, { 1, 1, 2 } };
        double[] b = { 1, 2, 3 };
        Assert.False(IterativeMethods.IsDiagonallyDominant(A));
        Assert.False(IterativeMethods.Jacobi(A, b).Converged);
        IterationResult seidel = IterativeMethods.Seidel(A, b);
        Assert.True(seidel.Converged);
        AssertClose(new[] { -0.5, 0.5, 1.5 }, seidel.X);
    }

    [Fact]
    public void DivergenceIsReported()
    {
        double[,] A = { { 1, 10 }, { 10, 1 } };
        Assert.False(IterativeMethods.Jacobi(A, new double[] { 1, 1 }).Converged);
        Assert.False(IterativeMethods.Seidel(A, new double[] { 1, 1 }).Converged);
    }

    // x1 = 1.5 * 1/4 = 0.375, then x2 = 1.5 * (2 - 2 * 0.375) / 5 = 0.375: the relaxed x1 must be used, not 0.25.
    [Fact]
    public void SorUsesRelaxedValuesAtOnce()
    {
        double[,] A = { { 4, 1 }, { 2, 5 } };
        IterationResult step = IterativeMethods.Sor(A, new double[] { 1, 2 }, 1.5, maxIterations: 1);
        AssertClose(new[] { 0.375, 0.375 }, step.X, 1e-12);
    }

    [Fact]
    public void GoodOmegaMakesSorFasterThanSeidel()
    {
        const int size = 30;
        double[,] A = new double[size, size];           // the one-dimensional Poisson equation
        for (int i = 0; i < size; i++)
        {
            A[i, i] = 2;
            if (i > 0)
            {
                A[i, i - 1] = A[i - 1, i] = -1;
            }
        }
        double[] b = Enumerable.Repeat(1.0, size).ToArray();
        double omega = 2 / (1 + Math.Sin(Math.PI / (size + 1)));

        IterationResult seidel = IterativeMethods.Seidel(A, b, maxIterations: 100000);
        IterationResult sor = IterativeMethods.Sor(A, b, omega, maxIterations: 100000);
        Assert.True(seidel.Converged && sor.Converged);
        Assert.True(sor.Iterations * 5 < seidel.Iterations, $"SOR {sor.Iterations}, Seidel {seidel.Iterations}");
        AssertClose(new LuDecomposition(A).Solve(b), sor.X);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    [InlineData(double.NaN)]
    public void WrongOmegaIsRejected(double omega) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => IterativeMethods.Sor(Example, new double[3], omega));

    [Fact]
    public void ZeroOnTheDiagonalIsRejectedByIterativeMethods() =>
        Assert.Throws<ArgumentException>(() =>
            IterativeMethods.Jacobi(new double[,] { { 0, 1 }, { 1, 0 } }, new double[2]));

    [Fact]
    public void DecompositionsRestoreTheMatrix()
    {
        Random random = new(2);
        for (int test = 0; test < 200; test++)
        {
            int size = 1 + test % 10;
            double[,] A = RandomMatrix(random, size);

            LuDecomposition lu = new(A);
            AssertUpperTriangular(lu.U);
            AssertUpperTriangular(Transpose(lu.L));
            AssertClose(Multiply(lu.P, A), Multiply(lu.L, lu.U));

            QrDecomposition qr = new(A);
            AssertUpperTriangular(qr.R);
            AssertClose(A, Multiply(qr.Q, qr.R));
            AssertClose(Identity(size), Multiply(Transpose(qr.Q), qr.Q));

            double scale = Math.Max(1, Math.Abs(lu.Determinant()));
            Assert.InRange(qr.Determinant() - lu.Determinant(), -1e-9 * scale, 1e-9 * scale);
        }
    }

    [Fact]
    public void LuSwapsRowsWhenThePivotIsZero()
    {
        double[,] A = { { 0, 1 }, { 1, 0 } };
        LuDecomposition lu = new(A);
        Assert.Equal(-1, lu.Determinant(), 12);
        AssertClose(new double[] { 7, 3 }, lu.Solve(new double[] { 3, 7 }));
    }

    [Fact]
    public void QrHandlesColumnsThatAreAlreadyZero()
    {
        AssertClose(Identity(3), new QrDecomposition(Identity(3)).R);
        double[,] upper = { { 2, 1, 3 }, { 0, 4, 5 }, { 0, 0, 6 } };
        AssertClose(upper, new QrDecomposition(upper).R);
        double[,] zeroPivot = { { 0, 1, 2 }, { 3, 4, 5 }, { 4, 0, 1 } };
        QrDecomposition qr = new(zeroPivot);
        AssertUpperTriangular(qr.R);
        AssertClose(zeroPivot, Multiply(qr.Q, qr.R));
    }

    [Fact]
    public void DeterminantHasTheRightSign()
    {
        double[,] A = { { 1, 2 }, { 3, 4 } };
        Assert.Equal(-2, new LuDecomposition(A).Determinant(), 10);
        Assert.Equal(-2, new QrDecomposition(A).Determinant(), 10);
        Assert.Equal(220, new LuDecomposition(Example).Determinant(), 8);
        Assert.Equal(220, new QrDecomposition(Example).Determinant(), 8);
    }

    [Fact]
    public void SingularMatrixIsReported()
    {
        double[,] A = { { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 } };
        Assert.Equal(0, new LuDecomposition(A).Determinant());
        Assert.Equal(0, new QrDecomposition(A).Determinant());
        Assert.Throws<InvalidOperationException>(() => new LuDecomposition(A).Solve(new double[3]));
        Assert.Throws<InvalidOperationException>(() => new QrDecomposition(A).Solve(new double[3]));
    }

    [Fact]
    public void ReaderAcceptsCommasAndEmptyLines()
    {
        AssertClose(new double[,] { { 1.5, 2 }, { -3, 0.25 } },
            MatrixReader.ParseMatrix(new[] { "1,5  2 ", "", "-3\t0.25", "" }));
        AssertClose(new double[] { 1, 2, 3 }, MatrixReader.ParseVector(new[] { "1 2", "3" }));
        Assert.Throws<FormatException>(() => MatrixReader.ParseMatrix(new[] { "1 2", "3" }));
        Assert.Throws<FormatException>(() => MatrixReader.ParseMatrix(new[] { "" }));
    }
}
