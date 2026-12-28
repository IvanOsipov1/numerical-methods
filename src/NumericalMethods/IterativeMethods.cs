namespace NumericalMethods;

/// <param name="X">The last approximation.</param>
/// <param name="Iterations">How many iterations were made.</param>
/// <param name="Converged">False if the required accuracy was not reached: X is not a solution then.</param>
public record IterationResult(double[] X, int Iterations, bool Converged);

/// <summary>Iterative methods for Ax = b. All of them start from the zero vector.</summary>
public static class IterativeMethods
{
    /// <summary>
    /// Strict diagonal dominance: every diagonal element is greater than the sum of the others in its row.
    /// It guarantees that Jacobi and Gauss-Seidel converge. Without it they may still converge, or may not.
    /// </summary>
    public static bool IsDiagonallyDominant(double[,] A)
    {
        int size = MatrixOperations.SizeOf(A);
        for (int i = 0; i < size; i++)
        {
            double sumOfRow = 0;
            for (int j = 0; j < size; j++)
            {
                if (i != j)
                {
                    sumOfRow += Math.Abs(A[i, j]);
                }
            }
            if (Math.Abs(A[i, i]) <= sumOfRow)
            {
                return false;
            }
        }
        return true;
    }

    /// <summary>Jacobi: every new value is computed only from the values of the previous iteration.</summary>
    public static IterationResult Jacobi(double[,] A, double[] b, double accuracy = 1e-10, int maxIterations = 1000)
    {
        int size = CheckSystem(A, b);
        double[] x = new double[size];

        for (int iteration = 1; iteration <= maxIterations; iteration++)
        {
            double[] next = new double[size];
            for (int i = 0; i < size; i++)
            {
                next[i] = (b[i] - SumWithoutDiagonal(A, x, i)) / A[i, i];
            }

            bool converged = IsCloseEnough(x, next, accuracy);
            x = next;
            if (!x.All(double.IsFinite))
            {
                return new IterationResult(x, iteration, false);
            }
            if (converged)
            {
                return new IterationResult(x, iteration, true);
            }
        }
        return new IterationResult(x, maxIterations, false);
    }

    /// <summary>Gauss-Seidel: values already updated in this iteration are used at once. It is SOR with ω = 1.</summary>
    public static IterationResult Seidel(double[,] A, double[] b, double accuracy = 1e-10, int maxIterations = 1000)
    {
        return Sor(A, b, 1, accuracy, maxIterations);
    }

    /// <summary>
    /// Successive over-relaxation: a Gauss-Seidel step made longer (ω &gt; 1) or shorter (ω &lt; 1).
    /// It can converge only for 0 &lt; ω &lt; 2.
    /// </summary>
    public static IterationResult Sor(double[,] A, double[] b, double omega, double accuracy = 1e-10,
        int maxIterations = 1000)
    {
        if (!(omega > 0 && omega < 2))
        {
            throw new ArgumentOutOfRangeException(nameof(omega), "The relaxation parameter must be between 0 and 2.");
        }
        int size = CheckSystem(A, b);
        double[] x = new double[size];

        for (int iteration = 1; iteration <= maxIterations; iteration++)
        {
            double[] previous = (double[])x.Clone();
            for (int i = 0; i < size; i++)
            {
                double seidelValue = (b[i] - SumWithoutDiagonal(A, x, i)) / A[i, i];
                x[i] = omega * seidelValue + (1 - omega) * x[i];
            }

            if (!x.All(double.IsFinite))
            {
                return new IterationResult(x, iteration, false);
            }
            if (IsCloseEnough(previous, x, accuracy))
            {
                return new IterationResult(x, iteration, true);
            }
        }
        return new IterationResult(x, maxIterations, false);
    }

    private static int CheckSystem(double[,] A, double[] b)
    {
        int size = MatrixOperations.SizeOf(A, b);
        for (int i = 0; i < size; i++)
        {
            if (A[i, i] == 0)
            {
                throw new ArgumentException("There is a zero on the diagonal: swap the rows of the system.");
            }
        }
        return size;
    }

    private static double SumWithoutDiagonal(double[,] A, double[] x, int row)
    {
        double sum = 0;
        for (int j = 0; j < x.Length; j++)
        {
            if (j != row)
            {
                sum += A[row, j] * x[j];
            }
        }
        return sum;
    }

    /// <summary>
    /// Compares the largest change with the largest value of the whole vector, not element by element:
    /// otherwise a zero in the solution means division by zero.
    /// </summary>
    private static bool IsCloseEnough(double[] previous, double[] next, double accuracy)
    {
        double change = 0;
        double largest = 0;
        for (int i = 0; i < next.Length; i++)
        {
            change = Math.Max(change, Math.Abs(next[i] - previous[i]));
            largest = Math.Max(largest, Math.Abs(next[i]));
        }
        return change <= accuracy * Math.Max(1, largest);
    }
}
