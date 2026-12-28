namespace NumericalMethods;

/// <summary>Systems with a triangular matrix, solved row by row.</summary>
internal static class TriangularSystem
{
    /// <summary>Solves Ly = b from the first row to the last.</summary>
    public static double[] SolveLower(double[,] L, double[] b)
    {
        int size = b.Length;
        double[] y = new double[size];
        for (int i = 0; i < size; i++)
        {
            double sum = 0;
            for (int j = 0; j < i; j++)
            {
                sum += L[i, j] * y[j];
            }
            y[i] = (b[i] - sum) / L[i, i];
        }
        return y;
    }

    /// <summary>Solves Ux = y from the last row to the first.</summary>
    public static double[] SolveUpper(double[,] U, double[] y)
    {
        int size = y.Length;
        double[] x = new double[size];
        for (int i = size - 1; i >= 0; i--)
        {
            double sum = 0;
            for (int j = i + 1; j < size; j++)
            {
                sum += U[i, j] * x[j];
            }
            x[i] = (y[i] - sum) / U[i, i];
        }
        return x;
    }

    /// <summary>The matrix is singular if a diagonal element is zero up to rounding errors.</summary>
    public static bool IsSingular(double[,] U, double scale)
    {
        int size = U.GetLength(0);
        double tolerance = 1e-15 * size * scale;
        for (int i = 0; i < size; i++)
        {
            if (Math.Abs(U[i, i]) <= tolerance)
            {
                return true;
            }
        }
        return false;
    }
}
