namespace NumericalMethods;

/// <summary>
/// PA = LU with partial pivoting: L is lower triangular with ones on the diagonal, U is upper triangular,
/// P swaps rows so that we never divide by a zero or a tiny number when a larger one is available.
/// </summary>
public class LuDecomposition
{
    private readonly int size;
    private readonly int[] rows;            // rows[i] - which row of A is now in place i
    private readonly int swaps;

    public double[,] L { get; }
    public double[,] U { get; }
    public double[,] P { get; }
    public bool IsSingular { get; }

    public LuDecomposition(double[,] A)
    {
        size = MatrixOperations.SizeOf(A);
        L = MatrixOperations.Identity(size);
        U = new double[size, size];
        P = new double[size, size];
        rows = Enumerable.Range(0, size).ToArray();

        for (int k = 0; k < size; k++)
        {
            // column k below the diagonal, before it is divided by the pivot
            double[] column = new double[size];
            int pivot = k;
            for (int i = k; i < size; i++)
            {
                column[i] = A[rows[i], k] - Sigma(i, k, k);
                if (Math.Abs(column[i]) > Math.Abs(column[pivot]))
                {
                    pivot = i;
                }
            }

            if (pivot != k)
            {
                (rows[k], rows[pivot]) = (rows[pivot], rows[k]);
                (column[k], column[pivot]) = (column[pivot], column[k]);
                for (int j = 0; j < k; j++)
                {
                    (L[k, j], L[pivot, j]) = (L[pivot, j], L[k, j]);
                }
                swaps++;
            }

            for (int j = k; j < size; j++)
            {
                U[k, j] = A[rows[k], j] - Sigma(k, j, k);
            }
            for (int i = k + 1; i < size; i++)
            {
                L[i, k] = column[k] == 0 ? 0 : column[i] / column[k];
            }
        }

        for (int i = 0; i < size; i++)
        {
            P[i, rows[i]] = 1;
        }
        IsSingular = TriangularSystem.IsSingular(U, MatrixOperations.MaxAbs(A));
    }

    /// <summary>Solves Ax = b: first Ly = Pb, then Ux = y.</summary>
    public double[] Solve(double[] b)
    {
        if (b.Length != size)
        {
            throw new ArgumentException("The right-hand side must have as many elements as the matrix has rows.");
        }
        if (IsSingular)
        {
            throw new InvalidOperationException("The matrix is singular: there is no unique solution.");
        }

        double[] Pb = rows.Select(row => b[row]).ToArray();
        return TriangularSystem.SolveUpper(U, TriangularSystem.SolveLower(L, Pb));
    }

    /// <summary>The product of the diagonal of U. Every swap of rows changes the sign.</summary>
    public double Determinant()
    {
        if (IsSingular)
        {
            return 0;
        }
        double determinant = swaps % 2 == 0 ? 1 : -1;
        for (int i = 0; i < size; i++)
        {
            determinant *= U[i, i];
        }
        return determinant;
    }

    private double Sigma(int i, int j, int count)
    {
        double sigma = 0;
        for (int k = 0; k < count; k++)
        {
            sigma += L[i, k] * U[k, j];
        }
        return sigma;
    }
}
