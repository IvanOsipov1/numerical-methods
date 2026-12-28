namespace NumericalMethods;

/// <summary>
/// A = QR by Householder reflections: Q is orthogonal, R is upper triangular.
/// Each reflection H = I - 2wwᵀ turns one column into zeros below the diagonal.
/// </summary>
public class QrDecomposition
{
    private readonly int size;
    private readonly int reflections;

    public double[,] Q { get; }
    public double[,] R { get; }
    public bool IsSingular { get; }

    public QrDecomposition(double[,] A)
    {
        size = MatrixOperations.SizeOf(A);
        Q = MatrixOperations.Identity(size);
        R = (double[,])A.Clone();

        for (int i = 0; i < size - 1; i++)
        {
            double[]? w = HouseholderVector(R, i);
            if (w == null)
            {
                continue;           // the column already has zeros below the diagonal
            }

            double[,] H = Reflection(w);
            R = MatrixOperations.Multiply(H, R);
            Q = MatrixOperations.Multiply(Q, H);
            reflections++;

            for (int j = i + 1; j < size; j++)
            {
                R[j, i] = 0;        // zero in theory, about 1e-16 because of rounding
            }
        }
        IsSingular = TriangularSystem.IsSingular(R, MatrixOperations.MaxAbs(A));
    }

    /// <summary>Solves Ax = b as Rx = Qᵀb.</summary>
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
        double[] QTb = MatrixOperations.Multiply(MatrixOperations.Transpose(Q), b);
        return TriangularSystem.SolveUpper(R, QTb);
    }

    /// <summary>The product of the diagonal of R. The determinant of every reflection is -1.</summary>
    public double Determinant()
    {
        if (IsSingular)
        {
            return 0;
        }
        double determinant = reflections % 2 == 0 ? 1 : -1;
        for (int i = 0; i < size; i++)
        {
            determinant *= R[i, i];
        }
        return determinant;
    }

    /// <summary>The unit vector w of the reflection for a column, or null if nothing has to be done.</summary>
    private static double[]? HouseholderVector(double[,] R, int column)
    {
        int size = R.GetLength(0);
        double[] w = new double[size];
        bool isZeroBelow = true;
        for (int i = column; i < size; i++)
        {
            w[i] = R[i, column];
            if (i > column && w[i] != 0)
            {
                isZeroBelow = false;
            }
        }
        if (isZeroBelow)
        {
            return null;
        }

        // the sign is chosen so that two close numbers are never subtracted
        double norm = MatrixOperations.Norm(w);
        w[column] += w[column] >= 0 ? norm : -norm;

        norm = MatrixOperations.Norm(w);
        for (int i = column; i < size; i++)
        {
            w[i] /= norm;
        }
        return w;
    }

    private static double[,] Reflection(double[] w)
    {
        double[,] H = MatrixOperations.Identity(w.Length);
        for (int i = 0; i < w.Length; i++)
        {
            for (int j = 0; j < w.Length; j++)
            {
                H[i, j] -= 2 * w[i] * w[j];
            }
        }
        return H;
    }
}
