namespace NumericalMethods;

/// <summary>Basic operations on dense matrices and vectors.</summary>
public static class MatrixOperations
{
    public static double[,] Identity(int size)
    {
        double[,] E = new double[size, size];
        for (int i = 0; i < size; i++)
        {
            E[i, i] = 1;
        }
        return E;
    }

    public static double[,] Multiply(double[,] A, double[,] B)
    {
        int rowsA = A.GetLength(0);
        int colsA = A.GetLength(1);
        int colsB = B.GetLength(1);
        if (colsA != B.GetLength(0))
        {
            throw new ArgumentException("Matrices of these sizes cannot be multiplied.");
        }

        double[,] AB = new double[rowsA, colsB];
        for (int i = 0; i < rowsA; i++)
        {
            for (int j = 0; j < colsB; j++)
            {
                double sum = 0;
                for (int k = 0; k < colsA; k++)
                {
                    sum += A[i, k] * B[k, j];
                }
                AB[i, j] = sum;
            }
        }
        return AB;
    }

    public static double[] Multiply(double[,] A, double[] x)
    {
        int rows = A.GetLength(0);
        int cols = A.GetLength(1);
        if (cols != x.Length)
        {
            throw new ArgumentException("The matrix and the vector have different sizes.");
        }

        double[] result = new double[rows];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                result[i] += A[i, j] * x[j];
            }
        }
        return result;
    }

    public static double[,] Transpose(double[,] A)
    {
        int rows = A.GetLength(0);
        int cols = A.GetLength(1);
        double[,] T = new double[cols, rows];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                T[j, i] = A[i, j];
            }
        }
        return T;
    }

    /// <summary>Euclidean norm.</summary>
    public static double Norm(double[] vector)
    {
        double sum = 0;
        foreach (double value in vector)
        {
            sum += value * value;
        }
        return Math.Sqrt(sum);
    }

    public static double MaxAbs(double[,] A)
    {
        double max = 0;
        foreach (double value in A)
        {
            max = Math.Max(max, Math.Abs(value));
        }
        return max;
    }

    /// <summary>Checks the sizes of a square system and returns its size.</summary>
    internal static int SizeOf(double[,] A, double[]? b = null)
    {
        int size = A.GetLength(0);
        if (size == 0 || size != A.GetLength(1))
        {
            throw new ArgumentException("The matrix must be square.");
        }
        if (b != null && b.Length != size)
        {
            throw new ArgumentException("The right-hand side must have as many elements as the matrix has rows.");
        }
        return size;
    }
}
