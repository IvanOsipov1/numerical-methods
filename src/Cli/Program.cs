using System.Globalization;
using NumericalMethods;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

const string usage = """
    Solves the system Ax = b.

    Usage: <method> <file with A> <file with b> [accuracy] [omega]
      method    jacobi, seidel, sor, lu or qr
      accuracy  for the iterative methods, 1e-10 by default
      omega     relaxation parameter of sor, from 0 to 2, 1.1 by default
    """;

if (args.Length < 3)
{
    Console.WriteLine(usage);
    return 1;
}

try
{
    double[,] A = MatrixReader.ReadMatrix(args[1]);
    double[] b = MatrixReader.ReadVector(args[2]);
    double accuracy = args.Length > 3 ? double.Parse(args[3]) : 1e-10;
    double omega = args.Length > 4 ? double.Parse(args[4]) : 1.1;

    switch (args[0].ToLowerInvariant())
    {
        case "jacobi":
            return PrintIterations(A, IterativeMethods.Jacobi(A, b, accuracy));
        case "seidel":
            return PrintIterations(A, IterativeMethods.Seidel(A, b, accuracy));
        case "sor":
            return PrintIterations(A, IterativeMethods.Sor(A, b, omega, accuracy));
        case "lu":
            LuDecomposition lu = new(A);
            PrintMatrix("L", lu.L);
            PrintMatrix("U", lu.U);
            PrintMatrix("P", lu.P);
            Console.WriteLine($"det A = {lu.Determinant():G10}\n");
            PrintVector(lu.Solve(b));
            return 0;
        case "qr":
            QrDecomposition qr = new(A);
            PrintMatrix("Q", qr.Q);
            PrintMatrix("R", qr.R);
            Console.WriteLine($"det A = {qr.Determinant():G10}\n");
            PrintVector(qr.Solve(b));
            return 0;
        default:
            Console.WriteLine(usage);
            return 1;
    }
}
catch (Exception e) when (e is IOException or FormatException or ArgumentException or InvalidOperationException)
{
    Console.WriteLine("Error: " + e.Message);
    return 1;
}

static int PrintIterations(double[,] A, IterationResult result)
{
    Console.WriteLine(IterativeMethods.IsDiagonallyDominant(A)
        ? "The matrix is strictly diagonally dominant: Jacobi and Gauss-Seidel converge."
        : "The matrix is not strictly diagonally dominant: convergence is not guaranteed.");
    if (!result.Converged)
    {
        Console.WriteLine($"No convergence after {result.Iterations} iterations.");
        return 1;
    }
    PrintVector(result.X);
    Console.WriteLine($"Iterations: {result.Iterations}");
    return 0;
}

static void PrintMatrix(string name, double[,] matrix)
{
    Console.WriteLine(name + ":");
    for (int i = 0; i < matrix.GetLength(0); i++)
    {
        for (int j = 0; j < matrix.GetLength(1); j++)
        {
            Console.Write($"{matrix[i, j],10:F4}");
        }
        Console.WriteLine();
    }
    Console.WriteLine();
}

static void PrintVector(double[] x)
{
    for (int i = 0; i < x.Length; i++)
    {
        Console.WriteLine($"x{i + 1} = {x[i]:G10}");
    }
}
