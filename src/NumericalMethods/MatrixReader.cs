using System.Globalization;

namespace NumericalMethods;

/// <summary>Reads matrices from text: one row per line, numbers separated by spaces.</summary>
public static class MatrixReader
{
    public static double[,] ReadMatrix(string path) => ParseMatrix(File.ReadAllLines(path));

    public static double[] ReadVector(string path) => ParseVector(File.ReadAllLines(path));

    public static double[,] ParseMatrix(string[] lines)
    {
        double[][] rows = ParseRows(lines);
        int size = rows.Length;
        double[,] matrix = new double[size, size];
        for (int i = 0; i < size; i++)
        {
            if (rows[i].Length != size)
            {
                throw new FormatException($"The matrix is not square: {size} rows, {rows[i].Length} numbers in row {i + 1}.");
            }
            for (int j = 0; j < size; j++)
            {
                matrix[i, j] = rows[i][j];
            }
        }
        return matrix;
    }

    /// <summary>The numbers may be written in a column or in a row.</summary>
    public static double[] ParseVector(string[] lines) => ParseRows(lines).SelectMany(row => row).ToArray();

    private static double[][] ParseRows(string[] lines)
    {
        double[][] rows = lines
            .Select(line => line.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
            .Where(values => values.Length > 0)
            .Select(values => values.Select(ParseNumber).ToArray())
            .ToArray();
        if (rows.Length == 0)
        {
            throw new FormatException("The file has no numbers.");
        }
        return rows;
    }

    /// <summary>Both 0.5 and 0,5 are accepted, whatever the language of the system is.</summary>
    private static double ParseNumber(string text) =>
        double.Parse(text.Replace(',', '.'), NumberStyles.Float, CultureInfo.InvariantCulture);
}
