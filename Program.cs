using System.Diagnostics;
using System.Globalization;
using System.Text.Json;

namespace Lab3_Jacobi;

public record BenchmarkEntry(
    string MatrixType,
    int Size,
    int Threads,
    int Iterations,
    double SeqTimeMs,
    double ParTimeMs,
    double Speedup,
    double KarpFlattG,
    double GustafsonSpeedup,
    double EfficiencyPercent,
    double MaxError,
    double ResidualSeq,
    double ResidualPar);

internal static class Program
{
    private const double Epsilon = 1e-10;
    private const int MaxIterations = 5000;
    private const double DominanceFactor = 1.05;

    private static void Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

        string bmpPath = args.Length > 0
            ? args[0]
            : Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "data", "source_photo.bmp");

        if (!File.Exists(bmpPath))
            bmpPath = Path.Combine(Directory.GetCurrentDirectory(), "data", "source_photo.bmp");

        if (!File.Exists(bmpPath))
            throw new FileNotFoundException("BMP source image not found.", bmpPath);

        int logicalCores = Environment.ProcessorCount;
        // Use all logical threads (p = 16 on AMD Ryzen 9 5900HX), matching Lab 1 methodology
        int selectedThreads = args.Length > 1 && int.TryParse(args[1], out int parsedP) ? parsedP : logicalCores;

        Console.WriteLine($"=== Lab 3 Task 1(a): Sequential & Parallel Jacobi SLAE Solver ===");
        Console.WriteLine($"Source image: {Path.GetFullPath(bmpPath)}");
        Console.WriteLine($"Logical CPUs: {logicalCores} | Benchmark threads p = {selectedThreads} | eps = {Epsilon:E0}");

        var image = BlueChannelImage.LoadFromBmp(bmpPath);
        Console.WriteLine($"Loaded blue channel: {image.Width}x{image.Height}\n");

        var allResults = new List<BenchmarkEntry>();

        // 1. Dense Matrix Benchmarks (matching Lab 1 & Lab 2 sizes + larger sizes for memory/scaling analysis)
        int[] denseSizes = [50, 100, 150, 200, 250, 300, 500, 1000, 1500, 2000];
        Console.WriteLine($"--- DENSE MATRICES (p = {selectedThreads}) ---");
        PrintHeader();

        using (var engine = new JacobiSolvers.ParallelJacobiEngine(selectedThreads))
        {
            // Warmup JIT and worker threads
            RunWarmupDense(image, engine);

            foreach (int n in denseSizes)
            {
                int repeats = n switch
                {
                    <= 100 => 40,
                    <= 300 => 15,
                    <= 500 => 8,
                    <= 1000 => 5,
                    _ => 3
                };

                var entry = BenchmarkDense(image, engine, n, repeats);
                allResults.Add(entry);
                PrintRow(entry);
            }
        }

        // 2. Sparse 3-Diagonal CSR Matrix Benchmarks (matching Lab 2 k=3 structure + large N)
        int[] sparseSizes = [50, 100, 150, 200, 250, 300, 500, 1000, 10000, 50000, 100000];
        Console.WriteLine($"\n--- SPARSE 3-DIAGONAL CSR MATRICES (k = 3, p = {selectedThreads}) ---");
        PrintHeader();

        using (var engine = new JacobiSolvers.ParallelJacobiEngine(selectedThreads))
        {
            RunWarmupSparse(image, engine);

            foreach (int n in sparseSizes)
            {
                int repeats = n switch
                {
                    <= 500 => 50,
                    <= 1000 => 30,
                    <= 10000 => 15,
                    _ => 5
                };

                var entry = BenchmarkSparse(image, engine, n, bandwidthK: 3, repeats);
                allResults.Add(entry);
                PrintRow(entry);
            }
        }

        // Save JSON report for Python chart generation
        string outDir = Path.Combine(Directory.GetCurrentDirectory(), "results");
        Directory.CreateDirectory(outDir);
        string jsonPath = Path.Combine(outDir, "benchmark_results.json");
        var jsonOpts = new JsonSerializerOptions { WriteIndented = true };
        File.WriteAllText(jsonPath, JsonSerializer.Serialize(allResults, jsonOpts));
        Console.WriteLine($"\nSaved benchmark results to: {jsonPath}");
    }

    private static void RunWarmupDense(BlueChannelImage image, JacobiSolvers.ParallelJacobiEngine engine)
    {
        var (a, b) = image.BuildDenseSystem(128, DominanceFactor);
        using (a) using (b)
        using (var xs = new NativeArray<double>(128))
        using (var xp = new NativeArray<double>(128))
        {
            for (int w = 0; w < 3; w++)
            {
                JacobiSolvers.SolveDenseSequential(a, b, xs, 128, Epsilon, MaxIterations);
                engine.SolveDense(a, b, xp, 128, Epsilon, MaxIterations);
            }
        }
    }

    private static void RunWarmupSparse(BlueChannelImage image, JacobiSolvers.ParallelJacobiEngine engine)
    {
        var (a, b) = image.BuildSparseBandedSystem(500, 3, DominanceFactor);
        using (a) using (b)
        using (var xs = new NativeArray<double>(500))
        using (var xp = new NativeArray<double>(500))
        {
            for (int w = 0; w < 5; w++)
            {
                JacobiSolvers.SolveSparseSequential(a, b, xs, Epsilon, MaxIterations);
                engine.SolveSparse(a, b, xp, Epsilon, MaxIterations);
            }
        }
    }

    private static BenchmarkEntry BenchmarkDense(
        BlueChannelImage image,
        JacobiSolvers.ParallelJacobiEngine engine,
        int n,
        int repeats)
    {
        var (a, b) = image.BuildDenseSystem(n, DominanceFactor);
        using var _a = a;
        using var _b = b;
        using var xSeq = new NativeArray<double>(n);
        using var xPar = new NativeArray<double>(n);

        // One unmeasured run per size to warm cache & branch predictors
        var resSeq = JacobiSolvers.SolveDenseSequential(a, b, xSeq, n, Epsilon, MaxIterations);
        var resPar = engine.SolveDense(a, b, xPar, n, Epsilon, MaxIterations);

        if (!resSeq.Converged || !resPar.Converged)
            throw new InvalidOperationException($"Jacobi did not converge for dense N={n}!");

        double[] seqTimes = new double[repeats];
        double[] parTimes = new double[repeats];
        var sw = new Stopwatch();

        for (int r = 0; r < repeats; r++)
        {
            sw.Restart();
            JacobiSolvers.SolveDenseSequential(a, b, xSeq, n, Epsilon, MaxIterations);
            sw.Stop();
            seqTimes[r] = sw.Elapsed.TotalMilliseconds;

            sw.Restart();
            engine.SolveDense(a, b, xPar, n, Epsilon, MaxIterations);
            sw.Stop();
            parTimes[r] = sw.Elapsed.TotalMilliseconds;
        }

        double tSeq = Median(seqTimes);
        double tPar = Median(parTimes);
        double residualSeq = JacobiSolvers.ComputeDenseResidual(a, b, xSeq, n);
        double residualPar = JacobiSolvers.ComputeDenseResidual(a, b, xPar, n);
        double maxErr = JacobiSolvers.ComputeMaxAbsoluteError(xSeq, xPar, n);

        return CreateEntry("Dense", n, engine.ThreadCount, resSeq.Iterations, tSeq, tPar, maxErr, residualSeq, residualPar);
    }

    private static BenchmarkEntry BenchmarkSparse(
        BlueChannelImage image,
        JacobiSolvers.ParallelJacobiEngine engine,
        int n,
        int bandwidthK,
        int repeats)
    {
        var (a, b) = image.BuildSparseBandedSystem(n, bandwidthK, DominanceFactor);
        using var _a = a;
        using var _b = b;
        using var xSeq = new NativeArray<double>(n);
        using var xPar = new NativeArray<double>(n);

        var resSeq = JacobiSolvers.SolveSparseSequential(a, b, xSeq, Epsilon, MaxIterations);
        var resPar = engine.SolveSparse(a, b, xPar, Epsilon, MaxIterations);

        if (!resSeq.Converged || !resPar.Converged)
            throw new InvalidOperationException($"Jacobi did not converge for sparse N={n}!");

        double[] seqTimes = new double[repeats];
        double[] parTimes = new double[repeats];
        var sw = new Stopwatch();

        for (int r = 0; r < repeats; r++)
        {
            sw.Restart();
            JacobiSolvers.SolveSparseSequential(a, b, xSeq, Epsilon, MaxIterations);
            sw.Stop();
            seqTimes[r] = sw.Elapsed.TotalMilliseconds;

            sw.Restart();
            engine.SolveSparse(a, b, xPar, Epsilon, MaxIterations);
            sw.Stop();
            parTimes[r] = sw.Elapsed.TotalMilliseconds;
        }

        double tSeq = Median(seqTimes);
        double tPar = Median(parTimes);
        double residualSeq = JacobiSolvers.ComputeSparseResidual(a, b, xSeq);
        double residualPar = JacobiSolvers.ComputeSparseResidual(a, b, xPar);
        double maxErr = JacobiSolvers.ComputeMaxAbsoluteError(xSeq, xPar, n);

        return CreateEntry($"Sparse_k{bandwidthK}", n, engine.ThreadCount, resSeq.Iterations, tSeq, tPar, maxErr, residualSeq, residualPar);
    }

    private static BenchmarkEntry CreateEntry(
        string matrixType,
        int n,
        int p,
        int iterations,
        double tSeq,
        double tPar,
        double maxErr,
        double residualSeq,
        double residualPar)
    {
        double speedup = tSeq / tPar;
        double g = (1.0 / speedup - 1.0 / p) / (1.0 - 1.0 / p);
        double gustafson = g + (1.0 - g) * p;
        double effPct = (speedup / p) * 100.0;

        return new BenchmarkEntry(
            matrixType, n, p, iterations,
            tSeq, tPar, speedup, g, gustafson, effPct,
            maxErr, residualSeq, residualPar);
    }

    private static double Median(double[] values)
    {
        Array.Sort(values);
        int mid = values.Length / 2;
        return values.Length % 2 == 1 ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
    }

    private static void PrintHeader()
    {
        Console.WriteLine($"{"N",7} | {"Iter",4} | {"T1 (ms)",10} | {"Tp (ms)",10} | {"S=T1/Tp",7} | {"g (KF)",8} | {"Sp(Gust)",8} | {"Ep (%)",7} | {"dMax",9} | {"||AX-B||",9}");
        Console.WriteLine(new string('-', 104));
    }

    private static void PrintRow(BenchmarkEntry e)
    {
        Console.WriteLine($"{e.Size,7} | {e.Iterations,4} | {e.SeqTimeMs,10:F4} | {e.ParTimeMs,10:F4} | {e.Speedup,7:F4} | {e.KarpFlattG * 100,7:F2}% | {e.GustafsonSpeedup,8:F4} | {e.EfficiencyPercent,6:F2}% | {e.MaxError,9:E2} | {e.ResidualPar,9:E2}");
    }
}
