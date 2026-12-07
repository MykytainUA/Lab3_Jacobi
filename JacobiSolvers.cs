using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Lab3_Jacobi;

public readonly record struct JacobiSolveResult(
    int Iterations,
    bool Converged,
    double FinalStepDiff);

/// <summary>
/// Cache-line padded slot (64 bytes) to eliminate false sharing between threads.
/// </summary>
[StructLayout(LayoutKind.Explicit, Size = 64)]
internal struct PaddedDouble
{
    [FieldOffset(0)]
    public double Value;
}

/// <summary>
/// Sequential and Parallel Jacobi iterative solvers for Dense and Sparse CSR matrices.
/// Uses identical row-level SIMD kernels in both versions for a strictly fair speedup comparison.
/// </summary>
public static unsafe class JacobiSolvers
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double DotProductRange(double* rowPtr, double* xPtr, int start, int end)
    {
        double sum = 0.0;
        int j = start;
        int vecSize = Vector<double>.Count;

        if (Vector.IsHardwareAccelerated && end - start >= vecSize)
        {
            var acc = Vector<double>.Zero;
            int limit = end - vecSize;
            for (; j <= limit; j += vecSize)
            {
                var va = Unsafe.ReadUnaligned<Vector<double>>(rowPtr + j);
                var vx = Unsafe.ReadUnaligned<Vector<double>>(xPtr + j);
                acc += va * vx;
            }
            sum = Vector.Sum(acc);
        }

        for (; j < end; j++)
        {
            sum += rowPtr[j] * xPtr[j];
        }

        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double ComputeDenseRow(double* rowPtr, double* xOld, double bVal, double invDiag, int i, int n)
    {
        double sum = DotProductRange(rowPtr, xOld, 0, i)
                   + DotProductRange(rowPtr, xOld, i + 1, n);
        return (bVal - sum) * invDiag;
    }

    /// <summary>
    /// Sequential Jacobi method for a dense N x N matrix A.
    /// </summary>
    public static JacobiSolveResult SolveDenseSequential(
        NativeArray<double> matrixA,
        NativeArray<double> vectorB,
        NativeArray<double> solutionX,
        int n,
        double epsilon = 1e-10,
        int maxIterations = 10_000)
    {
        using var xBufA = new NativeArray<double>(n, zeroInit: true);
        using var xBufB = new NativeArray<double>(n, zeroInit: false);
        using var invDiagArr = new NativeArray<double>(n, zeroInit: false);

        double* aPtr = matrixA.Pointer;
        double* bPtr = vectorB.Pointer;
        double* invDiag = invDiagArr.Pointer;

        for (int i = 0; i < n; i++)
        {
            double d = aPtr[i * n + i];
            if (Math.Abs(d) < 1e-15)
                throw new InvalidOperationException($"Zero diagonal element at row {i}.");
            invDiag[i] = 1.0 / d;
        }

        double* xOld = xBufA.Pointer;
        double* xNew = xBufB.Pointer;

        int iter = 0;
        double maxDiff = double.MaxValue;
        bool converged = false;

        for (iter = 1; iter <= maxIterations; iter++)
        {
            maxDiff = 0.0;
            for (int i = 0; i < n; i++)
            {
                double* rowPtr = aPtr + i * n;
                double val = ComputeDenseRow(rowPtr, xOld, bPtr[i], invDiag[i], i, n);
                xNew[i] = val;

                double diff = Math.Abs(val - xOld[i]);
                if (diff > maxDiff) maxDiff = diff;
            }

            // O(1) pointer swap
            double* tmp = xOld;
            xOld = xNew;
            xNew = tmp;

            if (maxDiff < epsilon)
            {
                converged = true;
                break;
            }
        }

        Buffer.MemoryCopy(xOld, solutionX.Pointer, (long)n * sizeof(double), (long)n * sizeof(double));
        return new JacobiSolveResult(converged ? iter : maxIterations, converged, maxDiff);
    }

    /// <summary>
    /// Sequential Jacobi method for a sparse CSR matrix A.
    /// </summary>
    public static JacobiSolveResult SolveSparseSequential(
        SparseCsrMatrix matrixA,
        NativeArray<double> vectorB,
        NativeArray<double> solutionX,
        double epsilon = 1e-10,
        int maxIterations = 10_000)
    {
        int n = matrixA.N;
        using var xBufA = new NativeArray<double>(n, zeroInit: true);
        using var xBufB = new NativeArray<double>(n, zeroInit: false);
        using var invDiagArr = new NativeArray<double>(n, zeroInit: false);

        int* rowPtr = matrixA.RowPtr.Pointer;
        int* colIdx = matrixA.ColIndices.Pointer;
        double* values = matrixA.Values.Pointer;
        double* diag = matrixA.Diagonal.Pointer;
        double* bPtr = vectorB.Pointer;
        double* invDiag = invDiagArr.Pointer;

        for (int i = 0; i < n; i++)
        {
            double d = diag[i];
            if (Math.Abs(d) < 1e-15)
                throw new InvalidOperationException($"Zero diagonal element at row {i}.");
            invDiag[i] = 1.0 / d;
        }

        double* xOld = xBufA.Pointer;
        double* xNew = xBufB.Pointer;

        int iter = 0;
        double maxDiff = double.MaxValue;
        bool converged = false;

        for (iter = 1; iter <= maxIterations; iter++)
        {
            maxDiff = 0.0;
            for (int i = 0; i < n; i++)
            {
                int start = rowPtr[i];
                int end = rowPtr[i + 1];
                double sum = 0.0;

                for (int idx = start; idx < end; idx++)
                {
                    int col = colIdx[idx];
                    if (col != i)
                        sum += values[idx] * xOld[col];
                }

                double val = (bPtr[i] - sum) * invDiag[i];
                xNew[i] = val;

                double diff = Math.Abs(val - xOld[i]);
                if (diff > maxDiff) maxDiff = diff;
            }

            double* tmp = xOld;
            xOld = xNew;
            xNew = tmp;

            if (maxDiff < epsilon)
            {
                converged = true;
                break;
            }
        }

        Buffer.MemoryCopy(xOld, solutionX.Pointer, (long)n * sizeof(double), (long)n * sizeof(double));
        return new JacobiSolveResult(converged ? iter : maxIterations, converged, maxDiff);
    }

    public static double ComputeDenseResidual(NativeArray<double> matrixA, NativeArray<double> vectorB, NativeArray<double> x, int n)
    {
        double* aPtr = matrixA.Pointer;
        double* bPtr = vectorB.Pointer;
        double* xPtr = x.Pointer;
        double maxRes = 0.0;

        for (int i = 0; i < n; i++)
        {
            double ax = DotProductRange(aPtr + i * n, xPtr, 0, n);
            double res = Math.Abs(ax - bPtr[i]);
            if (res > maxRes) maxRes = res;
        }
        return maxRes;
    }

    public static double ComputeSparseResidual(SparseCsrMatrix matrixA, NativeArray<double> vectorB, NativeArray<double> x)
    {
        int n = matrixA.N;
        int* rowPtr = matrixA.RowPtr.Pointer;
        int* colIdx = matrixA.ColIndices.Pointer;
        double* values = matrixA.Values.Pointer;
        double* bPtr = vectorB.Pointer;
        double* xPtr = x.Pointer;
        double maxRes = 0.0;

        for (int i = 0; i < n; i++)
        {
            double ax = 0.0;
            for (int idx = rowPtr[i]; idx < rowPtr[i + 1]; idx++)
                ax += values[idx] * xPtr[colIdx[idx]];

            double res = Math.Abs(ax - bPtr[i]);
            if (res > maxRes) maxRes = res;
        }
        return maxRes;
    }

    public static double ComputeMaxAbsoluteError(NativeArray<double> xSeq, NativeArray<double> xPar, int n)
    {
        double* pSeq = xSeq.Pointer;
        double* pPar = xPar.Pointer;
        double maxErr = 0.0;
        for (int i = 0; i < n; i++)
        {
            double err = Math.Abs(pSeq[i] - pPar[i]);
            if (err > maxErr) maxErr = err;
        }
        return maxErr;
    }

    /// <summary>
    /// Persistent multi-threaded Jacobi engine with block row decomposition and
    /// single sense-reversing spin-barrier per iteration (eliminates thread creation overhead).
    /// </summary>
    public sealed class ParallelJacobiEngine : IDisposable
    {
        private enum JobMode { None, Dense, Sparse, Shutdown }

        private readonly int _threadCount;
        private readonly Thread[] _workers;
        private readonly PaddedDouble[] _localErrors;

        // Dispatch state
        private int _dispatchGen;
        private JobMode _mode;
        private volatile bool _disposed;

        // Shared problem pointers
        private int _n;
        private double _epsilon;
        private int _maxIterations;
        private double* _denseA;
        private int* _csrRowPtr;
        private int* _csrColIdx;
        private double* _csrValues;
        private double* _bPtr;
        private double* _invDiag;
        private double* _xOld;
        private double* _xNew;

        // Monotonic barrier state (never resets between jobs, eliminating ABA/sense-reset race)
        private int _barrierRemaining;
        private int _barrierEpoch;
        private int _workersActive;
        private int _currentIter;
        private volatile bool _done;
        private volatile bool _converged;
        private double _finalMaxDiff;

        // Precomputed block ranges per thread
        private readonly int[] _rowStarts;
        private readonly int[] _rowEnds;

        public int ThreadCount => _threadCount;

        public ParallelJacobiEngine(int threadCount)
        {
            if (threadCount < 1)
                throw new ArgumentOutOfRangeException(nameof(threadCount));

            _threadCount = threadCount;
            _localErrors = new PaddedDouble[threadCount];
            _rowStarts = new int[threadCount];
            _rowEnds = new int[threadCount];

            // Main thread acts as worker 0; spawn (p - 1) dedicated background workers
            _workers = new Thread[threadCount - 1];
            for (int r = 1; r < threadCount; r++)
            {
                int workerId = r;
                var t = new Thread(() => WorkerLoop(workerId))
                {
                    IsBackground = true,
                    Priority = ThreadPriority.Normal,
                    Name = $"JacobiWorker_{workerId}"
                };
                _workers[r - 1] = t;
                t.Start();
            }
        }

        private void ComputeBlockRanges(int n)
        {
            // Coarse-grained block row distribution:
            // m_r = floor(n / p) + 1 if r < n % p, else floor(n / p)
            int baseCount = n / _threadCount;
            int remainder = n % _threadCount;
            int offset = 0;
            for (int r = 0; r < _threadCount; r++)
            {
                int count = baseCount + (r < remainder ? 1 : 0);
                _rowStarts[r] = offset;
                offset += count;
                _rowEnds[r] = offset;
            }
        }

        public JacobiSolveResult SolveDense(
            NativeArray<double> matrixA,
            NativeArray<double> vectorB,
            NativeArray<double> solutionX,
            int n,
            double epsilon = 1e-10,
            int maxIterations = 10_000)
        {
            using var xBufA = new NativeArray<double>(n, zeroInit: true);
            using var xBufB = new NativeArray<double>(n, zeroInit: false);
            using var invDiagArr = new NativeArray<double>(n, zeroInit: false);

            double* aPtr = matrixA.Pointer;
            double* invDiag = invDiagArr.Pointer;
            for (int i = 0; i < n; i++)
            {
                double d = aPtr[i * n + i];
                if (Math.Abs(d) < 1e-15)
                    throw new InvalidOperationException($"Zero diagonal element at row {i}.");
                invDiag[i] = 1.0 / d;
            }

            _n = n;
            _epsilon = epsilon;
            _maxIterations = maxIterations;
            _denseA = aPtr;
            _bPtr = vectorB.Pointer;
            _invDiag = invDiag;
            _xOld = xBufA.Pointer;
            _xNew = xBufB.Pointer;

            ComputeBlockRanges(n);
            RunDispatchedJob(JobMode.Dense);

            Buffer.MemoryCopy(_xOld, solutionX.Pointer, (long)n * sizeof(double), (long)n * sizeof(double));
            return new JacobiSolveResult(_currentIter, _converged, _finalMaxDiff);
        }

        public JacobiSolveResult SolveSparse(
            SparseCsrMatrix matrixA,
            NativeArray<double> vectorB,
            NativeArray<double> solutionX,
            double epsilon = 1e-10,
            int maxIterations = 10_000)
        {
            int n = matrixA.N;
            using var xBufA = new NativeArray<double>(n, zeroInit: true);
            using var xBufB = new NativeArray<double>(n, zeroInit: false);
            using var invDiagArr = new NativeArray<double>(n, zeroInit: false);

            double* diag = matrixA.Diagonal.Pointer;
            double* invDiag = invDiagArr.Pointer;
            for (int i = 0; i < n; i++)
            {
                double d = diag[i];
                if (Math.Abs(d) < 1e-15)
                    throw new InvalidOperationException($"Zero diagonal element at row {i}.");
                invDiag[i] = 1.0 / d;
            }

            _n = n;
            _epsilon = epsilon;
            _maxIterations = maxIterations;
            _csrRowPtr = matrixA.RowPtr.Pointer;
            _csrColIdx = matrixA.ColIndices.Pointer;
            _csrValues = matrixA.Values.Pointer;
            _bPtr = vectorB.Pointer;
            _invDiag = invDiag;
            _xOld = xBufA.Pointer;
            _xNew = xBufB.Pointer;

            ComputeBlockRanges(n);
            RunDispatchedJob(JobMode.Sparse);

            Buffer.MemoryCopy(_xOld, solutionX.Pointer, (long)n * sizeof(double), (long)n * sizeof(double));
            return new JacobiSolveResult(_currentIter, _converged, _finalMaxDiff);
        }

        private void RunDispatchedJob(JobMode mode)
        {
            _barrierRemaining = _threadCount;
            _workersActive = _threadCount - 1;
            _currentIter = 0;
            _done = false;
            _converged = false;
            _finalMaxDiff = double.MaxValue;
            _mode = mode;

            int startEpoch = Volatile.Read(ref _barrierEpoch);

            // Wake workers with a single atomic increment
            Interlocked.Increment(ref _dispatchGen);

            // Main thread participates as worker 0
            ExecuteJob(0, mode, startEpoch);

            // Ensure all background workers have cleanly exited ExecuteJob before buffers are disposed/reused
            var spinner = new SpinWait();
            while (Volatile.Read(ref _workersActive) != 0)
            {
                spinner.SpinOnce(-1);
            }
        }

        private void WorkerLoop(int workerId)
        {
            int lastGen = 0;
            var spinner = new SpinWait();

            while (true)
            {
                int currentGen = Volatile.Read(ref _dispatchGen);
                if (currentGen == lastGen)
                {
                    spinner.SpinOnce(-1);
                    continue;
                }

                spinner.Reset();
                lastGen = currentGen;
                JobMode mode = _mode;
                if (mode == JobMode.Shutdown)
                    return;

                int startEpoch = Volatile.Read(ref _barrierEpoch);
                ExecuteJob(workerId, mode, startEpoch);
                Interlocked.Decrement(ref _workersActive);
            }
        }

        private void ExecuteJob(int workerId, JobMode mode, int localEpoch)
        {
            int startRow = _rowStarts[workerId];
            int endRow = _rowEnds[workerId];
            int n = _n;
            double* bPtr = _bPtr;
            double* invDiag = _invDiag;

            if (mode == JobMode.Dense)
            {
                double* aPtr = _denseA;
                while (true)
                {
                    double* xOld = _xOld;
                    double* xNew = _xNew;
                    double localMax = 0.0;

                    for (int i = startRow; i < endRow; i++)
                    {
                        double val = ComputeDenseRow(aPtr + i * n, xOld, bPtr[i], invDiag[i], i, n);
                        xNew[i] = val;
                        double diff = Math.Abs(val - xOld[i]);
                        if (diff > localMax) localMax = diff;
                    }

                    _localErrors[workerId].Value = localMax;
                    if (BarrierAndCheckDone(ref localEpoch))
                        break;
                }
            }
            else if (mode == JobMode.Sparse)
            {
                int* rowPtr = _csrRowPtr;
                int* colIdx = _csrColIdx;
                double* values = _csrValues;

                while (true)
                {
                    double* xOld = _xOld;
                    double* xNew = _xNew;
                    double localMax = 0.0;

                    for (int i = startRow; i < endRow; i++)
                    {
                        int s = rowPtr[i];
                        int e = rowPtr[i + 1];
                        double sum = 0.0;

                        for (int idx = s; idx < e; idx++)
                        {
                            int col = colIdx[idx];
                            if (col != i)
                                sum += values[idx] * xOld[col];
                        }

                        double val = (bPtr[i] - sum) * invDiag[i];
                        xNew[i] = val;
                        double diff = Math.Abs(val - xOld[i]);
                        if (diff > localMax) localMax = diff;
                    }

                    _localErrors[workerId].Value = localMax;
                    if (BarrierAndCheckDone(ref localEpoch))
                        break;
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private bool BarrierAndCheckDone(ref int localEpoch)
        {
            int targetEpoch = localEpoch + 1;
            localEpoch = targetEpoch;

            if (Interlocked.Decrement(ref _barrierRemaining) == 0)
            {
                // Last thread to arrive performs O(p) max-error reduction and O(1) pointer swap
                double globalMax = 0.0;
                for (int r = 0; r < _threadCount; r++)
                {
                    double err = _localErrors[r].Value;
                    if (err > globalMax) globalMax = err;
                }

                double* tmp = _xOld;
                _xOld = _xNew;
                _xNew = tmp;

                _currentIter++;
                _finalMaxDiff = globalMax;

                if (globalMax < _epsilon)
                {
                    _converged = true;
                    _done = true;
                }
                else if (_currentIter >= _maxIterations)
                {
                    _converged = false;
                    _done = true;
                }

                _barrierRemaining = _threadCount;
                Volatile.Write(ref _barrierEpoch, targetEpoch);
            }
            else
            {
                var spinner = new SpinWait();
                while (Volatile.Read(ref _barrierEpoch) < targetEpoch)
                {
                    spinner.SpinOnce(-1);
                }
            }

            return _done;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _mode = JobMode.Shutdown;
            Interlocked.Increment(ref _dispatchGen);
            foreach (var w in _workers)
            {
                if (w.IsAlive) w.Join(1000);
            }
        }
    }
}
