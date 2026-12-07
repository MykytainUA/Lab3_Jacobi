namespace Lab3_Jacobi;

public sealed class BlueChannelImage
{
    public int Width { get; }
    public int Height { get; }
    public byte[] Blue { get; }

    private BlueChannelImage(int width, int height, byte[] blue)
    {
        Width = width;
        Height = height;
        Blue = blue;
    }

    /// <summary>
    /// Reads 24-bit or 32-bit uncompressed BMP and extracts the blue channel (byte 0 of BGR/BGRA).
    /// </summary>
    public static BlueChannelImage LoadFromBmp(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        using var br = new BinaryReader(fs);

        ushort signature = br.ReadUInt16();
        if (signature != 0x4D42) // "BM"
            throw new InvalidDataException("Unsupported file format. Expected uncompressed BMP.");

        br.ReadUInt32(); // file size
        br.ReadUInt32(); // reserved
        uint dataOffset = br.ReadUInt32();

        uint headerSize = br.ReadUInt32();
        if (headerSize < 40)
            throw new InvalidDataException("Unsupported BMP DIB header.");

        int width = br.ReadInt32();
        int rawHeight = br.ReadInt32();
        bool topDown = rawHeight < 0;
        int height = Math.Abs(rawHeight);

        br.ReadUInt16(); // planes
        ushort bitsPerPixel = br.ReadUInt16();
        uint compression = br.ReadUInt32();

        if (compression != 0 || (bitsPerPixel != 24 && bitsPerPixel != 32))
            throw new InvalidDataException($"Expected 24-bit or 32-bit uncompressed BMP, got {bitsPerPixel}-bit compression={compression}.");

        int bytesPerPixel = bitsPerPixel / 8;
        int stride = ((width * bytesPerPixel) + 3) & ~3;

        byte[] blue = new byte[width * height];
        byte[] rowBuf = new byte[stride];

        fs.Seek(dataOffset, SeekOrigin.Begin);
        for (int row = 0; row < height; row++)
        {
            int read = fs.Read(rowBuf, 0, stride);
            if (read < width * bytesPerPixel)
                throw new EndOfStreamException("Unexpected end of BMP pixel data.");

            int dstY = topDown ? row : (height - 1 - row);
            int dstOffset = dstY * width;

            for (int x = 0; x < width; x++)
            {
                blue[dstOffset + x] = rowBuf[x * bytesPerPixel]; // B channel in BGR
            }
        }

        return new BlueChannelImage(width, height, blue);
    }

    public byte GetPixel(int row, int col)
    {
        int y = row % Height;
        int x = col % Width;
        return Blue[y * Width + x];
    }

    /// <summary>
    /// Builds a dense N x N system A*X = B from the image blue channel.
    /// Enforces strict diagonal dominance: a_ii = dominanceFactor * sum(|a_ij|, j != i) + blue(i,i) + 1.0
    /// so that the Jacobi method is guaranteed to converge (||B||_inf < 1).
    /// </summary>
    public (NativeArray<double> A, NativeArray<double> B) BuildDenseSystem(int n, double dominanceFactor = 1.05)
    {
        var a = new NativeArray<double>(n * n);
        var b = new NativeArray<double>(n);

        var aSpan = a.AsSpan();
        var bSpan = b.AsSpan();

        for (int i = 0; i < n; i++)
        {
            double offDiagSum = 0.0;
            int rowOffset = i * n;

            for (int j = 0; j < n; j++)
            {
                if (i == j) continue;
                // Blue channel value in [1..255], alternating sign for realistic non-trivial structure
                double val = (GetPixel(i, j) + 1.0) / 256.0;
                if (((i + j) & 1) == 1) val = -val;
                aSpan[rowOffset + j] = val;
                offDiagSum += Math.Abs(val);
            }

            double diagPixel = (GetPixel(i, i) + 1.0) / 256.0;
            aSpan[rowOffset + i] = dominanceFactor * offDiagSum + diagPixel + 1.0;

            // Right-hand side vector B from the blue channel
            bSpan[i] = (GetPixel(i, (n + i) % Width) + 1.0) / 256.0 * 10.0;
        }

        return (a, b);
    }

    /// <summary>
    /// Builds a sparse k-diagonal (banded) N x N system in CSR format from the image blue channel
    /// with strict diagonal dominance.
    /// </summary>
    public (SparseCsrMatrix A, NativeArray<double> B) BuildSparseBandedSystem(int n, int bandwidthK = 3, double dominanceFactor = 1.05)
    {
        if (bandwidthK < 3 || bandwidthK % 2 == 0)
            throw new ArgumentException("Bandwidth k must be an odd integer >= 3.", nameof(bandwidthK));

        int halfBand = bandwidthK / 2;

        // First count total non-zeros
        int totalNnz = 0;
        for (int i = 0; i < n; i++)
        {
            int jStart = Math.Max(0, i - halfBand);
            int jEnd = Math.Min(n - 1, i + halfBand);
            totalNnz += (jEnd - jStart + 1);
        }

        var rowPtr = new NativeArray<int>(n + 1);
        var colIndices = new NativeArray<int>(totalNnz);
        var values = new NativeArray<double>(totalNnz);
        var diag = new NativeArray<double>(n);
        var b = new NativeArray<double>(n);

        var rowPtrSpan = rowPtr.AsSpan();
        var colSpan = colIndices.AsSpan();
        var valSpan = values.AsSpan();
        var diagSpan = diag.AsSpan();
        var bSpan = b.AsSpan();

        int pos = 0;
        for (int i = 0; i < n; i++)
        {
            rowPtrSpan[i] = pos;
            int jStart = Math.Max(0, i - halfBand);
            int jEnd = Math.Min(n - 1, i + halfBand);

            double offDiagSum = 0.0;
            int diagPos = -1;

            for (int j = jStart; j <= jEnd; j++)
            {
                colSpan[pos] = j;
                if (j == i)
                {
                    diagPos = pos;
                    valSpan[pos] = 0.0;
                }
                else
                {
                    double val = (GetPixel(i, j) + 1.0) / 256.0;
                    if (((i + j) & 1) == 1) val = -val;
                    valSpan[pos] = val;
                    offDiagSum += Math.Abs(val);
                }
                pos++;
            }

            double diagPixel = (GetPixel(i, i) + 1.0) / 256.0;
            double dVal = dominanceFactor * offDiagSum + diagPixel + 0.5;
            valSpan[diagPos] = dVal;
            diagSpan[i] = dVal;

            bSpan[i] = (GetPixel(i, (n + i) % Width) + 1.0) / 256.0 * 10.0;
        }
        rowPtrSpan[n] = pos;

        return (new SparseCsrMatrix(n, totalNnz, rowPtr, colIndices, values, diag), b);
    }
}

public sealed class SparseCsrMatrix : IDisposable
{
    public int N { get; }
    public int NonZeroCount { get; }
    public NativeArray<int> RowPtr { get; }
    public NativeArray<int> ColIndices { get; }
    public NativeArray<double> Values { get; }
    public NativeArray<double> Diagonal { get; }

    public SparseCsrMatrix(
        int n,
        int nonZeroCount,
        NativeArray<int> rowPtr,
        NativeArray<int> colIndices,
        NativeArray<double> values,
        NativeArray<double> diagonal)
    {
        N = n;
        NonZeroCount = nonZeroCount;
        RowPtr = rowPtr;
        ColIndices = colIndices;
        Values = values;
        Diagonal = diagonal;
    }

    public void Dispose()
    {
        RowPtr.Dispose();
        ColIndices.Dispose();
        Values.Dispose();
        Diagonal.Dispose();
    }
}
