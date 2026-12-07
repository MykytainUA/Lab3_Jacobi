import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Polygon

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = os.path.join("Lab3_Jacobi", "diagrams")
os.makedirs(OUT_DIR, exist_ok=True)


def draw_terminal(ax, cx, cy, w, h, text, fontsize=9):
    box = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=f"round,pad=0,rounding_size={h/2}",
        facecolor="white", edgecolor="black", linewidth=1.2, zorder=3
    )
    ax.add_patch(box)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, fontweight="bold", zorder=4)


def draw_rect(ax, cx, cy, w, h, text, fontsize=8.3, bold=False, facecolor="white"):
    box = patches.Rectangle(
        (cx - w / 2, cy - h / 2), w, h,
        facecolor=facecolor, edgecolor="black", linewidth=1.2, zorder=3
    )
    ax.add_patch(box)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize,
            fontweight="bold" if bold else "normal", linespacing=1.25, zorder=4)


def draw_io(ax, cx, cy, w, h, text, fontsize=8.3):
    skew = 0.25
    pts = [
        (cx - w / 2 + skew, cy + h / 2),
        (cx + w / 2 + skew, cy + h / 2),
        (cx + w / 2 - skew, cy - h / 2),
        (cx - w / 2 - skew, cy - h / 2),
    ]
    poly = Polygon(pts, closed=True, facecolor="white", edgecolor="black", linewidth=1.2, zorder=3)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, linespacing=1.25, zorder=4)


def draw_diamond(ax, cx, cy, w, h, text, fontsize=8.2):
    pts = [
        (cx, cy + h / 2),
        (cx + w / 2, cy),
        (cx, cy - h / 2),
        (cx - w / 2, cy),
    ]
    poly = Polygon(pts, closed=True, facecolor="white", edgecolor="black", linewidth=1.2, zorder=3)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, linespacing=1.2, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1, mutation_scale=11, shrinkA=0, shrinkB=0),
        zorder=2
    )


def draw_polyline_arrow(ax, points):
    for i in range(len(points) - 2):
        x1, y1 = points[i]
        x2, y2 = points[i + 1]
        ax.plot([x1, x2], [y1, y2], color="black", lw=1.1, zorder=2)
    draw_arrow(ax, points[-2][0], points[-2][1], points[-1][0], points[-1][1])


def create_seq_flowchart():
    fig, ax = plt.subplots(figsize=(9.2, 13.0), dpi=300)
    ax.set_xlim(-0.8, 10.6)
    ax.set_ylim(-0.2, 16.0)
    ax.axis("off")

    cx = 5.2

    # 1. Start
    draw_terminal(ax, cx, 15.3, 2.6, 0.58, "Початок")
    draw_arrow(ax, cx, 15.01, cx, 14.55)

    # 2. Input
    draw_io(ax, cx, 14.05, 6.2, 1.0,
            "Зчитування матриці A (N×N або CSR) та вектора B (N)\n"
            "із синього каналу зображення у NativeArray / Span;\n"
            "задання точності ε та ліміту ітерацій maxIter")
    draw_arrow(ax, cx, 13.55, cx, 13.05)

    # 3. Diagonal check
    draw_diamond(ax, cx, 12.35, 4.4, 1.4,
                 "Усі діагональні елементи\nненульові (|A[i, i]| ≥ 10⁻¹⁵)?")
    # No -> Error
    draw_arrow(ax, cx + 2.2, 12.35, 8.6, 12.35)
    ax.text(7.95, 12.52, "Ні", fontsize=8.5, fontweight="bold")
    draw_rect(ax, 9.45, 12.35, 1.7, 0.95, "Виключення:\nнульовий\nдіагональний\nелемент", fontsize=7.6)
    # Yes -> Precompute
    draw_arrow(ax, cx, 11.65, cx, 11.15)
    ax.text(cx + 0.15, 11.35, "Так", fontsize=8.5, fontweight="bold")

    # 4. Init
    draw_rect(ax, cx, 10.55, 6.2, 1.2,
              "Попередній розрахунок invDiag[i] = 1 / A[i, i] (i = 0..N-1);\n"
              "ініціалізація буферів xOld[i] = 0, xNew[N];\n"
              "iter = 1")
    draw_arrow(ax, cx, 9.95, cx, 9.35)

    # 5. Outer loop condition
    draw_diamond(ax, cx, 8.75, 4.2, 1.2, "iter ≤ maxIter?")
    draw_arrow(ax, cx, 8.15, cx, 7.65)
    ax.text(cx + 0.15, 7.85, "Так", fontsize=8.5, fontweight="bold")

    # 6. Init inner loop
    draw_rect(ax, cx, 7.25, 4.8, 0.8, "maxDiff = 0.0;  i = 0")
    draw_arrow(ax, cx, 6.85, cx, 6.35)

    # 7. Inner loop check
    draw_diamond(ax, cx, 5.75, 4.0, 1.2, "Усі рядки оброблено\n(i = N)?")
    draw_arrow(ax, cx, 5.15, cx, 4.65)
    ax.text(cx + 0.15, 4.85, "Ні", fontsize=8.5, fontweight="bold")

    # 8. Row computation
    draw_rect(ax, cx, 4.0, 6.0, 1.3,
              "Обчислення скалярного добутку рядка i (SIMD Vector<double>):\n"
              "sum = Σ (j ≠ i) A[i, j] · xOld[j]\n"
              "xNew[i] = (B[i] - sum) · invDiag[i]\n"
              "maxDiff = max(maxDiff, |xNew[i] - xOld[i]|)")

    # Inner loop back arrow (clean left channel at x = 1.35, box does not touch main rect x=2.2)
    draw_polyline_arrow(ax, [
        (cx, 3.35), (cx, 3.05), (1.35, 3.05), (1.35, 5.75), (cx - 2.0, 5.75)
    ])
    draw_rect(ax, 1.35, 4.4, 1.3, 0.55, "i = i + 1", fontsize=8.2)

    # Inner loop exit (Yes -> right)
    draw_polyline_arrow(ax, [
        (cx + 2.0, 5.75), (8.95, 5.75), (8.95, 2.55), (cx + 2.9, 2.55)
    ])
    ax.text(7.6, 5.9, "Так", fontsize=8.5, fontweight="bold")

    # 9. Pointer swap
    draw_rect(ax, cx, 2.55, 5.8, 0.72, "Обмін вказівників за O(1):  swap(xOld, xNew)")
    draw_arrow(ax, cx, 2.19, cx, 1.85)

    # 10. Stopping condition
    draw_diamond(ax, cx, 1.25, 4.4, 1.2, "Критерій зупинки:\nmaxDiff < ε?")

    # Not converged -> outer loop back (clean far-left channel at x = 0.05)
    draw_polyline_arrow(ax, [
        (cx - 2.2, 1.25), (0.05, 1.25), (0.05, 8.75), (cx - 2.1, 8.75)
    ])
    ax.text(2.15, 1.4, "Ні", fontsize=8.5, fontweight="bold")
    draw_rect(ax, 0.05, 7.1, 1.4, 0.65, "iter =\niter + 1", fontsize=7.9)

    # Converged -> Final output
    draw_arrow(ax, cx + 2.2, 1.25, 7.95, 1.25)
    ax.text(7.5, 1.4, "Так", fontsize=8.5, fontweight="bold")

    # Outer loop "No" (maxIter exceeded) connects to Final output
    draw_polyline_arrow(ax, [
        (cx + 2.1, 8.75), (9.95, 8.75), (9.95, 1.25), (9.8, 1.25)
    ])
    ax.text(7.8, 8.92, "Ні (ліміт)", fontsize=8.0, fontweight="bold")

    draw_rect(ax, 8.88, 1.25, 1.85, 1.05,
              "Копіювання xOld\nу вектор X та\nфіксація часу T₁", fontsize=7.8)
    draw_arrow(ax, 8.88, 0.725, 8.88, 0.48)
    draw_terminal(ax, 8.88, 0.25, 1.7, 0.44, "Кінець", fontsize=8.5)

    # Error box connects to End
    draw_polyline_arrow(ax, [(9.45, 11.875), (10.3, 11.875), (10.3, 0.25), (9.73, 0.25)])

    plt.tight_layout(pad=0.3)
    path = os.path.join(OUT_DIR, "fig1_seq_jacobi_flowchart.png")
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", path)


def create_par_flowchart():
    fig, ax = plt.subplots(figsize=(10.6, 13.8), dpi=300)
    ax.set_xlim(-0.2, 12.2)
    ax.set_ylim(-0.35, 16.5)
    ax.axis("off")

    cx = 6.0

    # 1. Start
    draw_terminal(ax, cx, 16.05, 2.8, 0.54, "Початок")
    draw_arrow(ax, cx, 15.78, cx, 15.32)

    # 2. Input & Init
    draw_io(ax, cx, 14.78, 8.4, 1.08,
            "Зчитування матриці A (N×N або CSR) та вектора B (N) із синього каналу зображення у NativeArray / Span;\n"
            "завчасне створення (p - 1) фонових потоків-виконавців + головний потік (Worker 0);\n"
            "попередній розрахунок invDiag[i] = 1 / A[i, i] та ініціалізація xOld = 0")
    draw_arrow(ax, cx, 14.24, cx, 13.8)

    # 3. Block Decomposition
    draw_rect(ax, cx, 13.15, 8.8, 1.3,
              "Великоблочний розподіл рядків матриці між p потоками:\n"
              "mᵣ = ⌊N / p⌋ + 1 (якщо r < N mod p) або ⌊N / p⌋ (інакше);\n"
              "виділення кеш-вирівняного масиву PaddedDouble[p] (64 байти/слот) без false sharing;\n"
              "атомарний запуск ітераційного завдання (Interlocked.Increment(_dispatchGen))")
    draw_arrow(ax, cx, 12.5, cx, 12.05)

    # Dashed frame around parallel iteration layer (title neatly above split bar)
    layer_box = patches.Rectangle(
        (0.45, 7.05), 11.1, 4.95,
        facecolor="#F9FAFB", edgecolor="#555555", linewidth=1.0, linestyle="--", zorder=0
    )
    ax.add_patch(layer_box)
    ax.text(6.0, 12.14, "Паралельний ярус k (ширина ЯПФ W = N, p потоків працюють одночасно без блокувань)",
            ha="center", va="bottom", fontsize=8.3, style="italic", color="#222222",
            bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"), zorder=5)

    # Horizontal split bar to parallel workers
    ax.plot([2.2, 9.8], [11.68, 11.68], color="black", lw=1.4, zorder=2)
    draw_arrow(ax, cx, 12.05, cx, 11.68)
    draw_arrow(ax, 2.2, 11.68, 2.2, 11.2)
    draw_arrow(ax, 6.0, 11.68, 6.0, 11.2)
    draw_arrow(ax, 9.8, 11.68, 9.8, 11.2)

    # Worker 0
    draw_rect(ax, 2.2, 9.6, 3.1, 3.15,
              "Потік 0 (головний)\n"
              "Діапазон: [start₀ .. end₀)\n\n"
              "localMax₀ = 0\n"
              "Для i ∈ [start₀, end₀):\n"
              "  sum = Σ (j≠i) A[i,j]·xOld[j]\n"
              "  xNew[i] = (B[i]-sum)·invDiag[i]\n"
              "  localMax₀ = max(|xNew-xOld|)\n\n"
              "localErrors[0] = localMax₀",
              fontsize=7.6)

    # Worker r
    draw_rect(ax, 6.0, 9.6, 3.1, 3.15,
              "Потік r (r = 1 .. p-2)\n"
              "Діапазон: [startᵣ .. endᵣ)\n\n"
              "localMaxᵣ = 0\n"
              "Для i ∈ [startᵣ, endᵣ):\n"
              "  sum = Σ (j≠i) A[i,j]·xOld[j]\n"
              "  xNew[i] = (B[i]-sum)·invDiag[i]\n"
              "  localMaxᵣ = max(|xNew-xOld|)\n\n"
              "localErrors[r] = localMaxᵣ",
              fontsize=7.6)

    # Worker p-1
    draw_rect(ax, 9.8, 9.6, 3.1, 3.15,
              "Потік p-1\n"
              "Діапазон: [startₚ₋₁ .. N)\n\n"
              "localMaxₚ₋₁ = 0\n"
              "Для i ∈ [startₚ₋₁, N):\n"
              "  sum = Σ (j≠i) A[i,j]·xOld[j]\n"
              "  xNew[i] = (B[i]-sum)·invDiag[i]\n"
              "  localMaxₚ₋₁ = max(|xNew-xOld|)\n\n"
              "localErrors[p-1] = localMaxₚ₋₁",
              fontsize=7.6)

    # Arrows down to barrier bar
    draw_arrow(ax, 2.2, 8.025, 2.2, 7.3)
    draw_arrow(ax, 6.0, 8.025, 6.0, 7.3)
    draw_arrow(ax, 9.8, 8.025, 9.8, 7.3)
    ax.plot([2.2, 9.8], [7.3, 7.3], color="black", lw=1.4, zorder=2)
    draw_arrow(ax, cx, 7.3, cx, 6.65)

    # 4. Monotonic Spin-Barrier
    draw_rect(ax, cx, 6.0, 8.6, 1.3,
              "Між’ярусна синхронізація: єдиний монотонний Spin-бар’єр (BarrierAndCheckDone)\n"
              "• Атомарний декремент лічильника: Interlocked.Decrement(ref _barrierRemaining)\n"
              "• Перші (p - 1) потоків очікують через SpinWait збільшення епохи _barrierEpoch",
              fontsize=8.1, facecolor="#F3F4F6")
    draw_arrow(ax, cx, 5.35, cx, 4.9)

    # 5. Last thread arrival action
    draw_rect(ax, cx, 4.15, 8.6, 1.5,
              "Дії останнього потоку на бар’єрі (послідовна фаза O(p)):\n"
              "1) Редукція глобальної похибки: globalMax = max (0 ≤ r < p) localErrors[r]\n"
              "2) Обмін вказівників без копіювання: swap(xOld, xNew);  iter = iter + 1\n"
              "3) Перевірка умови завершення та оновлення _barrierEpoch (звільнення всіх потоків)",
              fontsize=8.1)
    draw_arrow(ax, cx, 3.4, cx, 2.95)

    # 6. Decision: Converged?
    draw_diamond(ax, cx, 2.35, 5.2, 1.2,
                 "globalMax < ε  або\niter ≥ maxIter?")

    # No -> loop back to parallel layer split bar
    draw_polyline_arrow(ax, [
        (cx - 2.6, 2.35), (0.12, 2.35), (0.12, 11.68), (2.2, 11.68)
    ])
    ax.text(1.4, 2.52, "Ні (перехід до ярусу k + 1)", fontsize=8.3, fontweight="bold")

    # Yes -> Final metrics
    draw_arrow(ax, cx, 1.75, cx, 1.35)
    ax.text(cx + 0.15, 1.5, "Так", fontsize=8.5, fontweight="bold")

    draw_rect(ax, cx, 0.9, 8.6, 0.9,
              "Копіювання вектора розв’язку X, фіксація часу Tₚ та обчислення показників:\n"
              "S = T₁ / Tₚ,  g = (1/S - 1/p)/(1 - 1/p),  Sₚ = g + (1 - g)p,  Eₚ = (S / p) · 100%,  Δmax,  ||AX - B||∞",
              fontsize=8.0)
    draw_arrow(ax, cx, 0.45, cx, 0.25)
    draw_terminal(ax, cx, 0.0, 2.6, 0.48, "Кінець", fontsize=8.8)

    plt.tight_layout(pad=0.3)
    path = os.path.join(OUT_DIR, "fig2_par_jacobi_flowchart.png")
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", path)


def create_charts():
    with open(os.path.join("Lab3_Jacobi", "results", "benchmark_results.json"), "r", encoding="utf-8") as f:
        data = json.load(f)

    dense_p16 = [d for d in data if d["MatrixType"] == "Dense" and d["Threads"] == 16]
    sparse_p16 = [d for d in data if d["MatrixType"] == "Sparse_k3" and d["Threads"] == 16]

    sizes = [d["Size"] for d in dense_p16]
    t1 = [d["SeqTimeMs"] for d in dense_p16]
    tp = [d["ParTimeMs"] for d in dense_p16]

    # Fig 3: Dense Sequential Time
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=300)
    ax.plot(sizes, t1, marker="o", linewidth=2.2, color="#2563EB", label="Час виконання (мс)")
    ax.set_title("Залежність часу виконання розрахунків від розміру\nзаповненої СЛАР при послідовному виконанні (метод Якобі)", fontsize=11, pad=10)
    ax.set_xlabel("Розмірність матриці N", fontsize=10)
    ax.set_ylabel("Час виконання, мс", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True)
    plt.tight_layout()
    p3 = os.path.join(OUT_DIR, "fig3_dense_seq_time.png")
    fig.savefig(p3, dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved:", p3)

    # Fig 4: Dense Parallel Time (p=16)
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=300)
    ax.plot(sizes, tp, marker="s", linewidth=2.2, color="#16A34A", label="Час паралельного виконання, p = 16 (мс)")
    ax.set_title("Залежність часу виконання розрахунків від розміру\nзаповненої СЛАР при паралельному виконанні (p = 16 потоків)", fontsize=11, pad=10)
    ax.set_xlabel("Розмірність матриці N", fontsize=10)
    ax.set_ylabel("Час виконання, мс", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True)
    plt.tight_layout()
    p4 = os.path.join(OUT_DIR, "fig4_dense_par_time.png")
    fig.savefig(p4, dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved:", p4)

    # Fig 5: Dense Speedup (Experimental vs Gustafson, p=16, with L3 cache zone)
    valid_gust = [d for d in dense_p16 if d["Speedup"] >= 1.0]
    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=300)
    ax.plot([d["Size"] for d in dense_p16], [d["Speedup"] for d in dense_p16],
            marker="o", linewidth=2.2, color="#2563EB", label="Експериментальне прискорення S (p = 16)")
    ax.plot([d["Size"] for d in valid_gust], [d["GustafsonSpeedup"] for d in valid_gust],
            marker="^", linewidth=2.0, linestyle="--", color="#EA580C", label="Оцінка за законом Густавсона–Барсіса (p = 16)")
    ax.axhline(1.0, color="#6B7280", linestyle=":", linewidth=1.2, label="Межа доцільності розпаралелювання (S = 1)")
    ax.axvline(1414, color="#DC2626", linestyle="-.", linewidth=1.2, alpha=0.8, label="Межа L3-кешу 16 МБ (N ≈ 1414)")

    offsets = {50: (16, 8), 300: (-4, 9), 500: (0, -16), 1000: (0, 9), 1500: (18, 7), 2000: (-6, 9)}
    for d in dense_p16:
        if d["Size"] in offsets:
            ax.annotate(f"{d['Speedup']:.2f}", (d["Size"], d["Speedup"]),
                        textcoords="offset points", xytext=offsets[d["Size"]],
                        ha="center", fontsize=8.5, fontweight="bold", color="#1E3A8A")

    ax.set_title("Залежність коефіцієнта прискорення від розмірності заповненої СЛАР\n(метод Якобі, p = 16 логічних потоків AMD Ryzen 9 5900HX)", fontsize=10.5, pad=10)
    ax.set_xlabel("Розмірність матриці N", fontsize=10)
    ax.set_ylabel("Коефіцієнт прискорення S", fontsize=10)
    ax.set_ylim(0, 18.2)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.95)
    plt.tight_layout()
    p5 = os.path.join(OUT_DIR, "fig5_dense_speedup.png")
    fig.savefig(p5, dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved:", p5)

    # Fig 6: Sparse CSR Time & Speedup (two panels, p=16)
    sp_n = [d["Size"] for d in sparse_p16]
    sp_t1 = [d["SeqTimeMs"] for d in sparse_p16]
    sp_tp = [d["ParTimeMs"] for d in sparse_p16]
    sp_s = [d["Speedup"] for d in sparse_p16]
    sp_valid_gust = [d for d in sparse_p16 if d["Speedup"] >= 1.0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=300)

    ax1.loglog(sp_n, sp_t1, marker="o", linewidth=2.0, color="#2563EB", label="Послідовний алгоритм T₁")
    ax1.loglog(sp_n, sp_tp, marker="s", linewidth=2.0, color="#16A34A", label="Паралельний алгоритм T₁₆")
    ax1.set_title("Час виконання для розрідженої CSR-матриці (k = 3)", fontsize=10)
    ax1.set_xlabel("Розмірність матриці N (лог. шкала)", fontsize=9.5)
    ax1.set_ylabel("Час виконання, мс (лог. шкала)", fontsize=9.5)
    ax1.grid(True, which="both", linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.5)

    ax2.semilogx(sp_n, sp_s, marker="o", linewidth=2.0, color="#2563EB", label="Експериментальне S (p = 16)")
    ax2.semilogx([d["Size"] for d in sp_valid_gust], [d["GustafsonSpeedup"] for d in sp_valid_gust],
                 marker="^", linewidth=1.9, linestyle="--", color="#EA580C", label="За законом Густавсона–Барсіса")
    ax2.axhline(1.0, color="#6B7280", linestyle=":", linewidth=1.2, label="Межа доцільності (S = 1)")
    ax2.set_title("Прискорення для розрідженої CSR-матриці (k = 3, p = 16)", fontsize=10)
    ax2.set_xlabel("Розмірність матриці N (лог. шкала)", fontsize=9.5)
    ax2.set_ylabel("Коефіцієнт прискорення S", fontsize=9.5)
    ax2.set_ylim(0, 15.5)
    ax2.grid(True, which="both", linestyle="--", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.3)

    plt.tight_layout()
    p6 = os.path.join(OUT_DIR, "fig6_sparse_comparison.png")
    fig.savefig(p6, dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved:", p6)


if __name__ == "__main__":
    create_seq_flowchart()
    create_par_flowchart()
    create_charts()
