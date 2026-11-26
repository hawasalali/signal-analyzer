import queue
import threading
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


class DataProcessor:
    """Model: Reines NumPy-Verarbeitungsmodul ohne GUI-Abhängigkeit."""

    def __init__(self, n_points: int = 1_000_000, seed: int = 42):
        self.n_points = n_points
        self.rng = np.random.default_rng(seed)
        self.t = np.linspace(0.0, 10.0, n_points)
        self.raw_data = self.generate_signal(n_points)

    def generate_signal(self, n_points: int | None = None) -> np.ndarray:
        if n_points is not None and n_points != self.n_points:
            self.n_points = n_points
            self.t = np.linspace(0.0, 10.0, n_points)

        clean_signal = (
            np.sin(2 * np.pi * 1.5 * self.t)
            + 0.5 * np.sin(2 * np.pi * 7.0 * self.t)
        )
        noise = self.rng.normal(0.0, 0.6, size=self.n_points)
        self.raw_data = clean_signal + noise
        return self.raw_data

    def load_csv(self, filepath: str) -> np.ndarray:
        data = np.genfromtxt(filepath, delimiter=",", filling_values=0.0)
        data = np.asarray(data, dtype=float).ravel()
        if data.size == 0:
            raise ValueError("CSV-Datei enthält keine gültigen numerischen Werte.")
        self.raw_data = data
        self.n_points = data.size
        self.t = np.arange(self.n_points, dtype=float)
        return self.raw_data

    def moving_average(self, data: np.ndarray, window_size: int) -> np.ndarray:
        window_size = max(1, int(window_size))
        if window_size == 1:
            return data.copy()
        kernel = np.ones(window_size, dtype=float) / window_size
        pad_left = window_size // 2
        pad_right = window_size - 1 - pad_left
        padded = np.pad(data, (pad_left, pad_right), mode="edge")
        return np.convolve(padded, kernel, mode="valid")

    def normalize(self, data: np.ndarray) -> np.ndarray:
        min_val = np.min(data)
        max_val = np.max(data)
        span = max_val - min_val
        if span == 0:
            return np.zeros_like(data, dtype=float)
        return (data - min_val) / span

    def downsample(self, data: np.ndarray, step: int) -> np.ndarray:
        step = max(1, int(step))
        return data[::step]

    def get_stats(self, data: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(np.mean(data)),
            "std": float(np.std(data)),
            "min": float(np.min(data)),
            "max": float(np.max(data)),
        }

    def save_processed(self, filepath: str, processed_data: np.ndarray) -> None:
        np.savez_compressed(
            filepath,
            raw=self.raw_data,
            processed=processed_data,
            t=self.t,
        )

    def load_npz(self, filepath: str) -> tuple[np.ndarray, np.ndarray]:
        with np.load(filepath) as archive:
            if "raw" in archive:
                self.raw_data = archive["raw"]
                self.n_points = self.raw_data.size
                self.t = (
                    archive["t"]
                    if "t" in archive
                    else np.arange(self.n_points, dtype=float)
                )
            processed = (
                archive["processed"]
                if "processed" in archive
                else self.raw_data.copy()
            )
        return self.raw_data, processed


class SignalAnalyzerApp:
    """View + Controller: Tkinter-Oberfläche, Matplotlib-Plot & Threading."""

    def __init__(self, root: tk.Tk, processor: DataProcessor):
        self.root = root
        self.root.title("Real-Time Data & Signal Analyzer (NumPy + Tkinter)")
        self.root.geometry("1100x680")

        self.processor = processor
        self.current_processed = self.processor.raw_data.copy()
        self.result_queue: queue.Queue = queue.Queue()
        self._debounce_id: str | None = None

        self._build_layout()
        self._build_plot()
        self.trigger_update()
        self.root.after(30, self._poll_queue)

    def _build_layout(self) -> None:
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        sidebar = ttk.LabelFrame(main_frame, text="Steuerung & Filter", padding=12)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

        self.window_var = tk.IntVar(value=25)
        self.window_label = ttk.Label(sidebar, text="Noise Reduction (Window: 25)")
        self.window_label.pack(anchor=tk.W)
        self.window_scale = ttk.Scale(
            sidebar,
            from_=1,
            to=500,
            variable=self.window_var,
            orient=tk.HORIZONTAL,
            command=self._on_slider_move,
        )
        self.window_scale.pack(fill=tk.X, pady=(2, 10))

        self.step_var = tk.IntVar(value=200)
        self.step_label = ttk.Label(sidebar, text="Plot Downsampling (Step: 200)")
        self.step_label.pack(anchor=tk.W)
        self.step_scale = ttk.Scale(
            sidebar,
            from_=1,
            to=2000,
            variable=self.step_var,
            orient=tk.HORIZONTAL,
            command=self._on_slider_move,
        )
        self.step_scale.pack(fill=tk.X, pady=(2, 10))

        self.norm_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            sidebar,
            text="Normalize [0..1]",
            variable=self.norm_var,
            command=self.trigger_update,
        ).pack(anchor=tk.W, pady=(0, 6))

        self.show_raw_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            sidebar,
            text="Show Raw Signal",
            variable=self.show_raw_var,
            command=self.trigger_update,
        ).pack(anchor=tk.W, pady=(0, 14))

        ttk.Button(
            sidebar, text="Regenerate 1M Signal", command=self._on_regenerate
        ).pack(fill=tk.X, pady=3)
        ttk.Button(
            sidebar, text="Load CSV", command=self._on_load_csv
        ).pack(fill=tk.X, pady=3)
        ttk.Button(
            sidebar, text="Export Processed (.npz)", command=self._on_export_npz
        ).pack(fill=tk.X, pady=3)
        ttk.Button(
            sidebar, text="Import (.npz)", command=self._on_import_npz
        ).pack(fill=tk.X, pady=3)

        self.stats_label = ttk.Label(
            sidebar, text="", justify=tk.LEFT, padding=(0, 14, 0, 0)
        )
        self.stats_label.pack(anchor=tk.W)

        self.chart_frame = ttk.Frame(main_frame)
        self.chart_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    def _build_plot(self) -> None:
        self.fig = Figure(figsize=(8, 5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("Signal Analyzer")
        self.ax.set_xlabel("Sample / Time")
        self.ax.set_ylabel("Amplitude")
        self.ax.grid(True, alpha=0.3)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.chart_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _on_slider_move(self, _val: str) -> None:
        w = max(1, int(round(self.window_var.get())))
        s = max(1, int(round(self.step_var.get())))
        self.window_label.config(text=f"Noise Reduction (Window: {w})")
        self.step_label.config(text=f"Plot Downsampling (Step: {s})")

        if self._debounce_id is not None:
            self.root.after_cancel(self._debounce_id)
        self._debounce_id = self.root.after(25, self.trigger_update)

    def trigger_update(self, precomputed_processed: np.ndarray | None = None) -> None:
        """Startet die NumPy-Berechnung im Hintergrund-Thread (Anti-Freeze)."""
        window = max(1, int(round(self.window_var.get())))
        step = max(1, int(round(self.step_var.get())))
        normalize = self.norm_var.get()
        show_raw = self.show_raw_var.get()
        raw_snapshot = self.processor.raw_data
        t_snapshot = self.processor.t

        def worker():
            if precomputed_processed is not None:
                processed = precomputed_processed
            else:
                processed = self.processor.moving_average(raw_snapshot, window)

            if normalize:
                processed_plot = self.processor.normalize(processed)
                raw_plot = self.processor.normalize(raw_snapshot)
            else:
                processed_plot = processed
                raw_plot = raw_snapshot

            stats = self.processor.get_stats(processed_plot)
            t_ds = self.processor.downsample(t_snapshot, step)
            proc_ds = self.processor.downsample(processed_plot, step)
            raw_ds = self.processor.downsample(raw_plot, step) if show_raw else None

            self.result_queue.put((processed, t_ds, proc_ds, raw_ds, stats))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_queue(self) -> None:
        latest = None
        while not self.result_queue.empty():
            latest = self.result_queue.get_nowait()

        if latest is not None:
            processed, t_ds, proc_ds, raw_ds, stats = latest
            self.current_processed = processed
            self._render_plot(t_ds, proc_ds, raw_ds)
            self._update_stats_text(stats, len(t_ds))

        self.root.after(30, self._poll_queue)

    def _render_plot(
        self,
        t_ds: np.ndarray,
        proc_ds: np.ndarray,
        raw_ds: np.ndarray | None,
    ) -> None:
        self.ax.clear()
        if raw_ds is not None:
            self.ax.plot(t_ds, raw_ds, label="Raw", alpha=0.4, linewidth=0.8)
        self.ax.plot(t_ds, proc_ds, label="Filtered", linewidth=1.3)
        self.ax.legend(loc="upper right")
        self.ax.grid(True, alpha=0.3)
        self.canvas.draw_idle()

    def _update_stats_text(self, stats: dict[str, float], plotted_points: int) -> None:
        txt = (
            f"Total points: {self.processor.n_points:,}\n"
            f"Plotted: {plotted_points:,}\n"
            f"Mean: {stats['mean']:.4f}\n"
            f"Std:  {stats['std']:.4f}\n"
            f"Min:  {stats['min']:.4f}\n"
            f"Max:  {stats['max']:.4f}"
        )
        self.stats_label.config(text=txt)

    def _on_regenerate(self) -> None:
        self.processor.generate_signal(1_000_000)
        self.trigger_update()

    def _on_load_csv(self) -> None:
        path = filedialog.askopenfilename(
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            self.processor.load_csv(path)
            self.trigger_update()
        except Exception as exc:
            messagebox.showerror("Fehler beim Laden", str(exc))

    def _on_export_npz(self) -> None:
        path = filedialog.asksaveasfilename(
            defaultextension=".npz",
            filetypes=[("NumPy Compressed Archive", "*.npz")],
        )
        if not path:
            return
        self.processor.save_processed(path, self.current_processed)
        messagebox.showinfo("Export erfolgreich", f"Gespeichert unter:\n{path}")

    def _on_import_npz(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("NumPy Archive", "*.npz")])
        if not path:
            return
        try:
            _, processed = self.processor.load_npz(path)
            self.trigger_update(precomputed_processed=processed)
        except Exception as exc:
            messagebox.showerror("Fehler beim Import", str(exc))


if __name__ == "__main__":
    root = tk.Tk()
    model = DataProcessor(n_points=1_000_000)
    app = SignalAnalyzerApp(root, model)
    root.mainloop()