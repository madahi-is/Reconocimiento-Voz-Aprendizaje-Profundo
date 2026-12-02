"""Interfaz de escritorio para agrupar grabaciones y explorar sus resultados."""

import csv
import json
import os
import shutil
import subprocess
import sys
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

PROJECT = Path(__file__).resolve().parent
RUNS = PROJECT / "corridas"


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class App:
    def __init__(self, root):
        self.root = root
        self.process = None
        self.log_file = None
        self.active_log = None
        self.active_run = None
        self.log_offset = 0
        self.stop_requested = False

        root.title("Laboratorio de acentos y prosodia")
        root.geometry("1000x720")
        root.minsize(820, 600)

        tabs = ttk.Notebook(root)
        tabs.pack(fill="both", expand=True, padx=12, pady=12)
        analyze = ttk.Frame(tabs, padding=12)
        results = ttk.Frame(tabs, padding=12)
        tabs.add(analyze, text="Dataset y análisis")
        tabs.add(results, text="Resultados y exploración")

        default_audio = PROJECT / "accent_data" / "recordings" / "recordings"
        default_meta = PROJECT / "accent_data" / "speakers_all.csv"
        self.audio = tk.StringVar(value=str(default_audio) if default_audio.is_dir() else "")
        self.metadata = tk.StringVar(value=str(default_meta) if default_meta.is_file() else "")
        self.column = tk.StringVar(value="country")
        self.limit = tk.StringVar(value="600")
        self.k = tk.StringVar()
        self.variance = tk.StringVar(value="0.90")

        ttk.Label(analyze, text="Carpeta de grabaciones (incluye subcarpetas)").pack(anchor="w")
        audio_row = ttk.Frame(analyze)
        audio_row.pack(fill="x", pady=(4, 12))
        ttk.Entry(audio_row, textvariable=self.audio).pack(side="left", fill="x", expand=True)
        ttk.Button(audio_row, text="Elegir carpeta", command=self.choose_audio).pack(side="left", padx=(8, 0))

        ttk.Label(analyze, text="CSV opcional de etiquetas; se usa solo para evaluación externa").pack(anchor="w")
        meta_row = ttk.Frame(analyze)
        meta_row.pack(fill="x", pady=(4, 12))
        ttk.Entry(meta_row, textvariable=self.metadata).pack(side="left", fill="x", expand=True)
        ttk.Button(meta_row, text="Elegir CSV", command=self.choose_metadata).pack(side="left", padx=(8, 0))

        settings = ttk.Frame(analyze)
        settings.pack(fill="x", pady=(0, 10))
        fields = (
            ("Columna de etiqueta", self.column, 14),
            ("Máximo de audios (0 = todos)", self.limit, 10),
            ("k (vacío = automático)", self.k, 10),
            ("Varianza PCA", self.variance, 9),
        )
        for label, variable, width in fields:
            cell = ttk.Frame(settings)
            cell.pack(side="left", padx=(0, 14))
            ttk.Label(cell, text=label).pack(anchor="w")
            ttk.Entry(cell, textvariable=variable, width=width).pack(anchor="w", pady=(3, 0))

        actions = ttk.Frame(analyze)
        actions.pack(fill="x", pady=(2, 8))
        self.run_button = ttk.Button(actions, text="Analizar grabaciones", command=self.run)
        self.run_button.pack(side="left")
        self.stop_button = ttk.Button(actions, text="Detener", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=8)
        ttk.Button(actions, text="Abrir corridas", command=self.open_runs).pack(side="right")
        self.status = tk.StringVar(value="Selecciona la carpeta de audios. Se requieren al menos 3 grabaciones válidas.")
        ttk.Label(analyze, textvariable=self.status, wraplength=900).pack(anchor="w", pady=(0, 6))
        self.run_log = self.text_area(analyze, height=22)

        result_toolbar = ttk.Frame(results)
        result_toolbar.pack(fill="x", pady=(0, 10))
        ttk.Label(result_toolbar, text="Corrida").pack(side="left")
        self.selection = ttk.Combobox(result_toolbar, state="readonly", width=40)
        self.selection.pack(side="left", padx=(6, 8))
        self.selection.bind("<<ComboboxSelected>>", lambda _: self.show_results())
        ttk.Button(result_toolbar, text="Actualizar", command=self.refresh_runs).pack(side="left")
        tools = ttk.Frame(results)
        tools.pack(fill="x")
        for label, callback in (
            ("Comparar algoritmos", self.compare),
            ("Exportar resultados CSV", self.export),
            ("Abrir carpeta de corrida", self.open_selected_run),
        ):
            ttk.Button(tools, text=label, command=callback).pack(side="left", padx=(0, 7))

        self.result_tabs = ttk.Notebook(results)
        self.result_tabs.pack(fill="both", expand=True, pady=(10, 0))
        summary = ttk.Frame(self.result_tabs, padding=12)
        assignments = ttk.Frame(self.result_tabs, padding=12)
        graphs = ttk.Frame(self.result_tabs, padding=8)
        log_frame = ttk.Frame(self.result_tabs, padding=8)
        self.result_tabs.add(summary, text="Resumen")
        self.result_tabs.add(assignments, text="Grabaciones por cluster")
        self.result_tabs.add(graphs, text="Gráficas")
        self.result_tabs.add(log_frame, text="Registro")

        self.summary = ttk.Label(summary, text="Todavía no hay corridas.", wraplength=850, justify="left")
        self.summary.pack(anchor="w", pady=(0, 12))
        ttk.Label(summary, text="Métricas para el k utilizado en la corrida").pack(anchor="w", pady=(0, 5))
        self.metrics = self.table(summary, ("algoritmo", "clusters", "silueta", "davies_bouldin", "inercia"), 4)
        self.plot_options = (
            ("Selección de k", "seleccion_k.png"),
            ("Clusters K-Means", "clusters_kmeans.png"),
            ("Clusters jerárquicos Ward", "clusters_ward.png"),
            ("Dendrograma Ward", "dendrograma.png"),
        )
        self.plot_notebook = ttk.Notebook(graphs)
        self.plot_notebook.pack(fill="both", expand=True)
        self.plot_frames = {}
        self.plot_canvases = {}
        for title, filename in self.plot_options:
            frame = ttk.Frame(self.plot_notebook, padding=6)
            self.plot_notebook.add(frame, text=title)
            self.plot_frames[filename] = frame

        self.assign_info = ttk.Label(assignments, text="Selecciona una corrida para ver sus clusters.")
        self.assign_info.pack(anchor="w", pady=(0, 8))
        self.assign_table = self.table(assignments, ("archivo", "cluster_kmeans", "cluster_ward"), 16)
        self.result_log = self.text_area(log_frame, height=22)

        self.refresh_runs()
        root.protocol("WM_DELETE_WINDOW", self.close)

    @staticmethod
    def text_area(parent, height=18):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        text = tk.Text(frame, wrap="word", height=height, state="disabled")
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scrollbar.set)
        text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        return text

    @staticmethod
    def table(parent, columns, height):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        tree = ttk.Treeview(frame, columns=columns, show="headings", height=height)
        for column in columns:
            tree.heading(column, text={
                "archivo": "Archivo", "cluster_kmeans": "Cluster K-Means",
                "cluster_ward": "Cluster Ward", "algoritmo": "Algoritmo",
                "clusters": "Clusters", "silueta": "Silueta",
                "davies_bouldin": "Davies-Bouldin", "inercia": "Inercia",
            }.get(column, column))
            tree.column(column, width=155 if column == "archivo" else 125, anchor="w")
        ybar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        xbar = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        tree.grid(row=0, column=0, sticky="nsew")
        ybar.grid(row=0, column=1, sticky="ns")
        xbar.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        return tree

    @staticmethod
    def write(widget, value):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", value)
        widget.see("end")
        widget.configure(state="disabled")

    def choose_audio(self):
        path = filedialog.askdirectory(title="Elige la carpeta de grabaciones")
        if path:
            self.audio.set(path)

    def choose_metadata(self):
        path = filedialog.askopenfilename(filetypes=[("Archivo CSV", "*.csv")])
        if path:
            self.metadata.set(path)

    def run(self):
        if self.process and self.process.poll() is None:
            return
        audio = Path(self.audio.get())
        if not audio.is_dir():
            messagebox.showerror("Carpeta requerida", "Selecciona una carpeta válida con grabaciones.")
            return
        metadata = Path(self.metadata.get()) if self.metadata.get().strip() else None
        if metadata and not metadata.is_file():
            messagebox.showerror("CSV inválido", "Selecciona un archivo CSV válido o deja el campo vacío.")
            return
        try:
            limit = int(self.limit.get())
            k = int(self.k.get()) if self.k.get().strip() else None
            variance = float(self.variance.get())
            if limit < 0 or not 0 < variance <= 1:
                raise ValueError
            if k is not None and k < 2:
                raise ValueError
        except ValueError:
            messagebox.showerror("Parámetros inválidos", "Usa límite >= 0, k >= 2 (o vacío) y varianza entre 0 y 1.")
            return

        RUNS.mkdir(parents=True, exist_ok=True)
        output = RUNS / datetime.now().strftime("%Y%m%d-%H%M%S")
        output.mkdir()
        self.active_run = output
        self.active_log = output / "registro.log"
        command = [sys.executable, "-u", str(PROJECT / "agrupamiento_acentos.py"),
                   "--audio_dir", str(audio), "--max_files", str(limit),
                   "--varianza", str(variance), "--output", str(output)]
        if k is not None:
            command.extend(["--k", str(k)])
        if metadata:
            command.extend(["--meta", str(metadata), "--columna", self.column.get().strip() or "country"])
        self.log_file = self.active_log.open("w", encoding="utf-8")
        try:
            self.process = subprocess.Popen(command, cwd=PROJECT, stdout=self.log_file,
                                            stderr=subprocess.STDOUT, text=True)
        except OSError as error:
            self.log_file.close()
            messagebox.showerror("No se pudo iniciar", str(error))
            return
        self.stop_requested = False
        self.log_offset = 0
        self.write(self.run_log, "")
        self.run_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status.set(f"Analizando… Los resultados se guardarán en {output}")
        self.result_tabs.select(0)
        self.poll()

    def poll(self):
        if self.active_log and self.active_log.exists():
            with self.active_log.open(encoding="utf-8", errors="replace") as stream:
                stream.seek(self.log_offset)
                chunk = stream.read()
                self.log_offset = stream.tell()
            if chunk:
                self.run_log.configure(state="normal")
                self.run_log.insert("end", chunk)
                self.run_log.see("end")
                self.run_log.configure(state="disabled")
        code = self.process.poll() if self.process else 0
        if code is None:
            self.root.after(350, self.poll)
            return
        if self.log_file and not self.log_file.closed:
            self.log_file.close()
        self.run_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        if self.stop_requested:
            self.status.set("Análisis detenido.")
        elif code == 0:
            self.status.set(f"Análisis terminado. Resultados en {self.active_run}")
        else:
            self.status.set(f"El análisis terminó con error ({code}). Revisa el registro.")
        self.refresh_runs()

    def stop(self):
        if self.process and self.process.poll() is None:
            self.stop_requested = True
            self.process.terminate()
            self.status.set("Deteniendo análisis…")

    def refresh_runs(self):
        previous = self.selection.get()
        RUNS.mkdir(parents=True, exist_ok=True)
        self.folders = {
            path.name: path for path in sorted(RUNS.iterdir(), reverse=True)
            if path.is_dir() and (path / "resultados_clusters.csv").is_file()
        }
        self.selection.configure(values=list(self.folders))
        self.selection.set(previous if previous in self.folders else next(iter(self.folders), ""))
        self.show_results()

    def selected(self):
        return self.folders.get(self.selection.get())

    def show_results(self):
        folder = self.selected()
        for tree in (self.metrics, self.assign_table):
            tree.delete(*tree.get_children())
        self.summary.configure(text="Todavía no hay corridas con resultados.")
        self.assign_info.configure(text="Selecciona una corrida para ver sus clusters.")
        self.write(self.result_log, "")
        if folder is None:
            self.refresh_plots(None)
            return

        config_path = folder / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8-sig")) if config_path.is_file() else {}
        assignments = read_rows(folder / "resultados_clusters.csv")
        if assignments:
            first = assignments[0]
            filename_key = next((key for key in first if key in {"archivo", "Unnamed: 0"}), None)
            if filename_key is None:
                filename_key = next(iter(first))
            km_key = "cluster_kmeans"
            ward_key = "cluster_ward"
            km_count = len({row.get(km_key) for row in assignments if row.get(km_key)})
            ward_count = len({row.get(ward_key) for row in assignments if row.get(ward_key)})
            self.assign_info.configure(text=f"{len(assignments):,} grabaciones · K-Means: {km_count} clusters · Ward: {ward_count} clusters")
            for row in assignments:
                self.assign_table.insert("", "end", values=(row.get(filename_key, ""), row.get(km_key, ""), row.get(ward_key, "")))
        else:
            km_count = 0

        metrics = read_rows(folder / "metricas_por_k.csv")
        selected_k = km_count or (int(config["k"]) if config.get("k") else None)
        chosen = next((row for row in metrics if selected_k and int(float(row["k"])) == selected_k), None)
        if chosen:
            for algorithm, silhouette_key, db_key, inertia in (
                ("K-Means", "sil_kmeans", "db_kmeans", chosen.get("inercia", "")),
                ("Jerárquico Ward", "sil_ward", "db_ward", "—"),
            ):
                self.metrics.insert("", "end", values=(algorithm, selected_k,
                    self.format_metric(chosen.get(silhouette_key)), self.format_metric(chosen.get(db_key)),
                    self.format_metric(inertia) if inertia not in (None, "") else "—"))
        metadata = config.get("meta") or "Sin evaluación externa"
        self.summary.configure(text=(
            f"Corrida: {folder.name}\n"
            f"Audios: {config.get('audio_dir', '—')}\n"
            f"Máximo configurado: {config.get('max_files', '—')} · k utilizado: {selected_k or '—'} · "
            f"Varianza PCA: {config.get('varianza', '—')}\n"
            f"CSV de evaluación externa: {metadata}\n"
            "Las etiquetas externas no intervienen en el agrupamiento."
        ))
        self.write(self.result_log, (folder / "registro.log").read_text(encoding="utf-8", errors="replace")
                   if (folder / "registro.log").is_file() else "No hay registro guardado para esta corrida.")
        self.refresh_plots(folder)

    @staticmethod
    def format_metric(value):
        try:
            return f"{float(value):.4f}"
        except (TypeError, ValueError):
            return "—"

    def refresh_plots(self, folder):
        self.plot_canvases.clear()
        for title, filename in self.plot_options:
            frame = self.plot_frames[filename]
            for child in frame.winfo_children():
                child.destroy()
            path = folder / filename if folder else None
            if not path or not path.is_file():
                message = "Selecciona una corrida para ver esta gráfica." if not folder else f"Esta corrida no contiene {filename}."
                ttk.Label(frame, text=message).pack(fill="both", expand=True)
                continue
            import matplotlib.image as mpimg
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure

            figure = Figure(figsize=(9, 5), layout="tight")
            axis = figure.add_subplot()
            axis.imshow(mpimg.imread(path))
            axis.axis("off")
            canvas = FigureCanvasTkAgg(figure, master=frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            self.plot_canvases[filename] = canvas

    def compare(self):
        folder = self.selected()
        if not folder:
            messagebox.showinfo("Sin corrida", "Selecciona una corrida con resultados.")
            return
        rows = read_rows(folder / "metricas_por_k.csv")
        assignments = read_rows(folder / "resultados_clusters.csv")
        if not rows or not assignments:
            messagebox.showinfo("Métricas no disponibles", "La corrida no tiene métricas para comparar.")
            return
        first = assignments[0]
        key = "cluster_kmeans"
        k = len({row.get(key) for row in assignments if row.get(key)})
        selected = next((row for row in rows if int(float(row["k"])) == k), None)
        if not selected:
            messagebox.showinfo("Métricas no disponibles", f"No hay métricas para k={k}.")
            return
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(8, 4), layout="tight")
        for axis, keys, title, lower in zip(
            figure.subplots(1, 2),
            (("sil_kmeans", "sil_ward"), ("db_kmeans", "db_ward")),
            ("Silueta (mayor es mejor)", "Davies-Bouldin (menor es mejor)"),
            (False, True),
        ):
            values = [float(selected[name]) for name in keys]
            bars = axis.bar(("K-Means", "Ward"), values, color=("#3977b8", "#e18b39"))
            axis.set_title(title)
            axis.bar_label(bars, fmt="%.3f", padding=3)
            if lower:
                axis.set_ylim(bottom=0)
        popup = tk.Toplevel(self.root)
        popup.title(f"Comparación de algoritmos · k={k}")
        canvas = FigureCanvasTkAgg(figure, master=popup)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        popup.geometry("850x450")

    def export(self):
        folder = self.selected()
        source = folder / "resultados_clusters.csv" if folder else None
        if not source or not source.is_file():
            messagebox.showinfo("CSV no disponible", "La corrida seleccionada no tiene resultados para exportar.")
            return
        destination = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=source.name,
                                                  filetypes=[("CSV", "*.csv")])
        if destination and Path(destination).resolve() != source.resolve():
            shutil.copyfile(source, destination)

    def open_selected_run(self):
        folder = self.selected()
        if folder:
            os.startfile(folder)
        else:
            messagebox.showinfo("Sin corrida", "Selecciona una corrida primero.")

    def open_runs(self):
        RUNS.mkdir(parents=True, exist_ok=True)
        os.startfile(RUNS)

    def close(self):
        if self.process and self.process.poll() is None:
            messagebox.showinfo("Análisis activo", "Detén el proceso o espera a que termine antes de cerrar.")
            return
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
