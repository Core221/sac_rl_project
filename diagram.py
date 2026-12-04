import os
import pandas as pd
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import ttk, messagebox

plt.style.use("seaborn-v0_8-colorblind")

plt.rcParams.update({
    "font.size": 20,          # Standard Textgröße
    "axes.titlesize": 24,     # Achsentitel
    "axes.labelsize": 22,     # Achsenbeschriftung
    "xtick.labelsize": 20,    # X-Tick-Labels
    "ytick.labelsize": 20,    # Y-Tick-Labels
    "legend.fontsize": 20,    # Legende
    "figure.titlesize": 26    # Figure-Title
})

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_ROOT = os.path.join(BASE_DIR, "csv")
PLOT_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

metrics = ["step_reward", "actor_loss", "qf_loss"]

def exponential_moving_average(values, alpha=0.95):
    smoothed = []
    last = values[0]
    for v in values:
        last = alpha * last + (1 - alpha) * v
        smoothed.append(last)
    return smoothed

class CSVPlotterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("CSV Plotter")

        self.mode = tk.StringVar(value="file")
        self.groups = {i: [] for i in range(1, 6)}
        self.group_names = {i: tk.StringVar(value=f"Gruppe {i}") for i in range(1, 6)}

        # Modus
        mode_frame = tk.Frame(root)
        mode_frame.pack(pady=5)
        tk.Radiobutton(mode_frame, text="CSV-Dateien einzeln", variable=self.mode, value="file", command=self.refresh_tree).pack(side=tk.LEFT)
        tk.Radiobutton(mode_frame, text="Gruppieren mit Vertrauensintervall", variable=self.mode, value="ci", command=self.refresh_tree).pack(side=tk.LEFT)
        tk.Radiobutton(mode_frame, text="Steps reset vs. Global step", variable=self.mode, value="reset_plot", command=self.refresh_tree).pack(side=tk.LEFT)

        # Plot-Dateiname
        name_frame = tk.Frame(root)
        name_frame.pack(pady=5)
        tk.Label(name_frame, text="Plot-Dateiname: ").pack(side=tk.LEFT)
        self.plot_name_entry = tk.Entry(name_frame, width=30)
        self.plot_name_entry.pack(side=tk.LEFT)

        # Glättungsoptionen
        smooth_frame = tk.Frame(root)
        smooth_frame.pack(pady=5)
        self.smoothing_enabled = tk.BooleanVar(value=False)
        tk.Checkbutton(smooth_frame, text="EMA Glättung aktivieren", variable=self.smoothing_enabled).pack(side=tk.LEFT)
        tk.Label(smooth_frame, text="Alpha:").pack(side=tk.LEFT, padx=5)
        self.ema_alpha = tk.StringVar(value="0.95")
        alpha_menu = ttk.Combobox(smooth_frame, textvariable=self.ema_alpha, values=["0.95", "0.99"], width=5, state="readonly")
        alpha_menu.pack(side=tk.LEFT)

        # CI-Opacity
        ci_frame = tk.Frame(root)
        ci_frame.pack(pady=5)
        tk.Label(ci_frame, text="CI Opacity:").pack(side=tk.LEFT)
        self.ci_alpha = tk.StringVar(value="0.2")
        tk.Entry(ci_frame, textvariable=self.ci_alpha, width=5).pack(side=tk.LEFT)

        # Abschneiden (Steps vom Ende)
        cut_frame = tk.Frame(root)
        cut_frame.pack(pady=5)
        tk.Label(cut_frame, text="Abschneiden (Steps):").pack(side=tk.LEFT)
        self.x_cut_steps = tk.StringVar(value="4000")
        tk.Entry(cut_frame, textvariable=self.x_cut_steps, width=10).pack(side=tk.LEFT)

        # Gruppierung
        self.group_frame = tk.Frame(root)
        self.group_entries = []
        for i in range(1, 6):
            group_line = tk.Frame(self.group_frame)
            group_line.pack(fill=tk.X, padx=5, pady=2)

            tk.Label(group_line, text=f"Gruppe {i} Name:").pack(side=tk.LEFT)
            entry = tk.Entry(group_line, textvariable=self.group_names[i], width=20)
            entry.pack(side=tk.LEFT, padx=3)

            tk.Button(group_line, text="Hinzufügen", command=lambda g=i: self.add_to_group(g)).pack(side=tk.LEFT, padx=(4, 2))
            tk.Button(group_line, text="Leeren", command=lambda g=i: self.clear_group(g)).pack(side=tk.LEFT)

            self.group_entries.append(entry)

        # Treeview
        self.tree = ttk.Treeview(root, selectmode="extended")
        self.tree.pack(fill=tk.BOTH, expand=True)

        # Plot Button
        self.plot_button = tk.Button(root, text="Diagramm erstellen und speichern", command=self.process_selection)
        self.plot_button.pack(pady=10)

        self.refresh_tree()

    def refresh_tree(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.build_tree()
        if self.mode.get() in ("ci", "reset_plot"):
            self.group_frame.pack(pady=5)
        else:
            self.group_frame.forget()

    def build_tree(self):
        def insert_items(parent, path):
            for item in sorted(os.listdir(path)):
                abs_path = os.path.join(path, item)
                node = self.tree.insert(parent, "end", text=item, open=False)
                if os.path.isdir(abs_path):
                    insert_items(node, abs_path)
                elif item.endswith(".csv"):
                    self.tree.item(node, tags=("csv",))
        root_node = self.tree.insert("", "end", text="csv", open=True)
        insert_items(root_node, CSV_ROOT)

    def get_selected_csv_paths(self):
        selected_items = self.tree.selection()
        csv_paths = []
        for item in selected_items:
            path_parts = []
            parent = item
            while parent:
                path_parts.insert(0, self.tree.item(parent)["text"])
                parent = self.tree.parent(parent)
            full_path = os.path.join(BASE_DIR, *path_parts)
            if full_path.endswith(".csv") and os.path.isfile(full_path):
                csv_paths.append(full_path)
        return csv_paths

    def add_to_group(self, group_number):
        paths = self.get_selected_csv_paths()
        if not paths:
            messagebox.showwarning("Keine CSV-Dateien", "Bitte CSV-Dateien auswählen.")
            return
        self.groups[group_number].extend(paths)
        messagebox.showinfo("Hinzugefügt", f"{len(paths)} Datei(en) wurden Gruppe {group_number} hinzugefügt.")

    def clear_group(self, group_number):
        self.groups[group_number] = []
        messagebox.showinfo("Zurückgesetzt", f"Gruppe {group_number} wurde geleert.")

    # Parser für Abschneiden
    def _get_cut(self, max_step: float) -> float:
        try:
            cut = float(self.x_cut_steps.get())
            if cut < 0:
                cut = 0.0
        except Exception:
            cut = 0.0
        return max(0.0, float(max_step) - cut)

    def process_selection(self):
        plot_name = self.plot_name_entry.get().strip()
        if not plot_name:
            messagebox.showerror("Fehlender Name", "Bitte einen Dateinamen eingeben.")
            return
        if self.mode.get() == "file":
            csv_paths = self.get_selected_csv_paths()
            if not csv_paths:
                messagebox.showwarning("Keine Auswahl", "Bitte CSV-Dateien auswählen.")
                return
            self.plot_sac_summary(csv_paths, plot_name)
        elif self.mode.get() == "ci":
            valid_groups = {g: p for g, p in self.groups.items() if p}
            if not valid_groups:
                messagebox.showwarning("Keine Gruppen", "Bitte mindestens eine Gruppe befüllen.")
                return
            self.plot_csv_grouped(valid_groups, plot_name)
        elif self.mode.get() == "reset_plot":
            valid_groups = {g: p for g, p in self.groups.items() if p}
            if not valid_groups:
                messagebox.showwarning("Keine Gruppen", "Bitte mindestens eine Gruppe befüllen.")
                return
            self.plot_steps_reset_vs_global(valid_groups, plot_name)

    def plot_sac_summary(self, csv_paths, plot_name):
        metrics_map = {
            "step_reward": "Score",
            "actor_loss": "Actor loss",
            "qf_loss": "Q-Function loss"
        }

        all_dfs = []
        for path in csv_paths:
            df = pd.read_csv(path)
            df["seed"] = os.path.basename(path)
            all_dfs.append(df)
        df = pd.concat(all_dfs, ignore_index=True)
        max_step = float(df["global_step"].max())
        x_max = self._get_cut(max_step)

        color = plt.rcParams['axes.prop_cycle'].by_key()['color'][0]
        saved = []
        for metric_key, metric_name in metrics_map.items():
            fig, ax = plt.subplots(figsize=(10, 10))
            mean_vals = df.groupby("global_step")[metric_key].mean()
            x = mean_vals.index.to_numpy(dtype=float)
            y = mean_vals.to_numpy(dtype=float)
            if self.smoothing_enabled.get():
                y = exponential_moving_average(y, float(self.ema_alpha.get()))
            ax.plot(x, y, label=metric_name, color=color)
            ax.set_xlabel("Global step")
            ax.set_ylabel(metric_name)
            ax.set_xlim(0, x_max)
            ax.grid(True, alpha=0.3)

            # Sci-Notation, letzten Tick weg, Offset-Text (1e6) ausblenden
            ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
            xt = ax.get_xticks()
            if len(xt) > 1:
                ax.set_xticks(xt[:-1])
            ax.get_xaxis().get_offset_text().set_visible(False)

            plt.tight_layout()
            out = os.path.join(PLOT_DIR, f"{plot_name}_{metric_key}.svg")
            plt.savefig(out, format="svg"); plt.close(fig)
            saved.append(out)

        messagebox.showinfo("Gespeichert", "Dateien:\n" + "\n".join(saved))

    def _auto_binsize(self, df, target_points=400):
        max_step = float(df["global_step"].max())
        if max_step <= 0:
            return 1
        bs = int(max_step / max(target_points, 1))
        return max(bs, 1)

    def plot_csv_grouped(self, grouped_paths, plot_name):
        ci_alpha = float(self.ci_alpha.get())
        color_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
        saved = []

        for metric in metrics:
            fig, ax = plt.subplots(figsize=(9, 6))
            max_step_overall = 0.0

            for i_group, (group_num, paths) in enumerate(grouped_paths.items()):
                all_dfs = []
                for path in paths:
                    df = pd.read_csv(path)
                    df["seed"] = os.path.basename(path)
                    all_dfs.append(df)
                df = pd.concat(all_dfs, ignore_index=True)
                max_step_overall = max(max_step_overall, float(df["global_step"].max()))
                df["episode_id"] = df.groupby("seed")["episode_ended"].cumsum()

                episode_data = df.groupby(["seed", "episode_id"]).agg({
                    "global_step": "max",
                    "step_reward": "sum"
                }).reset_index()

                bin_size = self._auto_binsize(df, target_points=400)
                df["_step_bin"] = (df["global_step"] // bin_size) * bin_size

                if {"qf1_loss", "qf2_loss"}.issubset(df.columns):
                    df["_qf_loss_avg"] = (df["qf1_loss"] + df["qf2_loss"]) / 2.0
                else:
                    df["_qf_loss_avg"] = df["qf_loss"]

                c = color_cycle[i_group % len(color_cycle)]
                label = self.group_names[group_num].get().strip() or f"Gruppe {group_num}"

                if metric == "step_reward":
                    ep = episode_data.copy()
                    ep["_step_bin"] = (ep["global_step"] // bin_size) * bin_size
                    per_seed = ep.groupby(["seed", "_step_bin"])["step_reward"].mean().reset_index()
                    agg = per_seed.groupby("_step_bin")["step_reward"].agg(["mean", "std", "count"])
                    x_plot = agg.index.to_numpy(dtype=float)
                    y = agg["mean"].to_numpy(dtype=float)
                    ci_vals = (1.96 * (agg["std"] / (agg["count"].clip(lower=1) ** 0.5))).fillna(0.0).to_numpy(dtype=float)
                    count_arr = agg["count"].to_numpy()
                    xlabel = "Global step"
                    ylabel = "Average episodic return"
                else:
                    metric_col = "actor_loss" if metric == "actor_loss" else "_qf_loss_avg"
                    per_seed = df.groupby(["seed", "_step_bin"])[metric_col].mean().reset_index()
                    agg = per_seed.groupby("_step_bin")[metric_col].agg(["mean", "std", "count"])
                    x_plot = agg.index.to_numpy(dtype=float)
                    y = agg["mean"].to_numpy(dtype=float)
                    ci_vals = (1.96 * (agg["std"] / (agg["count"].clip(lower=1) ** 0.5))).fillna(0.0).to_numpy(dtype=float)
                    count_arr = agg["count"].to_numpy()
                    xlabel = "Global step"
                    ylabel = metric.replace("_", " ").title()

                if self.smoothing_enabled.get():
                    y = exponential_moving_average(y, float(self.ema_alpha.get()))

                ax.plot(x_plot, y, label=label, color=c, linewidth=2)
                if (count_arr >= 2).any():
                    ax.fill_between(x_plot, y - ci_vals, y + ci_vals, color=c, alpha=ci_alpha)

                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)
                ax.grid(True, alpha=0.3)

            x_max = self._get_cut(max_step_overall)
            ax.set_xlim(0, x_max)

            # Sci-Notation, letzten Tick weg, Offset-Text ausblenden
            ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
            xt = ax.get_xticks()
            if len(xt) > 1:
                ax.set_xticks(xt[:-1])
            ax.get_xaxis().get_offset_text().set_visible(False)

            ax.legend()
            plt.tight_layout()
            out = os.path.join(PLOT_DIR, f"{plot_name}_{metric}.svg")
            plt.savefig(out, format="svg"); plt.close(fig)
            saved.append(out)

        messagebox.showinfo("Gespeichert", "Dateien:\n" + "\n".join(saved))

    def plot_steps_reset_vs_global(self, grouped_paths, plot_name):
        ci_alpha = float(self.ci_alpha.get())
        fig, ax = plt.subplots(figsize=(9, 6))
        color_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
        max_step_overall = 0.0
        MAX_POINTS = 5000

        for i_group, (group_num, paths) in enumerate(grouped_paths.items()):
            all_dfs = []
            for path in paths:
                df = pd.read_csv(path)
                df["seed"] = os.path.basename(path)
                all_dfs.append(df)

            df = pd.concat(all_dfs, ignore_index=True).sort_values(["seed", "global_step"])
            max_step_overall = max(max_step_overall, float(df["global_step"].max()))

            steps = df["steps_reset"].astype(str).str.lower().isin(["1","true","t","yes","y"])
            df["_reset_cum"] = steps.astype(int).groupby(df["seed"]).cumsum()

            agg = df.groupby("global_step")["_reset_cum"].agg(["mean", "std", "count"])
            x_vals = agg.index.to_numpy(dtype=float)
            y = agg["mean"].to_numpy(dtype=float)
            ci = (1.96 * (agg["std"] / (agg["count"].clip(lower=1) ** 0.5))).fillna(0.0).to_numpy(dtype=float)

            step = max(1, len(x_vals) // MAX_POINTS)
            x_vals = x_vals[::step]
            y = y[::step]
            ci = ci[::step]

            c = color_cycle[i_group % len(color_cycle)]
            label = self.group_names[group_num].get().strip() or f"Gruppe {group_num}"

            ax.step(x_vals, y, where="post", label=label, color=c, linewidth=2)
            if (agg["count"] >= 2).any():
                ax.fill_between(x_vals, y - ci, y + ci, step="post", color=c, alpha=ci_alpha)

        ax.set_xlabel("Global step")
        ax.set_ylabel("Steps reset")

        x_max = self._get_cut(max_step_overall)
        ax.set_xlim(0, x_max)

        # Sci-Notation, letzten Tick weg, Offset-Text ausblenden
        ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
        xt = ax.get_xticks()
        if len(xt) > 1:
            ax.set_xticks(xt[:-1])
        ax.get_xaxis().get_offset_text().set_visible(False)

        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()
        out = os.path.join(PLOT_DIR, f"{plot_name}.svg")
        plt.savefig(out, format="svg")
        plt.close(fig)
        messagebox.showinfo("Gespeichert", f"Diagramm gespeichert unter:\n{out}")

if __name__ == "__main__":
    root = tk.Tk()
    app = CSVPlotterApp(root)
    root.mainloop()
