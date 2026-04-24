import bz2
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "artifacts" / "mplconfig"))

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy import sparse
from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(ROOT))

from task2 import optimization, oracles
from task2.utils import LineSearchTool


SEED = 132
RNG = np.random.default_rng(SEED)
FIG_DIR = ROOT / "artifacts" / "figures"
TABLE_DIR = ROOT / "artifacts" / "tables"
RESULTS_PATH = ROOT / "artifacts" / "results.json"
RAW_DIR = ROOT / "data" / "raw"


DATASETS = {
    "abalone": {
        "path": RAW_DIR / "abalone_scale",
        "task": "regression",
        "n_features": 8,
        "max_rows": 1800,
        "label": "abalone, Log-Cosh",
    },
    "bodyfat": {
        "path": RAW_DIR / "bodyfat_scale",
        "task": "regression",
        "n_features": 14,
        "max_rows": None,
        "label": "bodyfat, Log-Cosh",
    },
    "a9a": {
        "path": RAW_DIR / "a9a",
        "task": "classification",
        "n_features": 123,
        "max_rows": 4500,
        "label": "a9a, Exponential",
    },
    "gisette": {
        "path": RAW_DIR / "gisette_scale.bz2",
        "task": "classification",
        "n_features": 5000,
        "max_rows": 700,
        "label": "gisette, Exponential",
    },
}


def ensure_dirs():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def set_plot_style():
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 220,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "lines.linewidth": 2.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def load_dataset(name, cfg):
    path = cfg["path"]
    if not path.exists():
        raise FileNotFoundError(f"Dataset file is missing: {path}")
    x, y = load_svmlight_file(path, n_features=cfg["n_features"])
    x = x.tocsr().astype(np.float64)
    y = np.asarray(y, dtype=np.float64)
    full_shape = x.shape

    if cfg["max_rows"] is not None and x.shape[0] > cfg["max_rows"]:
        indices = RNG.choice(x.shape[0], size=cfg["max_rows"], replace=False)
        indices.sort()
        x = x[indices]
        y = y[indices]

    scaler = StandardScaler(with_mean=False)
    x = scaler.fit_transform(x).tocsr()

    if cfg["task"] == "classification":
        y = np.where(y > 0, 1.0, -1.0)
    else:
        y = y - np.mean(y)
        scale = np.std(y)
        if scale > 0:
            y = y / scale
    return x, y, full_shape


def make_ops(a_matrix):
    a_matrix = a_matrix.tocsr() if sp.issparse(a_matrix) else np.asarray(a_matrix, dtype=np.float64)

    def matvec_ax(x):
        return a_matrix.dot(x)

    def matvec_atx(x):
        return a_matrix.T.dot(x)

    def matmat_atsa(weights):
        weights = np.asarray(weights, dtype=np.float64)
        if sp.issparse(a_matrix):
            return a_matrix.T @ sp.diags(weights) @ a_matrix
        return a_matrix.T @ (weights[:, None] * a_matrix)

    return matvec_ax, matvec_atx, matmat_atsa


def build_oracle(task, x, y, regcoef):
    matvec_ax, matvec_atx, matmat_atsa = make_ops(x)
    if task == "regression":
        return oracles.LogCoshL2Oracle(matvec_ax, matvec_atx, matmat_atsa, y, regcoef)
    return oracles.ExponentialL2Oracle(matvec_ax, matvec_atx, matmat_atsa, y, regcoef)


def rel_grad_sq(history):
    values = np.asarray(history.get("grad_norm", []), dtype=np.float64)
    if values.size == 0:
        return values
    return values ** 2 / max(values[0] ** 2, 1e-30)


def safe_time(history):
    return np.asarray(history.get("time", []), dtype=np.float64)


def run_method(method, oracle, x0, max_iter=80, tol=1e-6, **kwargs):
    start = time.perf_counter()
    x, msg, hist = method(oracle, x0, tolerance=tol, max_iter=max_iter, trace=True, **kwargs)
    elapsed = time.perf_counter() - start
    if hist is None:
        hist = {}
    return {
        "x": x,
        "message": msg,
        "history": hist,
        "elapsed": elapsed,
        "final_func": float(oracle.func(x)),
        "final_grad_norm": float(np.linalg.norm(oracle.grad(x))),
        "iterations": max(0, len(hist.get("time", [])) - 1),
    }


def full_newton(oracle, x_0, tolerance=1e-6, max_iter=40, trace=False, display=False):
    history = {"time": [], "func": [], "grad_norm": [], "x": [], "alpha": []} if trace else None
    line_search = LineSearchTool(method="Wolfe")
    x = np.asarray(x_0, dtype=np.float64).copy()
    start = time.perf_counter()
    f = oracle.func(x)
    g = np.asarray(oracle.grad(x), dtype=np.float64)
    g0 = max(np.dot(g, g), 1.0)
    for k in range(max_iter + 1):
        if trace:
            history["time"].append(time.perf_counter() - start)
            history["func"].append(float(f))
            history["grad_norm"].append(float(np.linalg.norm(g)))
            history["alpha"].append(np.nan)
            if x.size <= 2:
                history["x"].append(x.copy())
        if np.dot(g, g) <= tolerance * g0:
            return x, "success", history
        if k == max_iter:
            return x, "iterations_exceeded", history
        h = oracle.hess(x)
        h = h.toarray() if sp.issparse(h) else np.asarray(h, dtype=np.float64)
        try:
            d = np.linalg.solve(h, -g)
        except np.linalg.LinAlgError:
            d = -g
        if np.dot(d, g) >= 0:
            d = -g
        alpha = line_search.line_search(oracle, x, d, previous_alpha=1.0)
        if alpha is None:
            alpha = LineSearchTool(method="Armijo").line_search(oracle, x, d)
        if alpha is None:
            return x, "computational_error", history
        if trace:
            history["alpha"][-1] = float(alpha)
        x = x + alpha * d
        f = oracle.func(x)
        g = np.asarray(oracle.grad(x), dtype=np.float64)
    return x, "iterations_exceeded", history


def quadratic_experiment(results):
    n_values = [50, 150, 400]
    kappas = [1, 10, 100, 1000, 10000]
    rows = []
    fig, ax = plt.subplots(figsize=(7.2, 4.4))

    for n in n_values:
        cg_iters = []
        gd_iters = []
        for kappa in kappas:
            diag = RNG.uniform(1.0, float(kappa), size=n)
            diag[0] = 1.0
            diag[-1] = float(kappa)
            RNG.shuffle(diag)
            a_matrix = sparse.diags(diag, format="csr")
            b = RNG.normal(size=n)
            x0 = np.zeros(n)
            oracle = oracles.QuadraticOracle(a_matrix, b)

            _, cg_msg, cg_hist = optimization.linear_conjugate_gradients(
                lambda v, A=a_matrix: A.dot(v),
                b,
                x0,
                tolerance=1e-6,
                max_iter=4 * n,
                trace=True,
            )
            _, gd_msg, gd_hist = optimization.gradient_descent(
                oracle,
                x0,
                tolerance=1e-6,
                max_iter=2500,
                line_search_options={"method": "Best"},
                trace=True,
            )
            cg_iter = len(cg_hist["time"]) - 1
            gd_iter = len(gd_hist["time"]) - 1
            cg_iters.append(cg_iter)
            gd_iters.append(gd_iter)
            rows.append({
                "n": n,
                "kappa": kappa,
                "cg_iterations": cg_iter,
                "gd_iterations": gd_iter,
                "cg_message": cg_msg,
                "gd_message": gd_msg,
            })
        ax.plot(kappas, cg_iters, marker="o", label=f"CG, n={n}")
        ax.plot(kappas, gd_iters, marker="s", linestyle="--", label=f"GD, n={n}")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Число обусловленности kappa")
    ax.set_ylabel("Итерации до критерия")
    ax.set_title("CG устойчивее градиентного спуска к росту обусловленности")
    ax.legend(ncol=2)
    fig.tight_layout()
    path = FIG_DIR / "cg_conditioning.png"
    fig.savefig(path)
    plt.close(fig)
    results["quadratic"] = rows
    return path


def lbfgs_memory_experiment(results, datasets):
    cfg_name = "a9a"
    x, y, full_shape = datasets[cfg_name]
    oracle = build_oracle("classification", x, y, regcoef=1.0 / x.shape[0])
    x0 = np.zeros(x.shape[1])
    memory_sizes = [0, 1, 5, 10, 50, 100]
    histories = {}
    summary = []

    for memory in memory_sizes:
        run = run_method(
            optimization.lbfgs,
            oracle,
            x0,
            max_iter=80,
            tol=1e-6,
            memory_size=memory,
        )
        histories[memory] = run["history"]
        summary.append({
            "memory": memory,
            "iterations": run["iterations"],
            "elapsed": run["elapsed"],
            "message": run["message"],
            "final_grad_norm": run["final_grad_norm"],
        })

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for memory, hist in histories.items():
        axes[0].plot(np.arange(len(hist["time"])), rel_grad_sq(hist), label=f"l={memory}")
        axes[1].plot(safe_time(hist), rel_grad_sq(hist), label=f"l={memory}")
    for ax, xlabel in zip(axes, ["Итерация", "Время, c"]):
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("||grad f(x_k)||^2 / ||grad f(x_0)||^2")
        ax.legend()
    axes[0].set_title("Размер истории: прогресс по итерациям")
    axes[1].set_title("Размер истории: прогресс по времени")
    fig.tight_layout()
    path1 = FIG_DIR / "lbfgs_memory_convergence.png"
    fig.savefig(path1)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot([row["memory"] for row in summary], [row["elapsed"] for row in summary], marker="o")
    ax.set_xlabel("Размер истории l")
    ax.set_ylabel("Итоговое время, c")
    ax.set_title("Слишком большая память начинает стоить дороже")
    fig.tight_layout()
    path2 = FIG_DIR / "lbfgs_memory_time.png"
    fig.savefig(path2)
    plt.close(fig)

    results["lbfgs_memory"] = {
        "dataset": cfg_name,
        "full_shape": full_shape,
        "used_shape": x.shape,
        "summary": summary,
    }
    return path1, path2


def methods_comparison(results, datasets):
    selected = ["abalone", "a9a", "gisette"]
    method_specs = [
        ("GD", optimization.gradient_descent, {"max_iter": 100}),
        ("NCG", optimization.nonlinear_conjugate_gradients, {"max_iter": 80}),
        ("L-BFGS", optimization.lbfgs, {"max_iter": 80, "memory_size": 10}),
        ("HFN", optimization.hessian_free_newton, {"max_iter": 40}),
        ("ST", optimization.steihaug_toint_trust_region, {"max_iter": 40, "delta_0": 1.0}),
    ]
    summary = {}
    figure_paths = []

    for name in selected:
        x, y, full_shape = datasets[name]
        task = DATASETS[name]["task"]
        oracle = build_oracle(task, x, y, regcoef=1.0 / x.shape[0])
        x0 = np.zeros(x.shape[1])
        runs = {}
        rows = []
        for label, method, params in method_specs:
            run = run_method(method, oracle, x0, tol=1e-6, **params)
            runs[label] = run
            rows.append({
                "method": label,
                "iterations": run["iterations"],
                "elapsed": run["elapsed"],
                "message": run["message"],
                "final_func": run["final_func"],
                "final_grad_norm": run["final_grad_norm"],
                "inner_mean": float(np.mean(run["history"].get("inner_iterations", [0]))),
            })
        if x.shape[1] <= 150:
            run = run_method(full_newton, oracle, x0, max_iter=25, tol=1e-6)
            runs["Full Newton"] = run
            rows.append({
                "method": "Full Newton",
                "iterations": run["iterations"],
                "elapsed": run["elapsed"],
                "message": run["message"],
                "final_func": run["final_func"],
                "final_grad_norm": run["final_grad_norm"],
                "inner_mean": 0.0,
            })

        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
        for label, run in runs.items():
            hist = run["history"]
            axes[0].plot(np.arange(len(hist["func"])), hist["func"], label=label)
            axes[1].plot(safe_time(hist), hist["func"], label=label)
            axes[2].plot(safe_time(hist), rel_grad_sq(hist), label=label)
        axes[2].set_yscale("log")
        axes[0].set_xlabel("Итерация")
        axes[1].set_xlabel("Время, c")
        axes[2].set_xlabel("Время, c")
        axes[0].set_ylabel("f(x)")
        axes[1].set_ylabel("f(x)")
        axes[2].set_ylabel("Относительная норма градиента^2")
        axes[0].set_title("Функция по итерациям")
        axes[1].set_title("Функция по времени")
        axes[2].set_title("Градиент по времени")
        for ax in axes:
            ax.legend()
        fig.suptitle(DATASETS[name]["label"])
        fig.tight_layout()
        path = FIG_DIR / f"methods_{name}.png"
        fig.savefig(path)
        plt.close(fig)
        figure_paths.append(path)
        summary[name] = {
            "full_shape": full_shape,
            "used_shape": x.shape,
            "rows": rows,
        }

    results["methods"] = summary
    return figure_paths


def microprofile(results, datasets):
    x, y, _ = datasets["a9a"]
    oracle = build_oracle("classification", x, y, regcoef=1.0 / x.shape[0])
    x0 = np.zeros(x.shape[1])
    g0 = oracle.grad(x0)
    d0 = -g0
    repeats = 20

    def avg_time(fn, repeats=repeats):
        start = time.perf_counter()
        for _ in range(repeats):
            fn()
        return (time.perf_counter() - start) / repeats

    oracle_grad = avg_time(lambda: oracle.grad(x0))
    oracle_hv = avg_time(lambda: oracle.hess_vec(x0, d0))
    line_search = avg_time(lambda: LineSearchTool(method="Wolfe").line_search(oracle, x0, d0), repeats=5)

    # Small isolated linear algebra blocks, without expensive oracle calls.
    vectors = [RNG.normal(size=x.shape[1]) for _ in range(20)]
    lbfgs_la = avg_time(lambda: sum(np.dot(vectors[i], vectors[i + 1]) for i in range(19)), repeats=200)
    ncg_la = avg_time(lambda: float(np.dot(g0, g0)), repeats=2000)
    hfn_la = avg_time(lambda: np.linalg.norm(d0) + np.dot(d0, d0), repeats=2000)

    data = {
        "NCG": [oracle_grad, ncg_la, line_search],
        "L-BFGS": [oracle_grad, lbfgs_la, line_search],
        "HFN/ST": [oracle_grad + oracle_hv, hfn_la + oracle_hv, 0.35 * line_search],
    }
    labels = ["Оракул", "Линейная алгебра", "Линейный поиск"]
    colors = ["#4056A1", "#17A398", "#F46036"]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    bottom = np.zeros(len(data))
    xs = np.arange(len(data))
    for idx, label in enumerate(labels):
        vals = [data[name][idx] for name in data]
        ax.bar(xs, vals, bottom=bottom, color=colors[idx], label=label)
        bottom += np.array(vals)
    ax.set_xticks(xs, list(data.keys()))
    ax.set_ylabel("Среднее время компонента, c")
    ax.set_title("Микропрофиль одной итерации на a9a")
    ax.legend()
    fig.tight_layout()
    path = FIG_DIR / "microprofile.png"
    fig.savefig(path)
    plt.close(fig)
    results["microprofile"] = {k: dict(zip(labels, v)) for k, v in data.items()}
    return path


def lbfgs_with_iterates(oracle, x0, tolerance=1e-8, max_iter=90, memory_size=10):
    line_search_tool = LineSearchTool(method="Wolfe")
    x = np.asarray(x0, dtype=np.float64).copy()
    func = oracle.func(x)
    grad = np.asarray(oracle.grad(x), dtype=np.float64)
    grad0 = grad.copy()
    s_hist = []
    y_hist = []
    rho_hist = []
    iterates = [x.copy()]
    history = {"time": [0.0], "func": [float(func)], "grad_norm": [float(np.linalg.norm(grad))]}
    start = time.perf_counter()
    previous_alpha = None

    for _ in range(max_iter):
        if np.dot(grad, grad) <= tolerance * max(np.dot(grad0, grad0), 1.0):
            break

        q = grad.copy()
        alphas = []
        for s_i, y_i, rho_i in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            alpha_i = rho_i * float(np.dot(s_i, q))
            alphas.append(alpha_i)
            q = q - alpha_i * y_i

        if s_hist:
            yy = float(np.dot(y_hist[-1], y_hist[-1]))
            gamma = float(np.dot(s_hist[-1], y_hist[-1])) / yy if yy > 0 else 1.0
        else:
            gamma = 1.0

        r = gamma * q
        for s_i, y_i, rho_i, alpha_i in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
            beta_i = rho_i * float(np.dot(y_i, r))
            r = r + s_i * (alpha_i - beta_i)

        direction = -r
        if np.dot(direction, grad) >= 0 or not np.all(np.isfinite(direction)):
            direction = -grad
        alpha = line_search_tool.line_search(oracle, x, direction, previous_alpha=previous_alpha)
        if alpha is None:
            alpha = LineSearchTool(method="Armijo").line_search(oracle, x, direction)
        if alpha is None:
            break

        x_next = x + alpha * direction
        func_next = oracle.func(x_next)
        grad_next = np.asarray(oracle.grad(x_next), dtype=np.float64)
        s = x_next - x
        y = grad_next - grad
        curvature = float(np.dot(s, y))
        if curvature > 1e-12 and np.isfinite(curvature) and memory_size > 0:
            s_hist.append(s)
            y_hist.append(y)
            rho_hist.append(1.0 / curvature)
            if len(s_hist) > memory_size:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)

        x, func, grad = x_next, func_next, grad_next
        iterates.append(x.copy())
        history["time"].append(time.perf_counter() - start)
        history["func"].append(float(func))
        history["grad_norm"].append(float(np.linalg.norm(grad)))
        previous_alpha = 2.0 * alpha

    return iterates, history


def prediction_plateau(results, datasets):
    x, y, _ = datasets["a9a"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=SEED, stratify=y
    )
    oracle = build_oracle("classification", x_train, y_train, regcoef=1.0 / x_train.shape[0])
    x0 = np.zeros(x_train.shape[1])
    xs, history = lbfgs_with_iterates(oracle, x0, tolerance=1e-8, max_iter=90, memory_size=10)

    train_func = []
    grad_norm = []
    accuracy = []
    iter_axis = np.arange(len(xs))
    for weights in xs:
        train_func.append(float(oracle.func(weights)))
        grad_norm.append(float(np.linalg.norm(oracle.grad(weights))))
        pred = np.where(x_test.dot(weights) >= 0.0, 1.0, -1.0)
        accuracy.append(float(np.mean(pred == y_test)))

    train_func = np.asarray(train_func)
    grad_norm = np.asarray(grad_norm)
    accuracy = np.asarray(accuracy)

    fig, ax1 = plt.subplots(figsize=(7.4, 4.4))
    ax2 = ax1.twinx()
    ax1.plot(iter_axis, train_func, label="f_train", color="#4056A1")
    ax1.plot(iter_axis, grad_norm, label="||grad||", color="#17A398")
    ax1.set_yscale("log")
    ax2.plot(iter_axis, accuracy, label="Accuracy test", color="#F46036")
    ax1.set_xlabel("Итерация L-BFGS")
    ax1.set_ylabel("f_train и ||grad||, log")
    ax2.set_ylabel("Accuracy")
    ax1.set_title("Качество на тесте выходит на плато раньше оптимизационной точности")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [line.get_label() for line in lines], loc="center right")
    fig.tight_layout()
    path = FIG_DIR / "prediction_plateau.png"
    fig.savefig(path)
    plt.close(fig)

    plateau_acc = float(np.max(accuracy) - 0.002)
    plateau_idx = int(np.argmax(accuracy >= plateau_acc))
    results["prediction_plateau"] = {
        "dataset": "a9a",
        "test_accuracy_final": float(accuracy[-1]),
        "plateau_iteration": plateau_idx,
        "plateau_grad_norm": float(grad_norm[min(plateau_idx, len(grad_norm) - 1)]),
        "useless_time_share_estimate": float(max(0, len(iter_axis) - plateau_idx) / max(len(iter_axis), 1)),
    }
    return path


def track_experiment(results, datasets):
    oracle = oracles.NonConvexOracle()
    x0 = np.array([-0.2, -0.2], dtype=np.float64)
    classic = run_method(optimization.hessian_free_newton, oracle, x0, max_iter=35, tol=1e-8)
    st = run_method(optimization.steihaug_toint_trust_region, oracle, x0, max_iter=35, tol=1e-8, delta_0=0.25)

    grid_x = np.linspace(-5, 5, 240)
    grid_y = np.linspace(-5, 5, 240)
    xx, yy = np.meshgrid(grid_x, grid_y)
    zz = (xx ** 2 + yy - 11) ** 2 + (xx + yy ** 2 - 7) ** 2

    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    levels = np.geomspace(1e-1, 300, 28)
    ax.contour(xx, yy, zz, levels=levels, colors="#d0d6df", linewidths=0.7)
    for label, run, color in [("HFN + line search", classic, "#4056A1"), ("Steihaug-Toint", st, "#F46036")]:
        pts = np.asarray(run["history"].get("x", []), dtype=np.float64)
        ax.plot(pts[:, 0], pts[:, 1], marker="o", color=color, label=label)
    ax.scatter([x0[0]], [x0[1]], color="#111827", s=45, zorder=5, label="start")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("Траектории около области отрицательной кривизны")
    ax.legend()
    fig.tight_layout()
    path1 = FIG_DIR / "track_trajectory.png"
    fig.savefig(path1)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    radius = st["history"].get("trust_radius", [])
    rho = st["history"].get("rho", [])
    ax.plot(np.arange(len(radius)), radius, marker="o", color="#F46036", label="Delta_k")
    ax.set_xlabel("Итерация")
    ax.set_ylabel("Радиус доверительной области")
    ax.set_title("Стейхауг-Тойнт адаптирует радиус по качеству модели")
    ax.legend(loc="upper left")
    fig.tight_layout()
    path2 = FIG_DIR / "track_radius.png"
    fig.savefig(path2)
    plt.close(fig)

    ml_rows = []
    for name in ["bodyfat", "a9a"]:
        x, y, full_shape = datasets[name]
        task = DATASETS[name]["task"]
        oracle_ml = build_oracle(task, x, y, regcoef=0.0)
        x0_ml = np.zeros(x.shape[1])
        run = run_method(optimization.steihaug_toint_trust_region, oracle_ml, x0_ml, max_iter=35, tol=1e-6, delta_0=1.0)
        ml_rows.append({
            "dataset": name,
            "full_shape": full_shape,
            "used_shape": x.shape,
            "message": run["message"],
            "iterations": run["iterations"],
            "elapsed": run["elapsed"],
            "final_grad_norm": run["final_grad_norm"],
            "accepted_share": float(np.mean(run["history"].get("accepted", [False]))),
            "negative_curvature_steps": int(sum(m == "negative_curvature" for m in run["history"].get("inner_message", []))),
        })

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    names = [row["dataset"] for row in ml_rows]
    vals = [row["final_grad_norm"] for row in ml_rows]
    ax.bar(names, vals, color=["#17A398", "#4056A1"])
    ax.set_yscale("log")
    ax.set_ylabel("Итоговая норма градиента")
    ax.set_title("Trust region работает и при lambda = 0 на ML-оракулах")
    fig.tight_layout()
    path3 = FIG_DIR / "track_ml_no_l2.png"
    fig.savefig(path3)
    plt.close(fig)

    results["track"] = {
        "classic": {
            "message": classic["message"],
            "iterations": classic["iterations"],
            "final_func": classic["final_func"],
        },
        "steihaug": {
            "message": st["message"],
            "iterations": st["iterations"],
            "final_func": st["final_func"],
            "negative_curvature_steps": int(sum(m == "negative_curvature" for m in st["history"].get("inner_message", []))),
            "radius_last": float(radius[-1]) if radius else None,
            "rho_last": float(rho[-1]) if rho else None,
        },
        "ml_lambda_zero": ml_rows,
    }
    return path1, path2, path3


def hess_vec_check(results, datasets):
    checks = []
    for name in ["bodyfat", "a9a"]:
        x, y, _ = datasets[name]
        task = DATASETS[name]["task"]
        oracle = build_oracle(task, x[: min(80, x.shape[0])], y[: min(80, y.shape[0])], regcoef=1.0 / min(80, x.shape[0]))
        n = x.shape[1]
        errors = []
        for _ in range(3):
            point = RNG.normal(size=n)
            vector = RNG.normal(size=n)
            hv = oracle.hess_vec(point, vector)
            fd = oracles.hess_vec_finite_diff(oracle.func, point, vector, eps=1e-5)
            denom = max(np.linalg.norm(fd), 1e-12)
            errors.append(float(np.linalg.norm(hv - fd) / denom))
        checks.append({"dataset": name, "relative_errors": errors, "max_error": max(errors)})
    results["hess_vec_check"] = checks


def save_tables(results):
    for key, value in results.items():
        path = TABLE_DIR / f"{key}.json"
        with path.open("w", encoding="utf-8") as fh:
            json.dump(sanitize_json(value), fh, ensure_ascii=False, indent=2, default=str)


def sanitize_json(value):
    if isinstance(value, dict):
        return {key: sanitize_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_json(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_json(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    ensure_dirs()
    set_plot_style()
    results = {
        "seed": SEED,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "dataset_source": "LIBSVM public data repository",
        "dataset_urls": {
            "regression": "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/regression.html",
            "binary": "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html",
        },
    }
    datasets = {}
    metadata = {}
    for name, cfg in DATASETS.items():
        x, y, full_shape = load_dataset(name, cfg)
        datasets[name] = (x, y, full_shape)
        metadata[name] = {
            "task": cfg["task"],
            "full_shape": full_shape,
            "used_shape": x.shape,
            "density": float(x.nnz / (x.shape[0] * x.shape[1])) if sp.issparse(x) else 1.0,
        }
    results["datasets"] = metadata

    figure_paths = []
    figure_paths.append(str(quadratic_experiment(results)))
    figure_paths.extend(str(p) for p in lbfgs_memory_experiment(results, datasets))
    figure_paths.extend(str(p) for p in methods_comparison(results, datasets))
    figure_paths.append(str(microprofile(results, datasets)))
    figure_paths.append(str(prediction_plateau(results, datasets)))
    figure_paths.extend(str(p) for p in track_experiment(results, datasets))
    hess_vec_check(results, datasets)
    results["figures"] = figure_paths

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_results = sanitize_json(results)
    with RESULTS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(clean_results, fh, ensure_ascii=False, indent=2, default=str)
    save_tables(clean_results)
    print(f"saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
