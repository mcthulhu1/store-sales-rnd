"""Финал: абляция итоговой модели E2_calendar - по очереди убираю одну группу календарных признаков.

Запуск из корня (после scripts/reproduce.sh, он пересоздает E2_calendar в outputs/final/reproduce/):
    uv run --frozen python scripts/final_ablation.py

Правило: итоговая модель от результата не меняется, абляция только оценивает
вклад групп (в ДЗ №2 абляции были от E3_full, вклад групп в E2_calendar не измерялся).
Сравнение на одном seed, как в ДЗ №2: рост = RMSLE(без группы) - RMSLE(E2_calendar),
> 0 - группа полезна.

Пишет outputs/final/ablation_summary.csv (по группам), outputs/final/ablation_by_fold.csv
и график outputs/final/plots/ablation.png. Флаг --no-train пересобирает сводку без обучения.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

# без подсказки MLflow для ИИ-агентов в выводе
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "outputs" / "final"
GROUPS = ["long_weekend", "local_holiday", "payday"]
SEEDS = [7, 42, 2024]
# дни из анализа ошибок ДЗ №1-2 (последний фолд): длинные выходные и дни после зарплаты
LONG_WEEKEND_DAYS = pd.to_datetime(["2017-08-12", "2017-08-13"])
PAYDAY_DAYS = pd.to_datetime(["2017-07-31", "2017-08-01"])
PRED_ROWS = 1782 * 16  # прогнозы последнего фолда: 1782 ряда x 16 дней
LAST_FOLD_DAYS = pd.date_range("2017-07-31", "2017-08-15")
# поля конфига, которые у абляции и E2_calendar законно разные
CONFIG_OWN = {"mlflow", "output_dir", "experiment_id", "hypothesis", "extra_features"}


def run_dir(experiment, seed):
    if experiment == "E2_calendar":
        return FINAL / "reproduce" / experiment / f"seed{seed}"
    return FINAL / "ablation" / experiment / f"seed{seed}"


def prepare_mlflow():
    import mlflow

    db, artifacts = FINAL / "mlflow_ablation.db", FINAL / "mlartifacts_ablation"
    db.unlink(missing_ok=True)
    shutil.rmtree(artifacts, ignore_errors=True)
    artifacts.mkdir(parents=True)
    mlflow.set_tracking_uri(f"sqlite:///{db}")
    mlflow.create_experiment("store-sales-final-ablation", artifact_location=artifacts.as_uri())


def train(experiment, seed):
    config = f"configs/final/{experiment}__seed{seed}.yaml"
    print(f"=== обучение {config}", flush=True)
    logs = FINAL / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / f"{experiment}__seed{seed}.log", "w") as log:
        done = subprocess.run(
            [sys.executable, "src/train.py", "--config", config],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if done.returncode != 0:
        sys.exit(f"train.py упал на {config}")


def load(experiment, seed):
    """RMSLE LightGBM по 4 фолдам, периоды и прогнозы последнего фолда; битые входы - отказ."""
    import numpy as np

    path = run_dir(experiment, seed)
    results = pd.read_csv(path / "results_by_fold.csv", float_precision="round_trip")
    lgbm = results[results["model"] == "lightgbm"]
    if sorted(lgbm["fold"]) != [0, 1, 2, 3] or not np.isfinite(lgbm["rmsle"].to_numpy(float)).all():
        sys.exit(f"неполные или нечисловые результаты {path}")
    periods = lgbm.set_index("fold")["period"]
    pred = pd.read_csv(path / "val_predictions_last_fold.csv", parse_dates=["date"])
    keys = ["date", "store_nbr", "family"]
    if (
        len(pred) != PRED_ROWS
        or pred[keys].isna().any().any()
        or pred.duplicated(keys).any()
        or not pred["date"]
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
        .equals(pd.Series(LAST_FOLD_DAYS, name="date"))
        or not np.isfinite(pred[["sales", "lightgbm"]].to_numpy(float)).all()
    ):
        sys.exit(
            f"неполные прогнозы {path}: нужно {PRED_ROWS} строк за 2017-07-31..08-15"
            " без пустых ключей, дублей и NaN"
        )
    pred = pred.sort_values(keys).reset_index(drop=True)
    config = json.loads((path / "config_used.json").read_text())
    return lgbm.set_index("fold")["rmsle"], periods, pred, config


def bias_pct(pred, days):
    part = pred[pred["date"].isin(days)]
    return 100 * (part["lightgbm"].sum() / part["sales"].sum() - 1)


def check_same_validation(full, ablated, label):
    """Сравниваемые запуски: те же периоды фолдов, те же строки и факты последнего фолда."""
    (_, full_periods, full_pred, full_cfg), (_, abl_periods, abl_pred, abl_cfg) = full, ablated
    keys = ["date", "store_nbr", "family", "sales"]
    if not full_periods.equals(abl_periods) or not full_pred[keys].equals(abl_pred[keys]):
        sys.exit(f"{label}: другие периоды или факты validation, сравнивать нельзя")
    # происхождение: E2_calendar с полным календарем, абляция - тот же конфиг без одной группы
    group = label.split("/")[0].removeprefix("F_E2_minus_")
    same = {k: v for k, v in full_cfg.items() if k not in CONFIG_OWN}
    if (
        full_cfg.get("experiment_id") != "E2_calendar"
        or full_cfg.get("extra_features") != GROUPS
        or same != {k: v for k, v in abl_cfg.items() if k not in CONFIG_OWN}
        or abl_cfg.get("extra_features") != [g for g in GROUPS if g != group]
    ):
        sys.exit(f"{label}: конфиг не E2_calendar без группы {group}, сравнивать нельзя")


def current_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    except FileNotFoundError:
        return "no-git"
    return out.stdout.strip() if out.returncode == 0 else "no-git"


def plot(summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 3.2))
    y = range(len(summary))
    mean = summary["rmsle_growth_mean"]
    err = [mean - summary["rmsle_growth_min"], summary["rmsle_growth_max"] - mean]
    ax.barh(y, mean, xerr=err, color="#4c72b0", capsize=4)
    ax.axvline(0, color="black", lw=0.8)
    # порог ДЗ №2 - размах среднего RMSLE baseline по seed (outputs/hw2/experiments.csv)
    hw2 = pd.read_csv(ROOT / "outputs" / "hw2" / "experiments.csv")
    threshold = float(hw2["threshold"].iloc[0])
    ax.axvline(threshold, color="grey", ls="--", lw=1, label=f"порог ДЗ №2 ({threshold:.5f})")
    ax.set_yticks(list(y), [f"без {g}" for g in summary["removed"]])
    ax.invert_yaxis()
    ax.set_xlabel("рост RMSLE против E2_calendar (среднее, min-max по 3 seed)")
    ax.set_title("Абляция итоговой модели: > 0 - без группы хуже")
    ax.legend(loc="lower right")
    fig.tight_layout()
    (FINAL / "plots").mkdir(parents=True, exist_ok=True)
    fig.savefig(FINAL / "plots" / "ablation.png", dpi=110)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-train", action="store_true", help="только пересобрать сводку")
    args = parser.parse_args()
    os.chdir(ROOT)
    # старые сводки удаляются до любых проверок: при отказе не останется прежнего результата
    for name in ["ablation_summary.csv", "ablation_by_fold.csv", "plots/ablation.png"]:
        (FINAL / name).unlink(missing_ok=True)
    # baseline абляции - E2_calendar из reproduce.sh: он должен быть успешным и с этого же коммита
    env_path = FINAL / "reproduce_env.json"
    if not env_path.exists():
        sys.exit("нет outputs/final/reproduce_env.json: сначала scripts/reproduce.sh")
    env = json.loads(env_path.read_text())
    if not env.get("required_passed"):
        sys.exit("scripts/reproduce.sh не прошел обязательные проверки")
    if env["git"]["commit"] != current_commit():
        sys.exit(
            f"reproduce.sh запускался на коммите {env['git']['commit']}, сейчас {current_commit()}:"
            " перезапустите scripts/reproduce.sh"
        )
    for seed in SEEDS:
        if not (run_dir("E2_calendar", seed) / "results_by_fold.csv").exists():
            sys.exit("нет outputs/final/reproduce: сначала scripts/reproduce.sh")
    if not args.no_train:
        prepare_mlflow()
        shutil.rmtree(FINAL / "ablation", ignore_errors=True)
        for group in GROUPS:
            for seed in SEEDS:
                train(f"F_E2_minus_{group}", seed)

    by_fold, summary = [], []
    for group in GROUPS:
        experiment = f"F_E2_minus_{group}"
        deltas, bias_lw, bias_pd = [], [], []
        for seed in SEEDS:
            full_run, abl_run = load("E2_calendar", seed), load(experiment, seed)
            check_same_validation(full_run, abl_run, f"{experiment}/seed{seed}")
            full, ablated = full_run[0], abl_run[0]
            full_lw, full_pd = (
                bias_pct(full_run[2], LONG_WEEKEND_DAYS),
                bias_pct(full_run[2], PAYDAY_DAYS),
            )
            abl_lw, abl_pd = (
                bias_pct(abl_run[2], LONG_WEEKEND_DAYS),
                bias_pct(abl_run[2], PAYDAY_DAYS),
            )
            delta = ablated - full
            for fold, value in delta.items():
                by_fold.append(
                    {"removed": group, "seed": seed, "fold": fold, "rmsle_growth": value}
                )
            deltas.append(ablated.mean() - full.mean())
            bias_lw.append((full_lw, abl_lw))
            bias_pd.append((full_pd, abl_pd))
        deltas = pd.Series(deltas, index=SEEDS)
        summary.append(
            {
                "removed": group,
                "rmsle_growth_mean": deltas.mean(),
                "rmsle_growth_min": deltas.min(),
                "rmsle_growth_max": deltas.max(),
                "seeds_worse": int((deltas > 0).sum()),
                "n_seeds": len(SEEDS),
                "bias_12_13_aug_e2_pct": sum(b[0] for b in bias_lw) / len(SEEDS),
                "bias_12_13_aug_without_pct": sum(b[1] for b in bias_lw) / len(SEEDS),
                "bias_31jul_1aug_e2_pct": sum(b[0] for b in bias_pd) / len(SEEDS),
                "bias_31jul_1aug_without_pct": sum(b[1] for b in bias_pd) / len(SEEDS),
            }
        )
    pd.DataFrame(by_fold).to_csv(FINAL / "ablation_by_fold.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(FINAL / "ablation_summary.csv", index=False)
    plot(summary)
    with pd.option_context("display.width", 200):
        print(summary.round(5).to_string(index=False))
        fold_view = pd.DataFrame(by_fold).pivot_table(
            index=["removed", "seed"], columns="fold", values="rmsle_growth"
        )
        print(fold_view.round(5))


if __name__ == "__main__":
    main()
