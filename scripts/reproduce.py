"""Финал: воспроизведение итогового результата одной командой и сверка с эталоном ДЗ №2.

Запуск из корня репозитория: uv run --frozen bash scripts/reproduce.sh [--allow-dirty]

Что делает:
1. Записывает окружение, проверяет загрузку LightGBM и md5 данных (configs/data_md5.json).
2. Заново обучает baseline (E0_baseline) и итоговую модель (E2_calendar) на 4 фолдах с 3 seed
   (configs/final/*.yaml -> outputs/final/reproduce/, своя база MLflow outputs/final/mlflow.db).
3. Сверяет результаты с закоммиченным эталоном outputs/hw2/<эксперимент>/seed<N>/results_by_fold.csv
   (эталон только читается) по ключу эксперимент / seed / фолд / модель,
   с допусками ниже (TOL_*).
4. Проверяет выводы: RQ1 (LightGBM лучше наивных на всех фолдах, критерий ДЗ №1)
   и исход критерия ДЗ №2 для E2_calendar (RQ3).
5. Сохраняет модель E2_calendar seed 42 фолда 3 (ее описывает MODEL_CARD.md)
   и проверяет, что она дает тот же RMSLE.
6. Пишет outputs/final/reproduce_check.csv и outputs/final/reproduce_env.json.
   Код возврата 1, если не прошла обязательная проверка (колонка required).
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

# без подсказки MLflow для ИИ-агентов в выводе
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
FINAL = ROOT / "outputs" / "final"
RUNS = FINAL / "reproduce"
EXPERIMENTS = ["E0_baseline", "E2_calendar"]
BASELINE, CHOSEN = "E0_baseline", "E2_calendar"
SEEDS = [7, 42, 2024]
MODELS = ["lightgbm", "moving_average_28", "seasonal_naive_7"]
METRICS = ["rmsle", "mae", "ci_low", "ci_high"]

# Допуски и что обязательно на какой платформе - REPORT.md, раздел 12.
# наивные прогнозы не зависят от seed и платформы: отличие только в последних битах float
TOL_NAIVE = 1e-12
# LightGBM на эталонной платформе (deterministic: true, тот же seed)
TOL_EXACT = 1e-9
# LightGBM на другой платформе: порядок разброса RMSLE по seed (0.0006-0.0012, HW2.md)
TOL_PLATFORM = 2e-3
REFERENCE_PLATFORM = {
    "system": "Darwin",
    "machine": "arm64",
    "python": "3.11.14",
    "lightgbm": "4.6.0",
}

MODEL_CARD_SEED, MODEL_CARD_FOLD = 42, 3


def fail_exit(message):
    print(f"ОШИБКА: {message}", file=sys.stderr)
    sys.exit(1)


def environment():
    try:
        import lightgbm  # noqa: F401
    except OSError as exc:  # на macOS без Homebrew libomp
        fail_exit(f"LightGBM не загружается ({exc}). На macOS нужен OpenMP: brew install libomp")
    versions = {
        name: importlib.metadata.version(name)
        for name in ["lightgbm", "numpy", "pandas", "mlflow", "pyyaml"]
    }
    cpu = platform.processor()
    if platform.system() == "Darwin":
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        )
        cpu = out.stdout.strip() or cpu
    env = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        **versions,
    }
    env["reference_platform"] = all(env[k] == v for k, v in REFERENCE_PLATFORM.items())
    return env


def git_state():
    """Коммит и незакоммиченные изменения. Без git (архив, контейнер): no-git, dirty None."""

    def run(*args):
        try:
            out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        except FileNotFoundError:  # git не установлен
            return None
        # без strip: в --porcelain первые 2 символа - статус, ведущий пробел значим (" D путь")
        return out.stdout if out.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    if commit is None:
        # reproduce_docker.sh передает коммит, из которого сделан git archive. Это заявленный хеш:
        # без .git чистоту дерева здесь не проверить, поэтому dirty None
        source = os.environ.get("SOURCE_COMMIT")
        if source:
            return {"commit": source, "dirty": None, "changed_files": [], "source": "SOURCE_COMMIT"}
        return {"commit": "no-git", "dirty": None, "changed_files": []}
    commit = commit.strip()
    status = run("status", "--porcelain", "--untracked-files=all")
    if status is None:  # git есть, но status упал - чистоту дерева не доказать
        return {"commit": commit, "dirty": True, "changed_files": ["git status: ошибка"]}
    # результаты прошлого прогона в outputs/final/ пересоздаются, поэтому не делают дерево «грязным»
    changed = [
        line for line in (status or "").splitlines() if not line[3:].startswith("outputs/final/")
    ]
    return {"commit": commit, "dirty": bool(changed), "changed_files": changed[:20]}


def check_data():
    spec = json.loads((ROOT / "configs" / "data_md5.json").read_text())
    data_dir = ROOT / spec["dir"]
    for name, expected in spec["md5"].items():
        path = data_dir / name
        if not path.exists():
            fail_exit(f"нет {path}. Скачать данные: см. README, раздел «Как запустить»")
        actual = hashlib.md5(path.read_bytes()).hexdigest()
        if actual != expected:
            fail_exit(f"md5 {name}: {actual}, ожидалось {expected} (другая версия данных)")
    return spec["md5"]


def prepare_mlflow():
    import mlflow

    db, artifacts = FINAL / "mlflow.db", FINAL / "mlartifacts"
    db.unlink(missing_ok=True)
    shutil.rmtree(artifacts, ignore_errors=True)
    artifacts.mkdir(parents=True)
    mlflow.set_tracking_uri(f"sqlite:///{db}")
    mlflow.create_experiment("store-sales-final", artifact_location=artifacts.as_uri())


def train_all():
    shutil.rmtree(RUNS, ignore_errors=True)  # старые CSV не должны пройти сверку
    logs = FINAL / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    timings = {}
    for exp in EXPERIMENTS:
        for seed in SEEDS:
            config = f"configs/final/{exp}__seed{seed}.yaml"
            print(f"=== обучение {config}", flush=True)
            start = time.time()
            with open(logs / f"{exp}__seed{seed}.log", "w") as log:
                done = subprocess.run(
                    [sys.executable, "src/train.py", "--config", config],
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if done.returncode != 0:
                fail_exit(f"train.py упал на {config}, лог: {logs / f'{exp}__seed{seed}.log'}")
            timings[f"{exp}/seed{seed}"] = round(time.time() - start, 1)
    return timings


def read_results(base):
    import pandas as pd

    frames = []
    for exp in EXPERIMENTS:
        for seed in SEEDS:
            path = base / exp / f"seed{seed}" / "results_by_fold.csv"
            if not path.exists():
                fail_exit(f"нет {path}")
            frame = pd.read_csv(path, float_precision="round_trip")
            frame.insert(0, "seed", seed)
            frame.insert(0, "experiment", exp)
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def read_comparisons(base):
    """Парные бутстрап-интервалы LightGBM против наивных (критерий RQ1) по всем запускам."""
    import pandas as pd

    frames = []
    for exp in EXPERIMENTS:
        for seed in SEEDS:
            path = base / exp / f"seed{seed}" / "lgbm_vs_baselines.csv"
            if not path.exists():
                fail_exit(f"нет {path}")
            frames.append(pd.read_csv(path).assign(experiment=exp, seed=seed))
    return pd.concat(frames, ignore_index=True)


def compare(ref, new, comparisons, env):
    """Сверка с эталоном. Возвращает строки для reproduce_check.csv.

    required - проверка обязательна для этой платформы (иначе справочная). На эталонной
    платформе обязательно все. На другой: полнота, ключи, наивные прогнозы и выводы RQ1;
    точные числа LightGBM и исход критерия RQ3 там справочные (REPORT.md, раздел 12).
    """
    import numpy as np

    reference = env["reference_platform"]
    rows = []

    def add(check, value, tolerance, passed, detail="", required=True):
        rows.append(
            {
                "check": check,
                "value": value,
                "tolerance": tolerance,
                "passed": bool(passed),
                "required": bool(required),
                "detail": detail,
            }
        )

    def max_abs_diff(part, metrics):
        # np.max по всем значениям сразу: NaN дает NaN, сравнение с допуском - False
        diffs = np.concatenate(
            [np.abs(part[f"{m}_ref"] - part[f"{m}_new"]).to_numpy() for m in metrics]
        )
        return float(np.max(diffs))

    keys = ["experiment", "seed", "fold", "model"]
    expected_rows = len(EXPERIMENTS) * len(SEEDS) * 4 * len(MODELS)
    for name, frame in [("эталон", ref), ("новый прогон", new)]:
        complete = (
            len(frame) == expected_rows
            and not frame.duplicated(keys).any()
            and set(frame["model"]) == set(MODELS)
            and np.isfinite(frame[METRICS].to_numpy()).all()
        )
        add(f"полнота: {name}", len(frame), expected_rows, complete, "ключи уникальны, без NaN")

    merged = ref.merge(new, on=keys, suffixes=("_ref", "_new"), how="outer", indicator=True)
    add(
        "одинаковый набор ключей",
        int((merged["_merge"] != "both").sum()),
        0,
        (merged["_merge"] == "both").all(),
        "эксперимент / seed / фолд / модель",
    )
    add(
        "одинаковые периоды фолдов",
        int((merged["period_ref"] != merged["period_new"]).sum()),
        0,
        (merged["period_ref"] == merged["period_new"]).all(),
    )

    for model in MODELS:
        part = merged[merged["model"] == model]
        diff = max_abs_diff(part, METRICS)
        if model == "lightgbm":
            add(
                "LightGBM: точное совпадение",
                diff,
                TOL_EXACT,
                diff <= TOL_EXACT,
                "max |d| по rmsle, mae, ci_low, ci_high",
                required=reference,
            )
            rmsle_diff = max_abs_diff(part, ["rmsle", "ci_low", "ci_high"])
            add(
                "LightGBM: допуск другой платформы",
                rmsle_diff,
                TOL_PLATFORM,
                rmsle_diff <= TOL_PLATFORM,
                "max |d| по rmsle, ci_low, ci_high на каждом фолде",
                required=reference,
            )
        else:
            add(f"{model}: совпадение", diff, TOL_NAIVE, diff <= TOL_NAIVE)

    # RQ1, вывод: LightGBM лучше обоих наивных прогнозов на каждом фолде, эксперименте и seed
    wide = new.pivot_table(index=["experiment", "seed", "fold"], columns="model", values="rmsle")
    best_naive = wide[["moving_average_28", "seasonal_naive_7"]].min(axis=1)
    add(
        "RQ1: LightGBM лучше наивных на всех фолдах",
        float((best_naive - wide["lightgbm"]).min()),
        0,
        (wide["lightgbm"] < best_naive).all(),
        "минимальный выигрыш RMSLE",
    )
    # RQ1, критерий ДЗ №1: 95% парный интервал разницы с moving_average_28 выше нуля везде
    ma = comparisons[comparisons["baseline"] == "moving_average_28"]
    cmp_keys = ["experiment", "seed", "fold", "baseline"]
    expected_keys = {
        (exp, seed, fold, baseline)
        for exp in EXPERIMENTS
        for seed in SEEDS
        for fold in range(4)
        for baseline in ["moving_average_28", "seasonal_naive_7"]
    }
    cmp_numbers = comparisons[["rmsle_diff", "diff_ci_low", "diff_ci_high"]].to_numpy(float)
    cmp_complete = (
        len(comparisons) == len(expected_keys)
        and not comparisons.duplicated(cmp_keys).any()
        and set(map(tuple, comparisons[cmp_keys].itertuples(index=False))) == expected_keys
        and np.isfinite(cmp_numbers).all()
    )
    add(
        "RQ1: критерий ДЗ №1 (интервал разницы выше нуля)",
        float(ma["diff_ci_low"].min()),
        0,
        cmp_complete and (ma["diff_ci_low"] > 0).all(),
        "минимальная нижняя граница по всем фолдам и seed; ключи полные, без дублей и NaN/inf",
    )

    # RQ3: исход критерия улучшения ДЗ №2 (HW2.md, раздел 3) для E2_calendar - как в эталоне
    def criterion(frame):
        lgbm = frame[frame["model"] == "lightgbm"]
        means = lgbm.groupby(["experiment", "seed"])["rmsle"].mean()
        base, chosen = means[BASELINE], means[CHOSEN]
        delta = base - chosen
        threshold = base.max() - base.min()
        passed = bool((delta > 0).all() and delta.mean() > threshold)
        return passed, delta, threshold

    ref_pass, ref_delta, ref_thr = criterion(ref)
    new_pass, new_delta, new_thr = criterion(new)
    by_seed = ", ".join(f"{seed}: {value:+.6f}" for seed, value in new_delta.items())
    add(
        "RQ3: исход критерия ДЗ №2 для E2_calendar",
        new_delta.mean(),
        new_thr,
        new_pass == ref_pass,
        f"delta по seed {by_seed}; среднее {new_delta.mean():.6f}, порог {new_thr:.6f},"
        f" пройден: {new_pass} (эталон: {ref_delta.mean():.6f}, {ref_thr:.6f}, {ref_pass})",
        required=reference,
    )
    return rows


def save_model_card_model(new):
    """Модель E2_calendar seed 42 фолда 3 для MODEL_CARD.md; RMSLE должен совпасть с train.py."""
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(SRC))
    from train import train_lgbm
    from utils import add_features, feature_list, load_config, load_data, rmsle

    config = load_config(str(ROOT / f"configs/final/{CHOSEN}__seed{MODEL_CARD_SEED}.yaml"))
    df = add_features(load_data(str(ROOT / config["data_dir"])), config)
    features = feature_list(config)
    horizon, n_folds = config["horizon"], config["n_folds"]
    k = n_folds - 1 - MODEL_CARD_FOLD  # та же формула фолдов, что в train.py
    cutoff = df["date"].max() - pd.Timedelta(days=horizon * (k + 1) - 1)
    val_end = cutoff + pd.Timedelta(days=horizon - 1)
    train = df[(df["date"] >= config["train_start"]) & (df["date"] < cutoff) & df["use_for_train"]]
    val = df[(df["date"] >= cutoff) & (df["date"] <= val_end)].reset_index(drop=True)
    pred, model = train_lgbm(train, val, features, config)
    score = rmsle(val["sales"], pred)

    row = new[
        (new["experiment"] == CHOSEN)
        & (new["seed"] == MODEL_CARD_SEED)
        & (new["fold"] == MODEL_CARD_FOLD)
        & (new["model"] == "lightgbm")
    ]
    expected = float(row["rmsle"].iloc[0])
    model_dir = FINAL / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / f"{CHOSEN}_seed{MODEL_CARD_SEED}_fold{MODEL_CARD_FOLD}.txt"
    model.save_model(str(path))
    # сохраненный файл загружается заново: его прогноз должен совпасть с прогнозом в памяти
    import lightgbm as lgb

    loaded = np.clip(np.expm1(lgb.Booster(model_file=str(path)).predict(val[features])), 0, None)
    file_diff = float(np.max(np.abs(loaded - pred)))
    score = rmsle(val["sales"], loaded)
    info = {
        "model": CHOSEN,
        "seed": MODEL_CARD_SEED,
        "fold": MODEL_CARD_FOLD,
        "train_period": f"{config['train_start']}..{(cutoff - pd.Timedelta(days=1)).date()}",
        "train_rows": int(len(train)),
        "validation_period": f"{cutoff.date()}..{val_end.date()}",
        "validation_rows": int(len(val)),
        "features": features,
        "num_boost_round": config["num_boost_round"],
        "lgbm_params": config["lgbm_params"],
        "rmsle_validation": score,
        "md5": hashlib.md5(path.read_bytes()).hexdigest(),
    }
    (model_dir / "model_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    diff = abs(score - expected)
    return {
        "check": "модель для MODEL_CARD.md: файл дает тот же прогноз и RMSLE, что train.py",
        "value": max(diff, file_diff),
        "tolerance": TOL_EXACT,
        "passed": bool(np.isfinite(score) and diff <= TOL_EXACT and file_diff <= TOL_EXACT),
        "required": True,
        "detail": f"{path.relative_to(ROOT)}, RMSLE {score:.10f}, max |d| прогноза {file_diff:.3g}",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--allow-dirty", action="store_true", help="запуск с незакоммиченными изменениями"
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    started = time.time()
    # итог прошлого запуска не должен остаться, если этот запуск упадет раньше записи
    for name in ["reproduce_check.csv", "reproduce_env.json", "reproduce_results.csv"]:
        (FINAL / name).unlink(missing_ok=True)

    env = environment()
    git = git_state()
    if git["dirty"] and not args.allow_dirty:
        fail_exit(
            "есть незакоммиченные изменения: результат нельзя привязать к коммиту. "
            "Закоммитьте их или запустите с --allow-dirty (флаг попадет в отчет). "
            f"Файлы: {git['changed_files']}"
        )
    if git.get("source") == "SOURCE_COMMIT":
        print(f"git недоступен, коммит из SOURCE_COMMIT: {git['commit']}", file=sys.stderr)
    elif git["dirty"] is None:
        print("ВНИМАНИЕ: git недоступен, результат не привязан к коммиту", file=sys.stderr)
    data_md5 = check_data()
    print(f"окружение: {env}\nкоммит: {git['commit']}, незакоммиченные изменения: {git['dirty']}")

    import pandas as pd

    prepare_mlflow()
    timings = train_all()
    ref = read_results(ROOT / "outputs" / "hw2")
    new = read_results(RUNS)
    rows = compare(ref, new, read_comparisons(RUNS), env)
    rows.append(save_model_card_model(new))

    check = pd.DataFrame(rows)
    check.to_csv(FINAL / "reproduce_check.csv", index=False)
    # все 72 строки нового прогона: по ним можно проверить расхождения по фолдам на любой платформе
    new.to_csv(FINAL / "reproduce_results.csv", index=False)
    summary = new[new["model"] == "lightgbm"].groupby("experiment")["rmsle"].mean()
    report = {
        "environment": env,
        "git": {**git, "allow_dirty": args.allow_dirty},
        "data_md5": data_md5,
        "tolerances": {
            "naive": TOL_NAIVE,
            "lightgbm_exact": TOL_EXACT,
            "lightgbm_other_platform": TOL_PLATFORM,
        },
        "reference_platform": REFERENCE_PLATFORM,
        "rmsle_mean_lightgbm": summary.to_dict(),
        "train_seconds": timings,
        "total_seconds": round(time.time() - started, 1),
        "required_passed": bool(check.loc[check["required"], "passed"].all()),
        "all_passed": bool(check["passed"].all()),
    }
    (FINAL / "reproduce_env.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    with pd.option_context("display.width", 200, "display.max_colwidth", 90):
        print(check.to_string(index=False))
    print(f"всего {report['total_seconds']} с; таблица: outputs/final/reproduce_check.csv")
    if not report["required_passed"]:
        fail_exit("обязательная проверка воспроизводимости не прошла (см. таблицу выше)")
    if not report["all_passed"]:
        print(
            "ВНИМАНИЕ: платформа не эталонная, справочные проверки не прошли "
            "(точные числа LightGBM и критерий RQ3, см. REPORT.md, раздел 12)"
        )
        print("OK: обязательные проверки прошли")
        return
    print("OK: результат воспроизведен")


if __name__ == "__main__":
    main()
