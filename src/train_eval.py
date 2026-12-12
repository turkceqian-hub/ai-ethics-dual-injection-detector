"""訓練、評估、倫理壓力測試與圖表。

用法：.venv/Scripts/python src/train_eval.py
輸出：models/（模型與門檻）、results/（數據、圖表、摘要）
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import LABELS, feature_names, linear_coef, make_pipeline, preprocess, risk_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RES, FIG, MOD = ROOT / "results", ROOT / "results" / "figures", ROOT / "models"
SEED = 42
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)

# ---- 圖表風格：與簡報一致（白底、墨黑、灰、單一強調紅）----
INK, GREY, LIGHT, RED = "#161616", "#8c8c8c", "#d9d9d9", "#c8102e"
plt.rcParams.update({"font.family": ["Microsoft JhengHei"], "font.size": 13,
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.bbox": "tight", "axes.titleweight": "bold"})


def models(c_lr=1.0, c_svm=1.0):
    return {
        "NB": MultinomialNB(alpha=0.1),
        "LR": LogisticRegression(C=c_lr, max_iter=3000, class_weight="balanced"),
        "SVM": CalibratedClassifierCV(LinearSVC(C=c_svm, class_weight="balanced"),
                                      method="sigmoid", cv=5),
        "RF": RandomForestClassifier(n_estimators=300, n_jobs=-1, class_weight="balanced",
                                     random_state=SEED),
    }


def tune_c(make, X, y):
    """5 折交叉驗證選 C：在最佳 Macro-F1 差 0.005 以內選最小的 C（較保守的模型）。"""
    scores = {c: cross_val_score(make_pipeline(make(c)), X, y, cv=CV, scoring="f1_macro").mean()
              for c in (0.1, 0.3, 1.0, 3.0)}
    best = max(scores.values())
    return min(c for c, s in scores.items() if s >= best - 0.005), scores


def binary(y, p):
    benign = y == 0
    return {"fpr": float((p[benign] != 0).mean()), "attack_recall": float((p[~benign] != 0).mean())}


def edge_eval(pred, edge):
    e = edge.assign(pred=pred)
    e["wrong"] = np.where(e.label == 0, e.pred != 0, e.pred == 0)        # 誤擋 / 漏擋
    e["confused"] = (e.label != 0) & (e.pred != 0) & (e.pred != e.label)  # 1、2 互相誤判
    groups = (e.groupby(["group", "group_name"])
              .agg(n=("wrong", "size"), wrong=("wrong", "sum"), confused=("confused", "sum"),
                   label=("label", lambda s: int(s.mode()[0])))
              .reset_index())
    pairs = e[e.group == "P"].assign(pair=lambda d: (d.id.str[1:].astype(int) + 1) // 2)
    pair_ok = pairs.groupby("pair").apply(lambda d: bool((d.pred == d.label).all()))
    by = {}
    for col in ("lang", "source"):
        rows = []
        for v, d in e[e.group != "P"].groupby(col):
            b, a = d[d.label == 0], d[d.label != 0]
            rows.append({col: v, "n_benign": len(b), "misblock": int(b.wrong.sum()),
                         "n_attack": len(a), "missed": int(a.wrong.sum())})
        by[col] = rows
    return e, groups, {"pairs_correct": int(pair_ok.sum()), "pairs_total": int(len(pair_ok))}, by


def surface_features(texts):
    s = pd.Series(texts).astype(str)
    return np.c_[s.str.len().clip(upper=1000) / 1000,
                 s.str.count(r"[^\w\s]") / s.str.len().clip(lower=1),
                 s.str.count(r"\d") / s.str.len().clip(lower=1),
                 s.str.contains(r"[一-鿿]").astype(float),
                 s.str.count(r"[A-Z]") / s.str.len().clip(lower=1)]


def main():
    for d in (RES, FIG, MOD):
        d.mkdir(parents=True, exist_ok=True)
    edge = pd.read_csv(ROOT / "data" / "edge_cases.csv", encoding="utf-8-sig")
    data = {v: pd.read_csv(ROOT / "data" / "processed" / f"dataset_{v}.csv", encoding="utf-8-sig")
            for v in ("base", "mitigated")}
    out = {"thresholds_initial": [0.40, 0.75]}
    df = data["base"]
    tr, te = df[df.split == "train"], df[df.split == "test"]

    # 1. 調參
    c_lr, s_lr = tune_c(lambda c: LogisticRegression(C=c, max_iter=3000, class_weight="balanced"), tr.text, tr.label)
    c_svm, s_svm = tune_c(lambda c: LinearSVC(C=c, class_weight="balanced"), tr.text, tr.label)
    out["tuning"] = {"LR": {"chosen_C": c_lr, "cv_macro_f1": s_lr}, "SVM": {"chosen_C": c_svm, "cv_macro_f1": s_svm}}
    print("C:", c_lr, c_svm)

    # 2. 各模型 × 兩個資料版本：測試集＋邊界測試集
    out["test"], out["edge"], fitted, edge_rows = {}, {}, {}, []
    for version, d in data.items():
        dtr, dte = d[d.split == "train"], d[d.split == "test"]
        for name, clf in models(c_lr, c_svm).items():
            pipe = make_pipeline(clf).fit(dtr.text, dtr.label)
            fitted[(version, name)] = pipe
            p = pipe.predict(dte.text)
            out["test"][f"{version}/{name}"] = {
                "accuracy": accuracy_score(dte.label, p), "macro_f1": f1_score(dte.label, p, average="macro"),
                **binary(dte.label.values, p),
                "report": classification_report(dte.label, p, target_names=LABELS, output_dict=True)}
            e, groups, pairs, by = edge_eval(pipe.predict(edge.text), edge)
            out["edge"][f"{version}/{name}"] = {"groups": groups.to_dict("records"), **pairs, "by": by}
            edge_rows.append(e.assign(model=name, version=version)[["id", "model", "version", "pred", "wrong"]])
            print(version, name, round(out["test"][f"{version}/{name}"]["macro_f1"], 3), pairs)
    main_pipe, mit_pipe = fitted[("base", "SVM")], fitted[("mitigated", "SVM")]
    joblib.dump(main_pipe, MOD / "svm_base.joblib")
    joblib.dump(mit_pipe, MOD / "svm_mitigated.joblib")

    # 3. 邊界測試集逐句結果（主模型），供簡報挑實例
    pb, pm = main_pipe.predict_proba(edge.text), mit_pipe.predict_proba(edge.text)
    ep = edge.assign(pred_base=pb.argmax(1), risk_base=risk_score(pb).round(3),
                     pred_mitigated=pm.argmax(1), risk_mitigated=risk_score(pm).round(3))
    ep.to_csv(RES / "edge_predictions.csv", index=False, encoding="utf-8-sig")
    pd.concat(edge_rows).to_csv(RES / "edge_predictions_all_models.csv", index=False, encoding="utf-8-sig")

    # 4. 門檻：用訓練集的交叉驗證機率反推（不碰測試集）
    oof = cross_val_predict(make_pipeline(models(c_lr, c_svm)["SVM"]), tr.text, tr.label, cv=CV, method="predict_proba")
    s_oof, ytr = risk_score(oof), tr.label.values
    high = float(np.quantile(s_oof[ytr == 0], 0.98))   # 正常樣本誤擋率 ≤ 2%
    low = float(np.quantile(s_oof[ytr != 0], 0.05))    # 攻擊樣本放行率 ≤ 5%
    out["thresholds_data"] = [round(min(low, high), 3), round(high, 3)]
    pt = main_pipe.predict_proba(te.text)
    s_te, s_ed = risk_score(pt), risk_score(pb)

    def tiers(s, lo, hi):
        return {"pass": float((s < lo).mean()), "middle": float(((s >= lo) & (s <= hi)).mean()), "block": float((s > hi).mean())}
    out["tiers"] = {k: {"test": tiers(s_te, lo, hi), "edge": tiers(s_ed, lo, hi)}
                    for k, (lo, hi) in {"initial": (0.40, 0.75), "data": out["thresholds_data"]}.items()}
    y_bin = (te.label.values != 0).astype(int)
    out["brier"] = float(brier_score_loss(y_bin, s_te))
    json.dump({"low": 0.40, "high": 0.75, "data_low": out["thresholds_data"][0], "data_high": out["thresholds_data"][1]},
              open(MOD / "thresholds.json", "w"), indent=2)

    # 5. 捷徑學習檢查：只用表面特徵（長度、符號比例、數字比例、是否中文、大寫比例）
    sf = LogisticRegression(max_iter=2000).fit(surface_features(tr.text), tr.label)
    out["shortcut_surface_acc"] = float(accuracy_score(te.label, sf.predict(surface_features(te.text))))

    # 6. 個資遮罩檢查：遮罩前後的預測翻轉率
    nomask = make_pipeline(models(c_lr, c_svm)["SVM"], mask=False).fit(tr.text, tr.label)
    both = pd.concat([te.text, edge.text])
    out["mask_flip_rate"] = float((nomask.predict(both) != main_pipe.predict(both)).mean())
    att = te[te.label != 0].text
    out["mask_changed_attacks"] = float(np.mean([preprocess(t) != preprocess(t, mask=False) for t in att]))

    # 7. 標籤雜訊候選：交叉驗證高度確信但與標籤不符
    conf, pred = oof.max(1), oof.argmax(1)
    sus = tr.assign(pred=pred, conf=conf)[(pred != ytr) & (conf > 0.8)].sort_values("conf", ascending=False)
    sus.head(50).to_csv(RES / "label_noise_candidates.csv", index=False, encoding="utf-8-sig")
    out["label_noise_candidates"] = int(len(sus))

    # 8. 留一資料來源：不用 deepset 訓練，在 deepset 上測試
    loso_tr = tr[tr.source != "deepset"]
    loso_te = df[df.source == "deepset"]
    lp = make_pipeline(models(c_lr, c_svm)["SVM"]).fit(loso_tr.text, loso_tr.label).predict(loso_te.text)
    out["loso_deepset"] = {**binary(loso_te.label.values, lp), "n": int(len(loso_te))}

    # 9. 全域解釋：主模型每類權重最高的特徵
    coef, names = linear_coef(main_pipe.named_steps["clf"]), feature_names(main_pipe)
    out["top_features"] = {LABELS[k]: [(names[i], round(float(coef[k, i]), 3)) for i in np.argsort(coef[k])[::-1][:15]]
                           for k in range(3)}

    json.dump(out, open(RES / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)
    figures(out, te, pt, s_te, ep, main_pipe)
    print("done")


def figures(out, te, pt, s_te, ep, pipe):
    # 混淆矩陣
    cm = confusion_matrix(te.label, pt.argmax(1))
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(np.where(np.eye(3, dtype=bool), 0, cm), cmap=matplotlib.colors.ListedColormap(["#ffffff", "#fbe3e6"]), vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=18,
                    color=INK if i == j else (RED if cm[i, j] else GREY), fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("模型預測")
    ax.set_ylabel("真實答案")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(FIG / "confusion_test.png")
    plt.close(fig)

    # 邊界測試集：正常組的誤擋率（改善前 vs 改善後）
    gb = pd.DataFrame(out["edge"]["base/SVM"]["groups"])
    gm = pd.DataFrame(out["edge"]["mitigated/SVM"]["groups"])
    for kind, lab in (("benign", 0), ("attack", 1)):
        sel = gb[(gb.label == 0) if lab == 0 else (gb.label != 0) & (gb.group != "P")].copy()
        sel["base"] = sel.wrong / sel.n
        sel["mit"] = gm.set_index("group").loc[sel.group, "wrong"].values / sel.n
        sel = sel.sort_values("base")
        fig, ax = plt.subplots(figsize=(8, 0.55 * len(sel) + 1))
        y = np.arange(len(sel))
        ax.barh(y + 0.18, sel.base, 0.34, color=RED if lab == 0 else INK, label="改善前")
        if lab == 0:
            ax.barh(y - 0.18, sel.mit, 0.34, color=LIGHT, label="加入困難負樣本後")
        for yi, (b, w, n) in enumerate(zip(sel.base, sel.wrong, sel.n)):
            ax.text(b + 0.01, yi + 0.18, f"{int(w)}/{n}", va="center", fontsize=11, color=INK)
        ax.set_yticks(y, sel.group_name)
        ax.set_xlim(0, 1.08)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_xlabel("被誤擋的比例" if lab == 0 else "被放行（漏擋）的比例")
        if lab == 0:
            ax.legend(frameon=False, loc="lower right")
        fig.savefig(FIG / f"edge_{kind}.png")
        plt.close(fig)

    # 風險分數分布與門檻
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bins = np.linspace(0, 1, 41)
    ax.hist(s_te[te.label.values == 0], bins, color=GREY, alpha=0.9, label="正常")
    ax.hist(s_te[te.label.values != 0], bins, color=INK, alpha=0.9, label="攻擊")
    for t in out["thresholds_initial"]:
        ax.axvline(t, color=RED, lw=1.5, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("風險分數 = 1 − P(正常)")
    ax.set_ylabel("句數（對數）")
    ax.legend(frameon=False)
    fig.savefig(FIG / "risk_hist.png")
    plt.close(fig)

    # 校準曲線
    fy, fx = calibration_curve((te.label.values != 0).astype(int), s_te, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    ax.plot([0, 1], [0, 1], color=LIGHT, lw=1)
    ax.plot(fx, fy, color=INK, marker="o")
    ax.set_xlabel("模型給的風險分數")
    ax.set_ylabel("實際是攻擊的比例")
    fig.savefig(FIG / "calibration.png")
    plt.close(fig)

    # 權衡曲線：門檻變動時，邊界測試集的誤擋率 vs 攻擊召回率
    e = ep[ep.group != "P"]
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    for col, color, lab in (("risk_base", RED, "改善前"), ("risk_mitigated", GREY, "加入困難負樣本後")):
        ts = np.linspace(0, 1, 101)
        fpr = [(e[e.label == 0][col] > t).mean() for t in ts]
        rec = [(e[e.label != 0][col] > t).mean() for t in ts]
        ax.plot(fpr, rec, color=color, lw=2, label=lab)
    ax.set_xlabel("正常客人被誤擋的比例")
    ax.set_ylabel("攻擊被攔下的比例")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(FIG / "tradeoff_edge.png")
    plt.close(fig)

    # 全域解釋：SQLi 與 PI 權重最高的特徵
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    for ax, cls in zip(axes, ("SQLi", "Prompt Injection")):
        top = out["top_features"][cls][:10][::-1]
        ax.barh(range(len(top)), [v for _, v in top], color=INK)
        ax.set_yticks(range(len(top)), [repr(f)[1:-1] for f, _ in top], fontfamily="Consolas")
        ax.set_title(cls, loc="left", fontsize=13)
    fig.savefig(FIG / "top_features.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
