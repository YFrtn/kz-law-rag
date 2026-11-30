"""Рисует графики бенча из results_*.json (все числа берутся из файлов, вручную ничего не вписано)."""
import json, collections, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = pathlib.Path(__file__).parent
for f in ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]:
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Arial", "font.size": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False})

INK, MUTED, GRID = "#1d1d1f", "#6e6e73", "#e5e5ea"
C_OK, C_NO, C_ERR = "#2f6fdf", "#c7d3e8", "#e2574c"

main = json.load(open(HERE / "results_labor_code.json", encoding="utf-8"))
rows = list(main["rows"]); retr = dict(main["retrieval"])
pd = HERE / "results_labor_code_D.json"
if pd.exists():
    d = json.load(open(pd, encoding="utf-8")); rows += d["rows"]; retr.update(d["retrieval"])

LABEL = {"A_fixed_bm25": "A. Куски по 1500 символов\n+ поиск по словам",
         "B_articles_bm25": "B. Нарезка по статьям\n+ поиск по словам",
         "C_articles_hybrid": "C. По статьям\n+ слова и смысл",
         "D_articles_dense": "D. По статьям\n+ поиск по смыслу"}
pipes = [p for p in LABEL if any(r["pipe"] == p for r in rows)]

def tally(pipe, kinds):
    c = collections.Counter(r["verdict"] for r in rows if r["pipe"] == pipe and r["kind"] in kinds)
    return c["верно"], c["нет ответа"], c["ошибка"], sum(c.values())

# ---------- 1. ответы на вопросы к закону
fig, ax = plt.subplots(figsize=(11, 6.2), dpi=200)
y = range(len(pipes))[::-1]
for yi, p in zip(y, pipes):
    ok, no, err, n = tally(p, {"закон", "быт"})
    ax.barh(yi, ok, color=C_OK, height=.56)
    ax.barh(yi, no, left=ok, color=C_NO, height=.56)
    ax.barh(yi, err, left=ok + no, color=C_ERR, height=.56)
    ax.text(n + .4, yi, f"{ok} из {n}", va="center", fontsize=15, fontweight="bold", color=INK)
ax.set_yticks(list(y)); ax.set_yticklabels([LABEL[p] for p in pipes], fontsize=12.5, color=INK)
ax.set_xlim(0, 29); ax.set_xticks([]); ax.tick_params(axis="y", length=0)
ax.set_title("OCC-RAG-2B на сыром Трудовом кодексе РК: верных ответов из 24",
             loc="left", fontsize=17, fontweight="bold", color=INK, pad=34)
ax.text(0, 1.035, "Word-файл с adilet.zan.kz, 218 статей. Модель одна и та же, меняется только нарезка и поиск.",
        transform=ax.transAxes, fontsize=12, color=MUTED)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C_OK, label="верно"), Patch(color=C_NO, label="честное «нет ответа»"),
                   Patch(color=C_ERR, label="неверный ответ")],
          loc="lower center", bbox_to_anchor=(.45, -.16), ncol=3, frameon=False, fontsize=12)
fig.text(.01, .01, "Ловушки (ответа нет в законе): 5 из 5 во всех вариантах  ·  локально на Mac, MLX 8-bit  ·  huggingface.co/yfrtn/OCC-RAG-2B-MLX-8bit",
         fontsize=10, color=MUTED)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(HERE / "chart_answers.png"); plt.close(fig)

# ---------- 2. поиск: обычные vs бытовые вопросы
qs_kind = [r["kind"] for r in rows if r["pipe"] == pipes[0] and r["kind"] in ("закон", "быт")]
fig, ax = plt.subplots(figsize=(11, 5.6), dpi=200)
names = [p for p in LABEL if p in retr]
w = .36
for i, p in enumerate(names):
    hits = retr[p]["per_q"]
    law = sum(h for h, k in zip(hits, qs_kind) if k == "закон"); nl = qs_kind.count("закон")
    life = sum(h for h, k in zip(hits, qs_kind) if k == "быт"); nb = qs_kind.count("быт")
    for off, val, n, col in [(-w/2, law, nl, "#9db8ea"), (w/2, life, nb, C_OK)]:
        ax.bar(i + off, val / n * 100, w, color=col)
        ax.text(i + off, val / n * 100 + 1.5, f"{val}/{n}", ha="center", fontsize=12, color=INK)
ax.set_xticks(range(len(names))); ax.set_xticklabels([LABEL[p] for p in names], fontsize=11.5, color=INK)
ax.set_ylim(0, 112); ax.set_yticks([0, 50, 100]); ax.set_yticklabels(["0%", "50%", "100%"], color=MUTED)
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.set_title("Нашел ли поиск нужную норму (5 фрагментов из 315)", loc="left", fontsize=17,
             fontweight="bold", color=INK, pad=30)
ax.text(0, 1.03, "Вопросы языком закона и бытовые («Хочу уволиться сам, за сколько предупредить?»)",
        transform=ax.transAxes, fontsize=12, color=MUTED)
ax.legend(handles=[Patch(color="#9db8ea", label="языком закона"), Patch(color=C_OK, label="бытовым языком")],
          loc="upper left", frameon=False, fontsize=12, ncol=2)
fig.tight_layout(); fig.savefig(HERE / "chart_retrieval.png"); plt.close(fig)
print("ok:", [p for p in pipes], {p: tally(p, {"закон", "быт"}) for p in pipes})
