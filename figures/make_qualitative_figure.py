# Kaggle notebook: M4-SAR class check + qualitative figure
# Add the dataset "mrearthworm/m4-sar" through "Add Input", then run the cells in order.
# Each "# %%" block is one notebook cell.

# %% 1. Find the dataset root (folder that has optical/ and sar/)
import os, glob, collections
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = None
for dp, dn, fn in os.walk("/kaggle/input"):
    if "optical" in dn and "sar" in dn:
        ROOT = dp; break
print("ROOT =", ROOT)
assert ROOT, "optical/ and sar/ not found: print os.listdir('/kaggle/input') and fix ROOT by hand"
for p in sorted(os.listdir(ROOT)): print(" ", p)
for sub in ("optical", "sar"):
    print(sub, os.listdir(f"{ROOT}/{sub}"))

# %% 2. Class ids in the labels, counts, README names (fast version)
SPLIT = "val"
lbl_files = sorted(glob.glob(f"{ROOT}/optical/labels/{SPLIT}/*.txt"))
print(len(lbl_files), "label files in", SPLIT)
cnt = collections.Counter(); first_img = {}
for f in lbl_files[:3000]:
    for ln in open(f):
        p = ln.split()
        if len(p) >= 9:
            c = int(float(p[0])); cnt[c] += 1
            first_img.setdefault(c, []).append(os.path.basename(f)[:-4])
print("class id -> boxes:", dict(sorted(cnt.items())))
top = os.path.dirname(ROOT)
for d in [ROOT, top, os.path.dirname(top)]:
    for n in os.listdir(d):
        if n.lower().endswith((".yaml", ".yml", ".md", ".json", ".txt")):
            print("name file:", os.path.join(d, n))
print("Read the category order, then edit CLASS_NAMES below.")

# %% 3. Class names (EDIT after reading the README; official categories are
# airport, harbor, bridge, playground, wind turbine, oil tank)
CLASS_NAMES = {0: "bridge", 1: "harbor", 2: "oil tank", 3: "playground", 4: "airport", 5: "wind turbine"}
COLORS = {0: "#e0245e", 1: "#4caf50", 2: "#fdd835", 3: "#3f51b5", 4: "#fb8c00", 5: "#8e24aa"}

# %% 4. Figure: one row per chosen class + one degraded-modality row
rng = np.random.default_rng(0)      # change the seed to get other chips
ROWS = [1, 2, 4]                    # class ids shown as rows (harbor, oil tank, airport)
DEGRADED_CLASS = 5                  # chip used for the cloud row (5 = wind turbine)

def load(stem):
    o = cv2.cvtColor(cv2.imread(f"{ROOT}/optical/images/{SPLIT}/{stem}.jpg"), cv2.COLOR_BGR2RGB)
    s = cv2.imread(f"{ROOT}/sar/images/{SPLIT}/{stem}.jpg", cv2.IMREAD_GRAYSCALE)
    boxes = []
    for ln in open(f"{ROOT}/optical/labels/{SPLIT}/{stem}.txt"):
        p = ln.split()
        if len(p) >= 9:
            boxes.append((int(float(p[0])), np.array(p[1:9], float).reshape(4, 2) * o.shape[1]))
    return o, s, boxes

def pick(cid):
    # target class boxes large and many, few boxes of other classes
    cands = [s for s in first_img.get(cid, []) if os.path.exists(f"{ROOT}/sar/images/{SPLIT}/{s}.jpg")]
    rng.shuffle(cands)
    best, best_score = None, -1
    for s in cands[:600]:
        o, sar, b = load(s)
        tgt = [p for c, p in b if c == cid]
        oth = [p for c, p in b if c != cid]
        if o.mean() < 70: continue          # skip very dark chips
        if not tgt or len(b) > 8: continue
        area = np.mean([cv2.contourArea(p.astype(np.float32)) for p in tgt])
        score = area * len(tgt) / (1 + 3 * len(oth))
        if score > best_score: best, best_score = s, score
    return best or cands[0]

def stretch(s):
    s = s.astype(np.float32)
    lo, hi = np.percentile(s, (2, 98))
    return np.clip((s - lo) / max(hi - lo, 1), 0, 1)

def cloud(img, cover=0.25, seed=1):
    r = np.random.default_rng(seed)
    m = cv2.resize(r.random((16, 16)).astype(np.float32), img.shape[:2][::-1], interpolation=cv2.INTER_CUBIC)
    m = cv2.GaussianBlur(m, (0, 0), 20)
    thr = np.quantile(m, 1 - cover)
    a = np.clip((m - thr) * 6 + 0.3, 0, 0.9)[..., None]
    return (img * (1 - a) + 240 * a).astype(np.uint8)

def draw(ax, img, boxes=None, cmap=None):
    ax.imshow(img, cmap=cmap); ax.set_xticks([]); ax.set_yticks([])
    for c, poly in (boxes or []):
        ax.add_patch(plt.Polygon(poly, fill=False, ec=COLORS[c], lw=2))

stems = [pick(c) for c in ROWS]
deg_stem = pick(DEGRADED_CLASS)
fig, axs = plt.subplots(len(ROWS) + 1, 3, figsize=(7.2, 2.4 * (len(ROWS) + 1) + 0.6))
for r, (cid, stem) in enumerate(zip(ROWS, stems)):
    o, s, b = load(stem)
    draw(axs[r, 0], o); draw(axs[r, 1], stretch(s), cmap="gray"); draw(axs[r, 2], o, b)
    axs[r, 0].set_ylabel(CLASS_NAMES[cid].capitalize(), fontsize=11)
o, s, b = load(deg_stem)
oc = cloud(o)
draw(axs[-1, 0], oc); draw(axs[-1, 1], stretch(s), cmap="gray"); draw(axs[-1, 2], oc, b)
axs[-1, 0].set_ylabel("Degraded modality", fontsize=11)
for j, t in enumerate(["Optical", "SAR", "Ground truth"]): axs[0, j].set_title(t, fontsize=12)
used = sorted({c for stem in stems + [deg_stem] for c, _ in load(stem)[2]})
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fill=False, ec=COLORS[c], lw=2, label=CLASS_NAMES[c]) for c in used],
           loc="upper center", ncol=3, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig("/kaggle/working/fig_qualitative.png", dpi=200)
print("saved /kaggle/working/fig_qualitative.png", stems, deg_stem)
