"""Report diagrams: system architecture (inference) and training flow. Run: python docs/report/make_diagrams.py"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / 'figures'
font_manager.fontManager.addfont('C:/Windows/Fonts/kaiu.ttf')
plt.rcParams['font.family'] = font_manager.FontProperties(fname='C:/Windows/Fonts/kaiu.ttf').get_name()

COLORS = {'in': '#E8EEF7', 'model': '#FCE9D9', 'proc': '#EAF4E4', 'out': '#F2E6F5'}


def box(ax, x, y, w, h, text, kind, size=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                                fc=COLORS[kind], ec='#444', lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=size, linespacing=1.35)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=12, lw=1, color='#333'))


def label(ax, x, y, text):
    ax.text(x, y, text, ha='center', va='bottom', fontsize=7.5, color='#1F4E79', linespacing=1.1)


def flow(ax, x0, x1, y, text):
    arrow(ax, (x0, y), (x1, y)); label(ax, (x0 + x1) / 2, y + 0.05, text)


def architecture():
    fig, ax = plt.subplots(figsize=(15, 7.2))
    ax.set_xlim(0, 14.8); ax.set_ylim(0, 7.0); ax.axis('off')
    # EO branch
    box(ax, 0.1, 5.2, 1.4, 0.9, 'EO 影像\n(RGB)', 'in')
    box(ax, 2.25, 5.2, 1.5, 0.9, '前處理\n原彩，不轉換', 'proc', 9)
    box(ax, 4.5, 5.2, 2.0, 0.9, 'EO Panel\nYOLO26l-seg\n推論尺寸 1920', 'model', 9)
    box(ax, 7.25, 5.2, 1.8, 0.9, '面板裁切\n外接框每側 +10%', 'proc', 9)
    box(ax, 9.8, 5.2, 2.2, 0.9, 'EO Crack\nYOLO26l-seg (640)\n門檻 0.81', 'model', 9)
    flow(ax, 1.5, 2.25, 5.65, 'EO 影像'); flow(ax, 3.75, 4.5, 5.65, 'RGB 影像')
    flow(ax, 6.5, 7.25, 5.65, '面板\n多邊形'); flow(ax, 9.05, 9.8, 5.65, '面板\n裁切圖')
    flow(ax, 12.0, 12.75, 5.65, 'Crack\n多邊形')
    ax.plot([5.5, 5.5, 13.7], [6.1, 6.5, 6.5], color='#333', lw=1); arrow(ax, (13.7, 6.5), (13.7, 6.1))
    label(ax, 9.5, 6.53, 'EO 面板多邊形（門檻 0.2663）')
    # IR branch
    box(ax, 0.1, 2.8, 1.4, 0.9, 'IR 影像\n(灰階或\nironbow)', 'in', 9)
    box(ax, 2.25, 2.8, 1.5, 0.9, '前處理\n原彩轉灰 ×0.8\n原生灰階不變', 'proc', 9)
    box(ax, 4.5, 2.8, 2.0, 0.9, 'IR Panel\nYOLO26l-seg\n推論尺寸 960', 'model', 9)
    box(ax, 7.25, 2.8, 1.8, 0.9, '同幀相對熱度\n色帶反解、板間\n正規化 128×128', 'proc', 9)
    box(ax, 9.8, 3.4, 2.2, 0.75, '原生灰階：v2＋合成\n機率平均，門檻 0.2425', 'model', 8.5)
    box(ax, 9.8, 2.35, 2.2, 0.75, '原彩 ironbow：亮環\n彩色專家，門檻 0.3497', 'model', 8.5)
    flow(ax, 1.5, 2.25, 3.25, 'IR 影像'); flow(ax, 3.75, 4.5, 3.25, '灰階影像')
    flow(ax, 6.5, 7.25, 3.25, '面板\n多邊形')
    arrow(ax, (9.05, 3.35), (9.8, 3.75)); arrow(ax, (9.05, 3.15), (9.8, 2.72))
    label(ax, 9.3, 3.9, '熱度圖')
    flow(ax, 12.0, 12.75, 3.75, 'Hotspot\n多邊形'); flow(ax, 12.0, 12.75, 2.72, 'Hotspot\n多邊形')
    ax.text(10.9, 2.1, 'YOLO26l-cls ×3，8 視角 TTA', ha='center', va='top', fontsize=8, color='#555')
    ax.plot([5.5, 5.5, 12.45, 12.45], [2.8, 1.75, 1.75, 2.55], color='#333', lw=1)
    arrow(ax, (12.45, 2.55), (12.75, 2.55)); label(ax, 8.3, 1.78, 'IR 面板多邊形（門檻 0.8058）')
    # Post-processing
    box(ax, 12.75, 2.3, 1.95, 3.8, '後處理\n\n多邊形化\n同類 IoU 0.70\n去重\n碎片過濾\n包含框移除\nCrack 座標\n映回原圖', 'proc', 9.5)
    # Reasons and output
    box(ax, 2.25, 0.2, 9.75, 1.1, '根因文字（每個 Crack／Hotspot 各一次）：DINOv2 ViT-B/14 檢索官方 Train 同類案例 top-3\n'
        '→ Qwen3.5-35B-A3B（OpenRouter，temperature 0.1）比較形態，輸出 JSON {"reason": …}', 'model', 9)
    box(ax, 12.75, 0.2, 1.95, 1.1, 'submission.json\n官方格式檢查', 'out', 9)
    ax.plot([13.5, 13.5, 11.5], [2.3, 1.5, 1.5], color='#333', lw=1); arrow(ax, (11.5, 1.5), (11.5, 1.3))
    label(ax, 12.6, 1.53, '異常多邊形＋裁切圖')
    flow(ax, 12.0, 12.75, 0.75, '原因\n文字')
    ax.text(0.1, 1.15, 'EO 與 IR 分開處理，\n不做影像融合或對位', ha='left', va='center', fontsize=8.5, color='#555')
    fig.savefig(OUT / 'system_architecture.png', dpi=200, bbox_inches='tight')


def training():
    fig, ax = plt.subplots(figsize=(11, 3.9))
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.9); ax.axis('off')
    box(ax, 0.05, 1.3, 1.5, 1.1, '官方 Train\n1,046 對 EO／IR\n＋train_groups.csv', 'in', 9)
    # Panel / Crack row
    box(ax, 2.0, 2.6, 2.4, 0.9, 'Panel／Crack 資料建置\n近重複分組 837／209', 'proc', 9)
    box(ax, 4.9, 2.6, 2.6, 0.9, 'YOLO26l-seg 訓練\nEO Panel、IR Panel、Crack', 'model', 9)
    box(ax, 8.0, 2.6, 2.9, 0.9, '本地 Val mask IoU 0.5\nF1 曲線選門檻', 'out', 9)
    arrow(ax, (4.4, 3.05), (4.9, 3.05)); arrow(ax, (7.5, 3.05), (8.0, 3.05))
    # Hotspot row
    xs = [(2.0, 1.6, '每塊板一筆樣本\n留出 G01/G03\nG05/G10', 'proc'),
          (3.9, 1.6, '色帶反解\n同幀相對熱度\n128×128', 'proc'),
          (5.8, 1.9, '合成熱點、ironbow\n彩色增強、困難\n負例加權抽樣', 'model'),
          (8.0, 1.35, '留出選輪\n(AP, TTA)\n全量重訓', 'out'),
          (9.65, 1.3, 'Test 機率\nplug-in 期望\nF1 門檻', 'out')]
    for k, (x, w, s, kind) in enumerate(xs):
        box(ax, x, 0.2, w, 1.4, s, kind, 9)
        if k:
            px, pw = xs[k - 1][0], xs[k - 1][1]
            arrow(ax, (px + pw, 0.9), (x, 0.9))
    ax.text(6.75, 1.7, 'YOLO26l-cls（ImageNet 初始化）×3', ha='center', fontsize=8, color='#555')
    arrow(ax, (1.55, 2.1), (2.0, 3.0)); arrow(ax, (1.55, 1.6), (2.0, 0.95))
    fig.savefig(OUT / 'training_flow.png', dpi=200, bbox_inches='tight')

if __name__ == '__main__':
    architecture(); training()
