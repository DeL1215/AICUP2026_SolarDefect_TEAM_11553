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


def architecture():
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    ax.set_xlim(0, 11.5); ax.set_ylim(0, 6.2); ax.axis('off')
    # EO branch (top)
    box(ax, 0.1, 4.7, 1.6, 0.9, 'EO 影像\n(RGB)', 'in')
    box(ax, 2.0, 4.7, 2.0, 0.9, 'EO Panel\nYOLO26l-seg (1920)', 'model')
    box(ax, 4.3, 4.7, 1.8, 0.9, '面板裁切\n每側 +10%', 'proc')
    box(ax, 6.4, 4.7, 2.3, 0.9, 'EO Crack\nYOLO26l-seg (640)', 'model')
    for a, b in [(1.7, 2.0), (4.0, 4.3), (6.1, 6.4)]:
        arrow(ax, (a, 5.15), (b, 5.15))
    # IR branch (middle)
    box(ax, 0.1, 2.5, 1.6, 0.9, 'IR 影像\n(灰階或 ironbow)', 'in')
    box(ax, 2.0, 2.5, 2.0, 0.9, 'IR Panel\nYOLO26l-seg (960)\n輸入：轉灰 ×0.8', 'model', 9)
    box(ax, 4.3, 2.5, 1.8, 0.9, '同幀相對熱度\n色帶反解、板內\n正規化 128×128', 'proc', 9)
    box(ax, 6.4, 3.1, 2.3, 0.75, '原生灰階：v2＋合成版\n平均，門檻 0.2425', 'model', 9)
    box(ax, 6.4, 2.05, 2.3, 0.75, '原彩 ironbow：亮環\n彩色專家，門檻 0.3497', 'model', 9)
    arrow(ax, (1.7, 2.95), (2.0, 2.95)); arrow(ax, (4.0, 2.95), (4.3, 2.95))
    arrow(ax, (6.1, 3.05), (6.4, 3.45)); arrow(ax, (6.1, 2.85), (6.4, 2.42))
    ax.text(7.55, 1.8, 'YOLO26l-cls ×3，8 視角 TTA', ha='center', fontsize=8.5, color='#555')
    ax.text(3.0, 4.4, '↓ Panel 輪廓直接輸出', ha='center', fontsize=8, color='#555')
    # post-processing column (right)
    box(ax, 9.1, 2.05, 2.3, 3.55, '多邊形後處理\n\nIoU 0.70 去重\n碎片過濾\n包含框移除', 'proc', 10)
    arrow(ax, (8.7, 5.15), (9.1, 5.15)); arrow(ax, (8.7, 3.47), (9.1, 3.47)); arrow(ax, (8.7, 2.42), (9.1, 2.42))
    # reasons and output (bottom)
    box(ax, 2.0, 0.15, 6.7, 1.1, '根因文字（每個 Crack／Hotspot）：DINOv2 ViT-B/14 檢索官方 Train 案例 top-3\n'
        '→ Qwen3.5-35B-A3B（OpenRouter）比較形態，沿用最吻合的官方原因句', 'model', 9)
    box(ax, 9.1, 0.15, 2.3, 1.1, 'submission.json\n官方格式檢查', 'out', 9)
    arrow(ax, (9.6, 2.05), (8.7, 1.1)); arrow(ax, (8.7, 0.7), (9.1, 0.7))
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
