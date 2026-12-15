"""EO Panel training: large-panel fine-tune of eo_panel_20261013_01 on eo_panel_large_finetune (recipe in training/yolo_seg.py).

python -m training.panel.train_eo --profile large-panel --finetune --weights <parent best.pt> --batch 0.8 --workers 8
Memory recovery: python -m training.panel.train_eo --resume <run>/weights/last.pt --batch 1
"""
import sys

from training.yolo_seg import train

if __name__ == '__main__':
    raise SystemExit(train('eo_panel', sys.argv[1:]))
