"""EO Crack training: COCO YOLO26l-seg on datasets_gt_jitter_20261013 (recipe in training/yolo_seg.py).

python -m training.crack.train --batch 4 --workers 4 --device 0
"""
import sys

from training.yolo_seg import train

if __name__ == '__main__':
    raise SystemExit(train('eo_crack', sys.argv[1:]))
