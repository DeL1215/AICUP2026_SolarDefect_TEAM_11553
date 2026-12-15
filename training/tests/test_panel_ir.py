"""Critical geometry/provenance checks for the fresh Panel training recipe."""
from types import SimpleNamespace
from pathlib import Path
import random
import json

import numpy as np
from PIL import Image
import pytest
import torch

from training.panel import build_ir as builder
from training.panel import train_ir as train_panel


def test_small_view_changes_occupancy_without_changing_canvas_or_instance_count():
    image=Image.new('RGB',(200,120),(120,120,120))
    polygon=np.array([[.2,.2],[.8,.2],[.8,.8],[.2,.8]])
    canvas,lines=builder.small_view(image,[polygon],.5,640)
    assert canvas.size==image.size and np.asarray(canvas)[0,0].sum()==0
    values=np.array(list(map(float,lines[0].split()[1:]))).reshape(-1,2)
    assert len(lines)==1 and np.allclose(values,polygon*.5+[.25,.25])
    assert np.isclose(np.ptp(values[:,0]),np.ptp(polygon[:,0])*.5)


def test_small_view_does_not_create_unresolvable_complete_panel_labels():
    image=Image.new('RGB',(640,512))
    tiny=np.array([[.1,.1],[.11,.1],[.11,.11],[.1,.11]])
    assert builder.small_view(image,[tiny],.5,640) is None


def test_large_window_keeps_complete_panel_and_bounded_magnification():
    polygon=np.array([[.3,.25],[.55,.25],[.55,.65],[.3,.65]])
    result=builder.large_window(polygon,1920,1080,1280,random.Random(42))
    assert result is not None
    (x,y,w,h),short=result
    xy=polygon*[1920,1080]
    assert np.all(xy>=[x+2,y+2]) and np.all(xy<=[x+w-2,y+h-2])
    assert max(w,h)>=640 and 320<=short<=640


def test_extra_view_selection_caps_group_and_does_not_repeat_sources():
    records=[{'source':str(i),'group':'a','priority':i} for i in range(10)]
    records+=[{'source':'other','group':'b','priority':20}]
    selected=builder.select_views(records,10,used={'other'})
    assert len(selected)==4 and len({r['source'] for r in selected})==4


def test_contrast_preserves_gray_and_all_label_references(monkeypatch):
    image=np.repeat(np.arange(100,dtype=np.uint8).reshape(10,10,1),3,axis=2)
    instances=object();labels={'img':image,'instances':instances,'cls':np.array([[0]])}
    monkeypatch.setattr(train_panel.random,'random',lambda:.7)
    monkeypatch.setattr(train_panel.random,'uniform',lambda a,b:.8)
    result=train_panel.PanelPhotometric()(labels)
    assert result['instances'] is instances and result['img'].shape==image.shape
    assert result['img'].dtype==np.uint8 and np.array_equal(result['img'][:,:,0],result['img'][:,:,2])
    assert not np.array_equal(result['img'],image)


def test_ir_panel_training_resource_and_color_contract():
    args=SimpleNamespace(data_root=Path('data'),epochs=150,patience=30,batch=4,workers=8,device='0')
    spec=train_panel.training_arguments(args,Path('outputs/training/example'))
    assert spec['imgsz']==640 and spec['mask_ratio']==4 and spec['nbs']==64
    assert spec['degrees']==45 and spec['flipud']==spec['fliplr']==.5
    assert spec['mosaic']==0 and spec['hsv_v']==0 and spec['hsv_h']==spec['hsv_s']==0
    assert spec['epochs']==150 and spec['patience']==30 and spec['amp'] is True
    assert spec['optimizer']=='auto'


@pytest.mark.parametrize('draw,expected',[(0.,[]),(.399999,[]),(.4,['brightness']),
    (.699999,['brightness']),(.7,['contrast']),(.999999,['contrast'])])
def test_photometric_selects_only_one_branch_and_preserves_labels(monkeypatch,draw,expected):
    calls=[]
    class HSV:
        def __init__(self,**kw):assert kw==dict(hgain=0.,sgain=0.,vgain=.3)
        def __call__(self,labels):calls.append('brightness');return labels
    def contrast(image):
        calls.append('contrast')
        return SimpleNamespace(enhance=lambda gain:image)
    monkeypatch.setattr(train_panel,'RandomHSV',HSV)
    monkeypatch.setattr(train_panel.ImageEnhance,'Contrast',contrast)
    monkeypatch.setattr(train_panel.random,'random',lambda:draw)
    image=np.full((8,8,3),100,np.uint8);instances=object()
    labels={'img':image,'instances':instances}
    result=train_panel.PanelPhotometric()(labels)
    assert calls==expected and result is labels and result['instances'] is instances
    assert result['img'].dtype==np.uint8


def test_fp32_validation_keeps_training_amp_and_standalone_precision():
    validator=SimpleNamespace(training=True,args=SimpleNamespace(quantize=16,amp=True))
    train_panel.validation_precision(validator)
    assert validator.args.quantize is None and validator.args.amp is True
    validator.training=False;validator.args.quantize=16
    train_panel.validation_precision(validator)
    assert validator.args.quantize==16


@pytest.mark.parametrize('value',[float('nan'),float('inf')])
def test_nonfinite_loss_preserves_model_and_context_before_stopping(tmp_path,value):
    (tmp_path/'weights').mkdir()
    model=torch.nn.Linear(2,1)
    context={'phase':'val','epoch':2,'batch':1,'sources':['example.png']}
    with pytest.raises(FloatingPointError):
        train_panel.require_finite_loss({'seg_loss':torch.tensor(value)},tmp_path,context,model)
    report=json.loads((tmp_path/'nonfinite_loss.json').read_text(encoding='utf-8'))
    saved=torch.load(tmp_path/'weights/nonfinite.pt',weights_only=False)
    assert report=={**context,'nonfinite_losses':['seg_loss']} and saved['context']==report
    assert torch.equal(saved['model'].weight,model.weight)


def test_finite_loss_does_not_create_artifacts(tmp_path):
    train_panel.require_finite_loss({'seg_loss':torch.tensor(1.)},tmp_path,{},None)
    assert not list(tmp_path.iterdir())


