"""Fresh official COCO Panel training with standard YOLO geometry, HSV and loss."""
import argparse
from copy import deepcopy
from contextlib import redirect_stdout,redirect_stderr
from datetime import datetime
import logging
import os
from pathlib import Path
import random
import shutil
import sys

import cv2
import numpy as np
from PIL import Image,ImageEnhance
import torch
from ultralytics import YOLO
from ultralytics.data.augment import RandomHSV
from ultralytics.utils import LOGGER,WEIGHTS_DIR

from training import hotspot_common as common
from training.build.prepare_panel_robust import DATA,SCHEME,validate
from training.model_config import DEFAULT_RUNS_ROOT,DEFAULT_WEIGHTS,NO_AUGMENTATION,PROJECT_ROOT
from training.train_common import Tee,TAIPEI,_next_run_name

PHOTOMETRIC={'unchanged_probability':.4,'brightness_probability':.3,
    'brightness':{'backend':'official RandomHSV','hsv_v':.3,'gain':[.7,1.3]},
    'contrast_probability':.3,'contrast_factor':[.8,1.3],'exclusive':True,'train_only':True}


class PanelPhotometric:
    """Choose one brightness/contrast branch; official geometry and EO color stay separate."""
    def __call__(self,labels):
        draw=random.random()
        if .4<=draw<.7:
            labels['img']=RandomHSV(hgain=0.,sgain=0.,vgain=.3)({'img':labels['img'].copy()})['img']
        elif draw>=.7:
            rgb=cv2.cvtColor(labels['img'],cv2.COLOR_BGR2RGB)
            enhanced=ImageEnhance.Contrast(Image.fromarray(rgb)).enhance(random.uniform(.8,1.3))
            labels['img']=cv2.cvtColor(np.asarray(enhanced),cv2.COLOR_RGB2BGR)
        return labels


def validation_precision(current):
    if current.training:
        current.args.quantize=None  # Official FP32 validation; training AMP is unchanged.


def require_finite_loss(losses,run,context,snapshot):
    bad=[key for key,value in losses.items() if not torch.isfinite(value).all().item()]
    if not bad:
        return
    report={**context,'nonfinite_losses':bad}
    common.save(run/'nonfinite_loss.json',report)
    torch.save({'model':deepcopy(snapshot).cpu(),'context':report},run/'weights/nonfinite.pt')
    raise FloatingPointError('Nonfinite loss; preserved evidence in '+str(run/'nonfinite_loss.json'))


def training_arguments(name,args,run):
    eo=name=='eo_panel'
    return {**NO_AUGMENTATION,'data':str((args.data_root/name/'dataset.yaml').resolve()),
        'epochs':args.epochs,'patience':args.patience,'batch':args.batch,'workers':args.workers,
        'device':args.device,'imgsz':1280 if eo else 640,'mask_ratio':2 if eo else 4,
        'project':str(run.parent.resolve()),'name':run.name,'exist_ok':True,
        'optimizer':'auto','nbs':64,'seed':42,'deterministic':True,'single_cls':True,
        'cos_lr':True,'amp':True,'cache':False,'plots':True,'val':True,'rect':False,
        'overlap_mask':True,'close_mosaic':0,'degrees':45.,'translate':.04,'scale':.12,
        'fliplr':.5,'flipud':.5,'hsv_h':.015 if eo else 0.,'hsv_s':.25 if eo else 0.,'hsv_v':0.}


def save_threshold(model,run,report_sha):
    metrics=model.trainer.validator.metrics.seg
    px,p,r,f1=[np.asarray(getattr(metrics,k)) for k in ('px','p_curve','r_curve','f1_curve')]
    if (px.ndim!=1 or not len(px) or p.shape!=(1,len(px)) or r.shape!=p.shape or f1.shape!=p.shape
        or not all(np.isfinite(x).all() for x in (px,p,r,f1)) or f1.max()<=0):
        raise ValueError('No usable best-checkpoint mask F1 curve; refusing guessed confidence')
    index=int(f1[0].argmax())
    result={'confidence':float(px[index]),'precision':float(p[0,index]),'recall':float(r[0,index]),
        'f1':float(f1[0,index]),'weights_sha256':common.digest(run/'weights/best.pt'),
        'method':'official best-checkpoint Val mask IoU.5 interpolated F1-confidence curve maximum',
        'curve_points':len(px),'interpolated_curve':True,'official_tiou':False,
        'validation_scope':'fixed original full-image Val; adaptive tiling/postprocessing not recalibrated',
        'dataset_report_sha256':report_sha}
    common.save(run/'best_threshold.json',result)
    return result


def train(name,argv=None):
    if name not in {'eo_panel','ir_panel'}:raise ValueError('Panel modality required')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=DATA)
    parser.add_argument('--weights',type=Path,default=DEFAULT_WEIGHTS)
    parser.add_argument('--epochs',type=int,default=150)
    parser.add_argument('--patience',type=int,default=30)
    parser.add_argument('--batch',type=int,default=1 if name=='eo_panel' else 4)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--device',default='0')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args(argv)
    if min(args.epochs,args.patience,args.batch)<1 or args.workers<0:parser.error('Invalid training resources')
    report=validate(args.data_root)
    if not args.weights.is_file():raise FileNotFoundError('Local official COCO L-seg initializer required; no download')
    run=DEFAULT_RUNS_ROOT/_next_run_name(DEFAULT_RUNS_ROOT,name,'local')
    arguments=training_arguments(name,args,run)
    if args.dry_run:
        import json
        print(json.dumps({'arguments':arguments,'photometric':PHOTOMETRIC,'validation_precision':'FP32',
            'dataset':report['modalities'][name[:2].upper()]},indent=2));return 0
    model=YOLO(str(args.weights))
    from ultralytics.nn.tasks import SegmentationModel
    if not isinstance(model.model,SegmentationModel) or model.model.yaml.get('scale')!='l' or len(model.names)!=80:
        raise ValueError('Must restart from official 80-class COCO YOLO26l-seg, not a prior Panel model')
    if args.device!='cpu':
        if not (WEIGHTS_DIR/'yolo26n.pt').is_file():raise FileNotFoundError('Local AMP probe missing; downloads disabled')
        torch.cuda.set_per_process_memory_fraction(.9)
    from inference.config import Settings
    settings=Settings.from_env(require_api_key=False)
    protected={str(p.resolve()):common.digest(p) for p in [settings.yolo_eo_panel_weights,
        settings.yolo_ir_panel_weights,settings.yolo_eo_crack_weights,settings.yolo_ir_hotspot_weights]}
    paths=[Path(__file__),PROJECT_ROOT/'training/build/prepare_panel_robust.py',
        PROJECT_ROOT/'training/build/prepare_eo_panel_finetune.py',PROJECT_ROOT/'training/model_config.py',
        PROJECT_ROOT/'training/train_common.py',PROJECT_ROOT/'training/hotspot_common.py',
        PROJECT_ROOT/'inference/config.py',PROJECT_ROOT/'inference/detectors/panel_tiling.py',
        PROJECT_ROOT/'inference/detectors/yolo.py',PROJECT_ROOT/'inference/pipeline.py']
    run.mkdir(parents=True,exist_ok=False)
    report_sha=common.digest(args.data_root/'generation_report.json')
    manifest={'scheme':SCHEME,'model':name,'trainer':'official SegmentationTrainer/Validator/loss',
        'initializer':'official COCO YOLO26l-seg; fresh restart','initial_weights_sha256':common.digest(args.weights),
        'arguments':arguments,'photometric':deepcopy(PHOTOMETRIC),'gamma':False,
        'validation_precision':'FP32 via on_val_start; training AMP unchanged',
        'dataset':str(args.data_root.resolve()),'dataset_report_sha256':report_sha,
        'dataset_distribution':report['modalities'][name[:2].upper()],
        'formal_env_sha256':common.digest(PROJECT_ROOT/'.env'),'formal_models_sha256':protected,
        'source_sha256':{p.relative_to(PROJECT_ROOT).as_posix():common.digest(p) for p in paths},
        'checkpoint_selection':'official Box+Mask AP fitness; EMA best',
        'cuda_allocator_fraction':.9,'automatic_deployment':False,
        'versions':{'ultralytics':common.version('ultralytics'),'torch':str(torch.__version__)}}
    common.save(run/'train_manifest.json',manifest)
    common.save(run/'generation_report.json',report)
    shutil.copy2(Path(__file__),run/'training_source.py')
    state={'status':'running','phase':'initializing','run_dir':str(run.resolve()),'model':name,
        'pid':os.getpid(),'epoch':0,'epochs':args.epochs,'started_at':datetime.now(TAIPEI).isoformat()}
    def status(**values):
        state.update(values,updated_at=datetime.now(TAIPEI).isoformat());common.save(run/'status.json',state)
    status()
    def ready(current):
        current.train_loader.dataset.transforms.insert(0,PanelPhotometric());current.train_loader.reset()
        manifest.update(actual_optimizer=type(current.optimizer).__name__,actual_batch=current.batch_size,
                        effective_batch=current.batch_size*current.accumulate)
        common.save(run/'train_manifest.json',manifest)
        status(optimizer=manifest['actual_optimizer'],actual_batch=current.batch_size,effective_batch=manifest['effective_batch'])
    def start_epoch(current):status(phase='training',epoch=current.epoch+1,batch=0,batches=len(current.train_loader))
    def end_batch(current):
        state['batch']+=1
        require_finite_loss(current.tloss,run,{'phase':'train','epoch':current.epoch+1,
            'batch':state['batch'],'amp':current.amp},current.model)
        if state['batch']==1 or state['batch']%100==0:
            status(loss={k:float(v) for k,v in current.tloss.items()},
                cuda_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if torch.cuda.is_available() else 0.)
    def end_epoch(current):
        status(metrics={k:float(v) for k,v in current.metrics.items()},best_fitness=float(current.best_fitness))
    def start_val(current):
        validation_precision(current)
        status(phase='validation',validation_precision='float32')
    def end_val_batch(current):
        if not current.training or not isinstance(getattr(current,'loss',None),dict):
            return
        size=current.dataloader.batch_size
        start=current.batch_i*size
        require_finite_loss(current.loss,run,{'phase':'val','epoch':state['epoch'],
            'batch':current.batch_i+1,'quantize':current.args.quantize,
            'sources':current.dataloader.dataset.im_files[start:start+size]},model.trainer.ema.ema)
    for event,function in [('on_pretrain_routine_end',ready),('on_train_epoch_start',start_epoch),
        ('on_train_batch_end',end_batch),('on_fit_epoch_end',end_epoch),
        ('on_val_start',start_val),('on_val_batch_end',end_val_batch)]:
        model.add_callback(event,function)
    handler=logging.FileHandler(run/'train.log',encoding='utf-8');LOGGER.addHandler(handler)
    try:
        with (run/'train.log').open('a',encoding='utf-8',buffering=1) as log:
            with redirect_stdout(Tee(sys.stdout,log)),redirect_stderr(Tee(sys.stderr,log)):
                model.train(**arguments)
                status(phase='calibration')
                validate(args.data_root)
                if common.digest(PROJECT_ROOT/'.env')!=manifest['formal_env_sha256']:raise ValueError('Formal settings changed')
                for path,sha in protected.items():
                    if common.digest(Path(path))!=sha:raise ValueError('Protected deployed model changed')
                for path,sha in manifest['source_sha256'].items():
                    if common.digest(PROJECT_ROOT/path)!=sha:raise ValueError('Training/inference source changed: '+path)
                result=save_threshold(model,run,report_sha)
                manifest.update(actual_completed_epochs=model.trainer.epoch+1,best_weights_sha256=result['weights_sha256'])
                common.save(run/'train_manifest.json',manifest)
                status(status='complete',phase='ready_for_review')
    except BaseException as exc:
        status(status='failed',phase='failed',error=str(exc));raise
    finally:
        LOGGER.removeHandler(handler);handler.close()
    print('Training complete:',run.resolve())
    return 0
