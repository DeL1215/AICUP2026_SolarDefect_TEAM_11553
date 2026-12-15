"""IR Panel dataset (panel_robust_official_20261119): official full images plus bounded complete-large
and true-small views. The EO part it also writes is unused (EO Panel uses build_eo).

python -m training.panel.build_ir
"""
from collections import Counter
import csv
import math
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
from PIL import Image
import yaml

from training import common
from training.common import DATASETS, SOURCE_ROOT as DEFAULT_SOURCE_ROOT
from training.official_data import load_samples
from training.panel.build_base import DEFAULT_OUTPUT_ROOT as DEFAULT_PANEL_DATASET_ROOT, _polygons
from training.panel.build_eo import crop_labels
from inference.detectors.ir_input import grayscale_hotspot_source

DATA = DATASETS/'panel_robust_official_20261119'
SCHEME = 'eo_ir_panel_official_scale_v1'
RECIPE = {'seed':42, 'maximum_extra_per_original':.25, 'large_fraction_of_extra':.5,
    'maximum_views_per_group_per_kind':4, 'maximum_extra_per_source':1,
    'large_short_fraction':[.25,.5], 'maximum_upsample':2., 'large_context':1.5,
    'small_factor':[.5,.8], 'small_complete_minimum_model_short':8,
    'original_train':837, 'original_val':209}


def label_lines(polygons):
    lines=['0 '+' '.join(f'{v:.9f}' for v in p.ravel()) for p in polygons]
    return list(dict.fromkeys(lines))


def small_view(image, polygons, factor, imgsz):
    """Shrink inside the same canvas; normalized polygon geometry remains exact."""
    w,h=image.size; nw,nh=max(1,round(w*factor)),max(1,round(h*factor))
    x,y=(w-nw)//2,(h-nh)//2
    result=[]
    for polygon in polygons:
        full=bool(np.all(polygon>0) and np.all(polygon<1))
        points=polygon*[nw,nh]+[x,y]
        if full and min(cv2.minAreaRect(points.astype(np.float32))[1])*imgsz/max(w,h)<8:
            return None
        result.append(points/[w,h])
    canvas=Image.new('RGB',(w,h),(0,0,0))
    canvas.paste(image.resize((nw,nh),Image.Resampling.BOX),(x,y))
    return canvas,label_lines(result)


def large_window(polygon, width, height, imgsz, rng):
    points=polygon*[width,height]
    short=min(cv2.minAreaRect(points.astype(np.float32))[1])
    if short<imgsz/8 or not (np.all(points>2) and np.all(points<[width-2,height-2])):
        return None
    target=rng.uniform(.25,.5)*imgsz
    side=math.ceil(max(imgsz/2,short*imgsz/target,np.ptp(points,axis=0).max()*1.5))
    cw,ch=min(side,width),min(side,height)
    actual=short*imgsz/max(cw,ch)
    if not .25*imgsz<=actual<=.5*imgsz or max(width,height)/max(cw,ch)<1.1:
        return None
    center=(points.min(0)+points.max(0))/2
    left=max(0,min(width-cw,round(center[0]-cw/2)))
    top=max(0,min(height-ch,round(center[1]-ch/2)))
    if not np.all(points>=[left+2,top+2]) or not np.all(points<=[left+cw-2,top+ch-2]):
        return None
    return [left,top,cw,ch],actual


def select_views(candidates,count,used=()):
    selected=[];groups=Counter();used=set(used)
    for item in sorted(candidates,key=lambda r:r['priority'],reverse=True):
        if len(selected)>=count:break
        if item['source'] in used or groups[item['group']]>=4:continue
        selected.append(item);used.add(item['source']);groups[item['group']]+=1
    return selected


def build(source=DEFAULT_PANEL_DATASET_ROOT,output=DATA):
    if output.exists():raise FileExistsError('Refusing to overwrite Panel dataset')
    with (source/'split_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        split_rows=list(csv.DictReader(f))
    split={r['sample_id']:r for r in split_rows}
    if len(split)!=len(split_rows):raise ValueError('Duplicate original source IDs')
    if Counter(r['split'] for r in split_rows)!=Counter(train=837,val=209):
        raise ValueError('Expected original fixed 837/209 source split')
    groups={}
    for row in split_rows:
        groups.setdefault(row['visual_group'],set()).add(row['split'])
    if any(len(v)>1 for v in groups.values()):raise ValueError('Source group leakage')
    raw=load_samples(DEFAULT_SOURCE_ROOT)
    report={'scheme':SCHEME,'recipe':RECIPE,'builder_sha256':common.digest(Path(__file__)),
            'source':str(source.resolve()),'raw_source':str(DEFAULT_SOURCE_ROOT),
            'source_sha256':{},'modalities':{},'views':[]}
    prepared={}
    for modality,imgsz in [('EO',1280),('IR',640)]:
        name=modality.lower()+'_panel';originals=[];large=[];small=[];instances=Counter()
        for sid in sorted(split):
            info=raw[modality][sid];partition=split[sid]['split'];group=split[sid]['visual_group']
            image=source/name/'images'/partition/info.image_path.name
            label=source/name/'labels'/partition/(sid+'.txt')
            polygons=_polygons(label)
            expected=[np.array(s.points)/[info.width,info.height] for s in info.shapes]
            if len(polygons)!=len(expected) or any(a.shape!=b.shape or not np.allclose(a,b,rtol=0,atol=1e-7) for a,b in zip(polygons,expected)):
                raise ValueError('Prepared Panel labels differ from official source: '+modality+'/'+sid)
            if common.digest(image)!=common.digest(info.image_path):raise ValueError('Parent image changed: '+sid)
            for path in (image,label,info.label_path):report['source_sha256'][str(path.resolve())]=common.digest(path)
            record={'source':sid,'partition':partition,'group':group,'image':image,'polygons':polygons,
                    'size':[info.width,info.height]}
            originals.append(record);instances[partition]+=len(polygons)
            if partition!='train':continue
            rng=random.Random(f'42:{modality}:{sid}')
            candidates=[]
            for index,polygon in enumerate(polygons):
                window=large_window(polygon,info.width,info.height,imgsz,rng)
                if window is None:continue
                box,actual=window
                angle=cv2.minAreaRect((polygon*[info.width,info.height]).astype(np.float32))[2]%90
                tilt=min(angle,90-angle)
                candidates.append((int(tilt>=20)*1000+actual,index,box,actual))
            for priority,index,box,actual in sorted(candidates,reverse=True):
                lines=crop_labels(polygons,info.width,info.height,box)
                if lines:
                    large.append({**record,'kind':'large','window':box,'target_index':index,
                                  'target_model_short':actual,'labels':lines,'priority':priority})
                    break
            shorts=[min(cv2.minAreaRect((p*[info.width,info.height]).astype(np.float32))[1])*imgsz/max(info.width,info.height) for p in polygons]
            median=float(np.median(shorts))
            if 16<=median<=100:
                factor=rng.uniform(.5,.8)
                small.append({**record,'kind':'small','factor':factor,'priority':-abs(median*factor-(24 if modality=='EO' else 16))})
        limit=math.floor(837*.25)
        selected_large=select_views(large,limit//2)
        selected_small=[]
        used={r['source'] for r in selected_large}
        for candidate in select_views(small,limit,used):
            with Image.open(candidate['image']) as source_image:
                image=source_image.convert('RGB') if modality=='EO' else grayscale_hotspot_source(source_image,.8)
                transformed=small_view(image,candidate['polygons'],candidate['factor'],imgsz)
            if transformed is None:continue
            selected_small.append(candidate)
            if len(selected_small)>=limit-len(selected_large):break
        if not selected_large or not selected_small:raise ValueError('Missing large/small coverage: '+modality)
        prepared[modality]=(originals,selected_large+selected_small)
        report['modalities'][modality]={'imgsz':imgsz,'original_train':837,'original_val':209,
            'original_instances':dict(instances),'extra_large':len(selected_large),'extra_small':len(selected_small),
            'train_images':837+len(selected_large)+len(selected_small),'val_images':209,
            'extra_candidates':{'large':len(large),'small':len(small)}}
    output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(source/'split_manifest.csv',output/'split_manifest.csv')
    report['split_sha256']=common.digest(output/'split_manifest.csv')
    for modality,(originals,views) in prepared.items():
        name=modality.lower()+'_panel';directory=output/name
        for partition in ['train','val']:
            (directory/'images'/partition).mkdir(parents=True);(directory/'labels'/partition).mkdir(parents=True)
        duplicates=0
        for row in originals:
            sid,partition=row['source'],row['partition']
            destination=directory/'images'/partition/(sid+('.jpg' if modality=='EO' else '.png'))
            if modality=='EO':shutil.copy2(row['image'],destination)
            else:
                with Image.open(row['image']) as image:grayscale_hotspot_source(image,.8).save(destination)
            lines=label_lines(row['polygons']);duplicates+=len(row['polygons'])-len(lines)
            (directory/'labels'/partition/(sid+'.txt')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
        for view in views:
            stem=view['source']+'__'+view['kind']
            with Image.open(view['image']) as source_image:
                image=source_image.convert('RGB') if modality=='EO' else grayscale_hotspot_source(source_image,.8)
                if view['kind']=='large':
                    x,y,w,h=view['window'];image=image.crop((x,y,x+w,y+h));lines=view['labels']
                else:image,lines=small_view(image,view['polygons'],view['factor'],report['modalities'][modality]['imgsz'])
                image.save(directory/'images/train'/(stem+'.png'))
            (directory/'labels/train'/(stem+'.txt')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
            report['views'].append({k:v for k,v in view.items() if k not in ['image','polygons','labels','priority','size']}|{'modality':modality,'stem':stem})
        report['modalities'][modality]['exact_duplicate_labels_removed']=duplicates
        (directory/'dataset.yaml').write_text(yaml.safe_dump({'path':str(directory.resolve()),'train':'images/train','val':'images/val','names':{0:'solar_panel'}},sort_keys=False),encoding='utf-8')
    report['inventory']={p.relative_to(output).as_posix():common.digest(p) for p in output.rglob('*') if p.is_file()}
    common.save(output/'generation_report.json',report)
    return validate(output)


def validate(root=DATA):
    report=common.read(root/'generation_report.json')
    if report['scheme']!=SCHEME or report['recipe']!=RECIPE:raise ValueError('Wrong Panel recipe')
    if set(report['modalities'])!={'EO','IR'}:raise ValueError('Wrong Panel modalities')
    if common.digest(root/'split_manifest.csv')!=report['split_sha256']:raise ValueError('Source split changed')
    if any(common.digest(root/name)!=sha for name,sha in report['inventory'].items()):raise ValueError('Panel data changed')
    if any(common.digest(Path(name))!=sha for name,sha in report['source_sha256'].items()):raise ValueError('Official parent source changed')
    for modality in report['modalities']:
        name=modality.lower()+'_panel';stats=report['modalities'][modality]
        for partition in ['train','val']:
            images=list((root/name/'images'/partition).glob('*'));labels=list((root/name/'labels'/partition).glob('*.txt'))
            if len(images)!=stats[partition+'_images'] or len(labels)!=len(images) or {p.stem for p in images}!={p.stem for p in labels}:
                raise ValueError('Image/label inventory mismatch')
            if partition=='val' and any('__' in p.stem for p in images):raise ValueError('Augmented Val detected')
    return report


if __name__=='__main__':
    import json
    print(json.dumps(build()['modalities'],ensure_ascii=False,indent=2))
