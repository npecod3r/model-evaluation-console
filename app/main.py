from fastapi import FastAPI
from pydantic import BaseModel, Field
app=FastAPI(title='Model Evaluation Console Demo')
class Box(BaseModel): label:str; box:list[float]; score:float=Field(default=1,ge=0,le=1)
class Evaluation(BaseModel): ground_truth:list[Box]; predictions:list[Box]; iou_threshold:float=Field(default=.5,gt=0,le=1); confidence_threshold:float=Field(default=0,ge=0,le=1)
def iou(a,b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3]); inter=max(0,x2-x1)*max(0,y2-y1)
    area=lambda z:max(0,z[2]-z[0])*max(0,z[3]-z[1])
    union=area(a)+area(b)-inter
    return inter/union if union else 0
@app.post('/evaluate')
def evaluate(req:Evaluation):
    preds=[p for p in req.predictions if p.score>=req.confidence_threshold]
    labels=sorted({x.label for x in req.ground_truth}|{x.label for x in preds}); result={}
    for label in labels:
        truth=[x for x in req.ground_truth if x.label==label]; candidates=sorted((x for x in preds if x.label==label),key=lambda x:x.score,reverse=True); used=set(); tp=0; fp=0
        for pred in candidates:
            matches=[(iou(pred.box,g.box),i) for i,g in enumerate(truth) if i not in used]; best=max(matches,default=(0,-1))
            if best[0]>=req.iou_threshold: tp+=1; used.add(best[1])
            else: fp+=1
        fn=len(truth)-tp; precision=tp/(tp+fp) if tp+fp else 0; recall=tp/(tp+fn) if tp+fn else 0
        result[label]={'true_positives':tp,'false_positives':fp,'false_negatives':fn,'precision':precision,'recall':recall,'f1':2*precision*recall/(precision+recall) if precision+recall else 0}
    totals={k:sum(v[k] for v in result.values()) for k in ('true_positives','false_positives','false_negatives')}; tp,fp,fn=totals.values(); totals.update(precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn) if tp+fn else 0)
    return {'thresholds':{'iou':req.iou_threshold,'confidence':req.confidence_threshold},'per_class':result,'overall':totals}
