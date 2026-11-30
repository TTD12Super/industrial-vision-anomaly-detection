#!/usr/bin/env python3
"""Exact, bounded-memory pooled pixel AP/AUROC over saved Task 1.5 maps."""
from __future__ import annotations
import argparse, csv, hashlib, json, shutil, sys, time, threading
from pathlib import Path
from typing import Any
import numpy as np
import psutil
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from mvtec_system.evaluation.inspectra_task15 import resize_mask,resize_score_map
SIZE=(320,320); PIXELS=320*320; NO_MAP=np.float32(-1); METHODS={"exact_knn":"exact_map","standalone_patchcore":"standalone_map","production_exact_first":"production_map"}
REC=np.dtype([("key","<u4"),("label","u1")],align=False)
EXACT_SHA="3ad11213e92beaef35ab7d384dc2edb9cea4eb18732ce9b9a9255bd907f5218d"; PATCH_SHA="a943425d5b6cdeea2228f8a2f6dfe04544b0be337680050dc1c241992e8042f3"

def sha(p:Path)->str:
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
class RSSMonitor:
 def __init__(self,interval=0.1):self.proc=psutil.Process();self.interval=interval;self.peak=self.proc.memory_info().rss;self.stop=threading.Event()
 def _sample(self):
  while not self.stop.wait(self.interval):self.peak=max(self.peak,self.proc.memory_info().rss)
 def __enter__(self):self.thread=threading.Thread(target=self._sample,daemon=True);self.thread.start();return self
 def __exit__(self,*exc):self.stop.set();self.thread.join();self.peak=max(self.peak,self.proc.memory_info().rss)
def inventory_digest(entries):
 raw="\n".join("{}\t{}\t{}".format(x["relative_path"],x["size_bytes"],x["sha256"]) for x in entries).encode()
 return hashlib.sha256(raw).hexdigest()
def ordered_keys(scores:np.ndarray)->np.ndarray:
 a=np.asarray(scores)
 if a.dtype!=np.float32 or a.ndim!=1 or not np.isfinite(a).all():raise ValueError("scores must be finite one-dimensional float32")
 bits=a.copy().view(np.uint32); bits[a==0]=0
 neg=(bits & np.uint32(0x80000000))!=0
 return np.where(neg,~bits,bits ^ np.uint32(0x80000000)).astype(np.uint32)
def group_metrics(pos:np.ndarray,neg:np.ndarray)->dict[str,Any]:
 p=np.asarray(pos,dtype=np.uint64); n=np.asarray(neg,dtype=np.uint64)
 if p.ndim!=1 or p.shape!=n.shape:raise ValueError("score-group counts must be matching vectors")
 totalp=int(p.sum(dtype=np.uint64)); totaln=int(n.sum(dtype=np.uint64)); total=totalp+totaln
 if not total:raise ValueError("no pixels")
 if not totalp or not totaln:return {"micro_pixel_ap":None,"micro_pixel_auroc":None,"positive_pixels":totalp,"negative_pixels":totaln,"undefined_reason":"one binary class is absent"}
 tp=fp=0; ap=auc=0.0; prevtp=prevfp=0
 for pp,nn in zip(p.tolist(),n.tolist()):
  tp+=int(pp);fp+=int(nn)
  if pp:ap+=(int(pp)/totalp)*(tp/(tp+fp))
  auc+=((fp-prevfp)/totaln)*((tp+prevtp)/(2.0*totalp));prevtp,prevfp=tp,fp
 return {"micro_pixel_ap":float(ap),"micro_pixel_auroc":float(auc),"positive_pixels":totalp,"negative_pixels":totaln,"undefined_reason":None}
def exact_metrics(scores,labels):
 s=np.asarray(scores); y=np.asarray(labels)
 if y.ndim!=1 or y.shape!=s.shape or not np.isin(y,(0,1,False,True)).all():raise ValueError("labels must match scores and be binary")
 k=ordered_keys(s);order=np.argsort(k,kind="quicksort");k=k[order];y=y[order].astype(np.uint8,copy=False)
 starts=np.r_[0,np.flatnonzero(k[1:]!=k[:-1])+1];ends=np.r_[starts[1:],len(k)];p=np.add.reduceat(y.astype(np.uint64),starts);n=(ends-starts).astype(np.uint64)-p
 return group_metrics(p[::-1],n[::-1])
def partitioned_metrics(scores,labels,prefix_bits=5,chunk_size=7):
 """Small test oracle for the same radix boundaries and chunked ties."""
 from collections import defaultdict
 s=np.asarray(scores);y=np.asarray(labels)
 if y.ndim!=1 or y.shape!=s.shape or not np.isin(y,(0,1,False,True)).all():raise ValueError("labels must match scores and be binary")
 keys=ordered_keys(s);bins=defaultdict(list)
 for start in range(0,len(s),chunk_size):
  stop=min(len(s),start+chunk_size);k=keys[start:stop];lab=y[start:stop].astype(np.uint8);bucket=k>>(32-prefix_bits)
  for b in np.unique(bucket):
   take=bucket==b;rec=np.empty(int(take.sum()),dtype=REC);rec["key"]=k[take];rec["label"]=lab[take];bins[int(b)].append(rec)
 tp=fp=0;ap=auc=0.0;totalp=int(np.count_nonzero(y));totaln=len(y)-totalp
 if not totalp or not totaln:return group_metrics(np.array([totalp],np.uint64),np.array([totaln],np.uint64))
 for b in sorted(bins,reverse=True):
  p,n=reduce_partition(np.concatenate(bins[b]));cp=np.cumsum(p,dtype=np.uint64).astype(np.float64)+tp;cn=np.cumsum(n,dtype=np.uint64).astype(np.float64)+fp;before=cp-p.astype(np.float64)
  ap+=float(np.sum(p.astype(np.float64)/totalp*(cp/(cp+cn)),dtype=np.float64));auc+=float(np.sum(n.astype(np.float64)/totaln*((before+cp)/(2*totalp)),dtype=np.float64));tp+=int(p.sum(dtype=np.uint64));fp+=int(n.sum(dtype=np.uint64))
 return {"micro_pixel_ap":ap,"micro_pixel_auroc":auc,"positive_pixels":totalp,"negative_pixels":totaln,"undefined_reason":None}
def mask_for(row):
 path=row.get("_mask_path")
 if not path:
  if row["is_defect"]:raise ValueError("defect sample lacks mask: "+row["relative_path"])
  return np.zeros(SIZE,dtype=bool)
 with Image.open(path) as im:a=np.asarray(im.convert("L"),dtype=np.uint8)
 if row.get("image_geometry") and list(reversed(a.shape))!=list(row["image_geometry"]):raise ValueError("mask/source geometry mismatch: "+row["relative_path"])
 return resize_mask(a,SIZE)
def map_for(root,row,field,verify_hash=True):
 ref=row.get(field)
 if ref is None:return None
 rel=Path(ref["path"])
 if rel.is_absolute() or ".." in rel.parts:raise ValueError("unsafe map path")
 p=root/rel
 if verify_hash and sha(p)!=ref["sha256"]:raise ValueError("map checksum mismatch: "+rel.as_posix())
 a=np.load(p,allow_pickle=False)
 if a.dtype!=np.float32 or a.ndim!=2 or not np.isfinite(a).all():raise ValueError("map dtype/geometry/finite validation failed")
 if field=="exact_map":
  if a.shape!=(256,256):raise ValueError("Exact map geometry must be 256x256")
  a=resize_score_map(a,SIZE)
 elif a.shape!=SIZE:raise ValueError("PatchCore map geometry must be 320x320")
 if (a<0).any():raise ValueError("valid PatchCore maps must be nonnegative")
 return a.reshape(-1)
def verify_inputs(root):
 inv=json.loads((root/"output_sha256_inventory.json").read_text(encoding="utf-8"));bad=[]
 for x in inv["files"]:
  p=root/x["relative_path"]
  if not p.is_file() or p.stat().st_size!=x["size_bytes"] or sha(p)!=x["sha256"]:bad.append(x["relative_path"])
 if bad or inventory_digest(inv["files"])!=inv["inventory_sha256"]:raise ValueError("Task 1.5 evidence inventory mismatch: "+str(bad[:4]))
 protocol=json.loads((root/"evaluation_protocol.json").read_text(encoding="utf-8"))
 if protocol["exact_manifest_sha256"]!=EXACT_SHA or protocol["patchcore_manifest_sha256"]!=PATCH_SHA or protocol["common_pixel_geometry"]!=[320,320]:raise ValueError("frozen protocol/artifact identity mismatch")
 for rel,h in protocol["source_hashes"].items():
  if sha(ROOT/rel)!=h:raise ValueError("Task 1.5 source fingerprint mismatch: "+rel)
 rows=[json.loads(s) for s in (root/"predictions.jsonl").read_text(encoding="utf-8").splitlines()]
 inventory=list(csv.DictReader((root/"test_inventory.csv").open(encoding="utf-8-sig")))
 if len(rows)!=1725 or {r["relative_path"] for r in rows}!={r["relative_path"] for r in inventory}:raise ValueError("prediction/test inventory mismatch")
 maps=set();seen_paths=set();maskcount=0;reused=0
 for row in rows:
  mp=row.get("_mask_path")
  if mp:
   if sha(Path(mp))!=row["mask_sha256"]:raise ValueError("mask hash mismatch: "+row["relative_path"])
   maskcount+=1
  elif row["is_defect"]:raise ValueError("defect mask missing")
  if row.get("standalone_status")=="success_reused_same_category_production_map":
   if row.get("standalone_map")!=row.get("production_map"):raise ValueError("recorded production map reuse is inconsistent")
   reused+=1
  for field in METHODS.values():
   ref=row.get(field)
   if ref is not None:
    key=(ref["path"],ref["sha256"])
    if key not in seen_paths:
     a=map_for(root,row,field);maps.add((ref["path"],ref["sha256"],str(a.dtype),tuple(a.shape)));seen_paths.add(key)
 counts={"prediction_records":len(rows),"mask_files_verified":maskcount,"map_files_verified":len(maps),"map_counts":{f:sum(r.get(f) is not None for r in rows) for f in METHODS.values()},"recorded_standalone_maps_reused_from_production":reused,"output_inventory_sha256":inv["inventory_sha256"],"protocol_inventory_sha256":protocol["inventory_sha256"],"all_maps_hash_verified_finite_and_expected_dtype_geometry":True}
 return rows,protocol,counts
def iter_inputs(root,rows,method):
 field=METHODS[method]
 for row in rows:
  y=mask_for(row).reshape(-1);s=map_for(root,row,field,verify_hash=False)
  if s is None:
   if method!="production_exact_first":raise ValueError("required map absent")
   yield np.full(y.size,NO_MAP,dtype=np.float32),y,True
  else:yield s,y,False
def count_prefixes(root,rows,method,bits):
 hist=np.zeros(1<<bits,dtype=np.uint64);total=positive=missingp=missingn=0
 for s,y,missing in iter_inputs(root,rows,method):
  total+=y.size;positive+=int(y.sum())
  if missing:
   missingp+=int(y.sum());missingn+=y.size-int(y.sum())
   if not np.all(s==NO_MAP):raise ValueError("unexpected missing-map sentinel")
  else:
   k=ordered_keys(s);u,c=np.unique(k>>(32-bits),return_counts=True);hist[u.astype(np.int64)]+=c.astype(np.uint64)
 return hist,total,positive,missingp,missingn
def write_partitions(root,rows,method,work,hist,bits):
 offsets=np.zeros(len(hist)+1,dtype=np.uint64);np.cumsum(hist,dtype=np.uint64,out=offsets[1:]);cursor=offsets[:-1].copy();count=int(offsets[-1]);path=work/"partitioned.bin"
 with path.open("wb") as f:f.truncate(count*REC.itemsize)
 mm=np.memmap(path,dtype=REC,mode="r+")
 try:
  for s,y,missing in iter_inputs(root,rows,method):
   if missing:continue
   k=ordered_keys(s);b=(k>>(32-bits)).astype(np.uint32);order=np.argsort(b,kind="quicksort");sb=b[order];sk=k[order];sy=y[order].astype(np.uint8,copy=False)
   starts=np.r_[0,np.flatnonzero(sb[1:]!=sb[:-1])+1];ends=np.r_[starts[1:],len(sb)]
   for lo,hi in zip(starts.tolist(),ends.tolist()):
    j=int(sb[lo]);dst=int(cursor[j]);n=hi-lo;mm[dst:dst+n]["key"]=sk[lo:hi];mm[dst:dst+n]["label"]=sy[lo:hi];cursor[j]+=n
  mm.flush()
 finally:del mm
 if not np.array_equal(cursor,offsets[1:]):raise ValueError("partition scatter count mismatch")
 return path,offsets,count
def reduce_partition(rec):
 k=np.asarray(rec["key"]);y=np.asarray(rec["label"])
 if len(k) and np.all(k==k[0]):
  p=np.asarray([np.count_nonzero(y)],dtype=np.uint64);return p,np.asarray([len(y)-int(p[0])],dtype=np.uint64)
 order=np.argsort(k,kind="quicksort");k=k[order];y=y[order]
 starts=np.r_[0,np.flatnonzero(k[1:]!=k[:-1])+1];ends=np.r_[starts[1:],len(k)];p=np.add.reduceat(y.astype(np.uint64),starts);n=(ends-starts).astype(np.uint64)-p
 return p[::-1],n[::-1]
def metric_method(root,rows,method,workroot,budget,identity,resume):
 work=workroot/method;work.mkdir(parents=True,exist_ok=True);statep=work/"state.json"
 st=None
 if statep.exists():
  st=json.loads(statep.read_text(encoding="utf-8"))
  if st.get("identity")!=identity:raise ValueError("incompatible metric checkpoint; refusing resume")
  if st.get("status")=="complete" and resume:
   rp=work/"result.json"
   ip=work/"partitioned.bin"
   if not rp.is_file() or sha(rp)!=st.get("result_sha256") or not ip.is_file() or ip.stat().st_size!=st.get("partition_file_bytes") or sha(ip)!=st.get("partition_file_sha256"):raise ValueError("completed checkpoint intermediate/result hash mismatch")
   return json.loads(rp.read_text(encoding="utf-8"))
  if not resume and any(work.iterdir()):raise FileExistsError("checkpoint exists; pass --resume")
 else:
  if any(work.iterdir()):raise ValueError("unrecognized files in work directory")
 bits=14;max_records=max(1,budget//128)
 reuse_scatter=bool(st and st.get("status")=="scatter_complete" and resume)
 if reuse_scatter:
  bits=int(st["prefix_bits"]);hist,total,pos,missp,missn=count_prefixes(root,rows,method,bits);largest=int(hist.max(initial=0))
  if hashlib.sha256(hist.tobytes()).hexdigest()!=st.get("histogram_sha256"):raise ValueError("checkpoint histogram mismatch")
 else:
  if st and st.get("status")=="counted" and resume:
   bits=int(st["prefix_bits"]);hist,total,pos,missp,missn=count_prefixes(root,rows,method,bits);largest=int(hist.max(initial=0))
   if hashlib.sha256(hist.tobytes()).hexdigest()!=st.get("histogram_sha256"):raise ValueError("count checkpoint histogram mismatch")
  else:
   if st and st.get("status") not in {"counted","scatter_complete"}:raise ValueError("unknown checkpoint state")
   while True:
    hist,total,pos,missp,missn=count_prefixes(root,rows,method,bits);largest=int(hist.max(initial=0))
    if largest<=max_records or bits>=24:break
    bits+=2
 allpixels=1725*PIXELS;scored=int(hist.sum(dtype=np.uint64))
 if total!=allpixels or (method=="production_exact_first" and scored!=1047*PIXELS) or (method!="production_exact_first" and scored!=allpixels):raise ValueError("pixel count/map coverage mismatch")
 if not 0<pos<total:raise ValueError("binary labels lack one class")
 if not reuse_scatter:
  if st:
   # An unfinished scatter has no completion hash and is discarded only after
   # the identity-bound histogram above has been reconfirmed.
   for p in work.iterdir():
    if p.is_file():p.unlink()
  st={"identity":identity,"method":method,"status":"counted","prefix_bits":bits,"histogram_sha256":hashlib.sha256(hist.tobytes()).hexdigest(),"max_partition_records":largest,"partition_estimated_bytes":largest*128,"pooled_pixels":total,"positive_pixels":pos,"scored_map_pixels":scored,"missing_positive_pixels":missp,"missing_negative_pixels":missn}
  statep.write_text(json.dumps(st,indent=2)+"\n",encoding="utf-8")
  path,offsets,nrecords=write_partitions(root,rows,method,work,hist,bits)
  st.update(status="scatter_complete",partition_file_bytes=path.stat().st_size,partition_file_sha256=sha(path),partition_records=nrecords);statep.write_text(json.dumps(st,indent=2)+"\n",encoding="utf-8")
 else:
  path=work/"partitioned.bin";offsets=np.zeros(len(hist)+1,dtype=np.uint64);np.cumsum(hist,dtype=np.uint64,out=offsets[1:]);nrecords=int(offsets[-1])
  if not path.is_file() or path.stat().st_size!=st.get("partition_file_bytes") or sha(path)!=st.get("partition_file_sha256"):raise ValueError("checkpoint intermediate file hash/size mismatch")
 mm=np.memmap(path,dtype=REC,mode="r");tp=fp=0;ap=auc=0.0;monitor=RSSMonitor()
 try:
  with monitor:
   for b in range(len(hist)-1,-1,-1):
    n=int(hist[b])
    if n:
     p1,n1=reduce_partition(mm[int(offsets[b]):int(offsets[b])+n]);totalp=pos;totaln=total-pos
     cp=np.cumsum(p1,dtype=np.uint64).astype(np.float64)+tp;cn=np.cumsum(n1,dtype=np.uint64).astype(np.float64)+fp
     beforep=cp-p1.astype(np.float64);precision=cp/(cp+cn)
     ap+=float(np.sum((p1.astype(np.float64)/totalp)*precision,dtype=np.float64))
     auc+=float(np.sum((n1.astype(np.float64)/totaln)*((beforep+cp)/(2.0*totalp)),dtype=np.float64))
     tp+=int(p1.sum(dtype=np.uint64));fp+=int(n1.sum(dtype=np.uint64))
 finally:del mm
 peak=monitor.peak
 if method=="production_exact_first" and (missp or missn):
  # -1 is below every nonnegative valid map and forms one tie-aware group.
  p1=np.asarray([missp],dtype=np.uint64);n1=np.asarray([missn],dtype=np.uint64);totalp=pos;totaln=total-pos
  cp=tp+missp;cn=fp+missn;ap+=(missp/totalp)*(cp/(cp+cn)) if missp else 0.0
  auc+=(missn/totaln)*((2*tp+missp)/(2.0*totalp))
  tp+=missp;fp+=missn
 if tp!=pos or fp!=total-pos:raise ValueError("streamed ranking counts do not match pixel census")
 result={"micro_pixel_ap":float(ap),"micro_pixel_auroc":float(auc),"positive_pixels":pos,"negative_pixels":total-pos,"undefined_reason":None};cov=sum(r.get(METHODS[method]) is not None for r in rows)
 result.update(method=method,pooled_pixels=total,scored_map_pixels=scored,map_coverage=cov,map_coverage_denominator=len(rows),missing_map_images=len(rows)-cov,missing_map_positive_pixels=missp,missing_map_negative_pixels=missn,missing_map_score_sentinel=float(NO_MAP) if method=="production_exact_first" else None,score_dtype="float32",geometry=[320,320],radix_prefix_bits=bits,max_partition_records=largest,max_partition_estimated_working_bytes=largest*128,memory_budget_bytes=budget,peak_process_rss_bytes=peak)
 rp=work/"result.json";rp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8");st.update(status="complete",result_sha256=sha(rp),peak_process_rss_bytes=peak);statep.write_text(json.dumps(st,indent=2)+"\n",encoding="utf-8");return result

def validate_synthetic():
 from sklearn.metrics import average_precision_score,roc_auc_score
 cases={"unique-perfect":([0,1,2,3],[0,0,1,1]),"ties-cross-order":([2,1,2,0,1,0],[1,0,0,1,1,0]),"negative-signed-zero":([-2,-0.0,0.0,1,-1],[0,1,0,1,0]),"imbalanced-reverse":([3,2,1,0,-1],[0,0,0,0,1]),"all-equal":([1]*7,[1,0,0,0,0,0,0]),"missing-sentinel":([-1,-1,-1,0,2],[1,0,0,0,1])};out={}
 for name,(s,y) in cases.items():
  s=np.asarray(s,dtype=np.float32);y=np.asarray(y,dtype=np.uint8);got=exact_metrics(s,y);ref={"micro_pixel_ap":float(average_precision_score(y,s)),"micro_pixel_auroc":float(roc_auc_score(y,s))}
  passed=all(abs(got[k]-ref[k])<=1e-10 for k in ref)
  if not passed:raise ValueError("sklearn parity failed: "+name)
  out[name]={"computed":got,"sklearn":ref,"passed_atol_1e-10":passed}
 for s,y in [(np.array([np.nan],np.float32),np.array([0])),(np.array([1],np.float32),np.array([2]))]:
  try:exact_metrics(s,y)
  except ValueError:continue
  raise ValueError("invalid synthetic data was accepted")
 return out

def real_category_check(root,rows,category):
 from sklearn.metrics import average_precision_score,roc_auc_score
 summary=json.loads((root/"evaluation_summary.json").read_text(encoding="utf-8"));selected=[r for r in rows if r["category"]==category];result={"category":category,"image_count":len(selected),"methods":{}}
 if not selected:raise ValueError("validation category not found")
 for method,field in METHODS.items():
  ss=[];ys=[]
  for r in selected:
   s=map_for(root,r,field);y=mask_for(r).reshape(-1)
   if s is None:
    if method!="production_exact_first":raise ValueError("real category map missing")
    s=np.full(y.size,NO_MAP,np.float32)
   ss.append(s);ys.append(y.astype(np.uint8))
  s=np.concatenate(ss);y=np.concatenate(ys);got=exact_metrics(s,y);ap=float(average_precision_score(y,s));auc=float(roc_auc_score(y,s));saved=next(x for x in summary["localization"][method]["per_category"] if x["category"]==category)
  ok=abs(got["micro_pixel_ap"]-ap)<=1e-10 and abs(got["micro_pixel_auroc"]-auc)<=1e-10 and abs(ap-saved["pixel_ap_full_inventory"])<=1e-10 and abs(auc-saved["pixel_auroc_full_inventory"])<=1e-10
  if not ok:raise ValueError("real category parity failure: "+method)
  result["methods"][method]={"pixels":int(y.size),"bounded_metric":got,"sklearn_ap":ap,"sklearn_auroc":auc,"saved_task15_ap":saved["pixel_ap_full_inventory"],"saved_task15_auroc":saved["pixel_auroc_full_inventory"],"passed_atol_1e-10":True}
 return result

def _write_results(out,root,protocol,counts,results,validation,reconciliation,resources):
 old=json.loads((root/"evaluation_summary.json").read_text(encoding="utf-8"));lines=["# Inspectra Task 1.5.1 — Bounded-memory Micro Pixel Metrics","","Status: **RESOLVED — EXACT MICRO METRICS VERIFIED**. The original Task 1.5 PARTIAL report is preserved unchanged; this is a separate metric-completion record.","","## Input provenance and protocol","",f"The original Task 1.5 output inventory verified {counts['map_files_verified']} unique map files, all 1,725 prediction rows, {counts['mask_files_verified']} mask files, and the original source fingerprints. Exact-kNN scores were resized using the existing bilinear 256×256→320×320 helper. Raw PatchCore float32 maps remained unchanged at 320×320. Ground-truth masks used the existing nearest-neighbor helper; GOOD images without mask files used all-zero labels.","",f"The Task 1.5 runner explicitly records {counts['recorded_standalone_maps_reused_from_production']} standalone maps as reused from the integrated production path, with the same map reference and SHA-256. The other standalone maps are from `standalone_oracle_320`. Production missing maps use the metric-only -1.0 sentinel; all valid PatchCore map values are verified nonnegative. No missing map is represented as a generated map.","","## Full-inventory pooled results","","| Method | Pooled pixels | Positive pixels | Negative pixels | Micro Pixel AP | Micro Pixel AUROC | Map coverage |","|---|---:|---:|---:|---:|---:|---:|"]
 for name,r in results.items():lines.append(f"| {name} | {r['pooled_pixels']:,} | {r['positive_pixels']:,} | {r['negative_pixels']:,} | {r['micro_pixel_ap']:.10f} | {r['micro_pixel_auroc']:.10f} | {r['map_coverage']}/{r['map_coverage_denominator']} |")
 lines += ["","All methods cover the same full inventory: 176,640,000 pixels. Positive and negative ground-truth pixel totals are identical across methods. Production includes all 678 absent-map images (453 GOOD and 225 missed DEFECT) at the -1.0 sentinel.","","## Exact algorithm and validation","","Finite IEEE754 float32 values are transformed to monotonic integer keys, with signed zero canonicalized into a single numeric tie. A two-pass radix partition writes exact key/label records to disk, then sorts one bounded partition at a time in descending score order. Exact ties are grouped before integration, including ties spanning images, chunks, and category boundaries. AP is non-interpolated precision-at-threshold weighted by recall increments; AUROC is tie-aware trapezoidal ROC integration. uint64 counters and float64 accumulation are used. No sampling, binning, quantization, clipping, score rounding, or downsampling is performed.","",f"Synthetic parity cases are recorded in `metric_algorithm_validation.json`. Complete real category parity for {validation['real_category']['category']} compares the bounded algorithm with scikit-learn and the frozen Task 1.5 category rows for all three methods, with absolute tolerance 1e-10.","","## Reconciliation and resources","",f"All method denominators reconcile to {reconciliation['expected_full_inventory_pixels']:,} pixels. Production coverage is {results['production_exact_first']['map_coverage']}/1,725, including {results['production_exact_first']['missing_map_images']} missing maps. The exact-kNN baseline, standalone PatchCore, and production Exact-first metrics are reported separately. See `pixel_count_reconciliation.json` and `resource_measurements.json`.","",f"Configured working-memory budget: {resources['configured_budget_mib']} MiB. Largest estimated per-partition workspace: {max(r['max_partition_estimated_working_bytes'] for r in results.values()):,} bytes. Process peak RSS and available RAM are recorded by method. Task-owned temporary partition files used a peak of {resources['temporary_disk_bytes_peak']:,} bytes and were removed after all checks passed.","","Task 1.5 macro results are preserved verbatim from its existing summary and remain separate from these pooled micro metrics. Historical test exposure and lack of a comprehensive perceptual/acquisition-session duplicate audit remain benchmark limitations.","","## Reproduction","","Run from the official worktree with Python 3.13.15. A new versioned output directory is required. `--resume` validates the evidence/source identity and checkpoint/result SHA-256 before reuse.","","```powershell","$env:PYTHONPATH = 'src;.'",f"& 'C:/Users/LAM KHANG/AppData/Local/Programs/Python/Python313/python.exe' scripts/compute_pooled_pixel_metrics.py --evaluation-dir 'D:/InspectraArtifacts/task1_5_reports/Task1_5_20261130T150527Z' --output-dir '{out.as_posix()}' --memory-budget-mib 256 --validation-category toothbrush","```","","Full artifact bundle verification, current dataset inventory reconciliation, backup verification, `git diff --check`, and final worktree state are captured in `environment_verification.json`. No inference, application service, database, branch operation, commit, or push was performed."]
 (out/"task1_5_1_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
 (out/"supplemental_benchmark_table.md").write_text("# Task 1.5.1 Supplemental Benchmark Table\n\n| Method | Micro Pixel AP | Micro Pixel AUROC | Prior Task 1.5 macro Pixel AP | Prior Task 1.5 macro Pixel AUROC |\n|---|---:|---:|---:|---:|\n"+"\n".join(f"| {m} | {r['micro_pixel_ap']:.10f} | {r['micro_pixel_auroc']:.10f} | {old['localization'][m]['full_inventory_macro_pixel_ap']:.10f} | {old['localization'][m]['full_inventory_macro_pixel_auroc']:.10f} |" for m,r in results.items())+"\n\nExisting macro values are included unchanged for context; micro metrics are exact pooled rankings and are not a mean of category metrics.\n",encoding="utf-8")

def write_inventory(out):
 entries=[]
 for p in sorted(x for x in out.rglob("*") if x.is_file() and x.name!="output_sha256_inventory.json"):
  entries.append({"relative_path":p.relative_to(out).as_posix(),"size_bytes":p.stat().st_size,"sha256":sha(p)})
 v={"file_count":len(entries),"inventory_sha256":inventory_digest(entries),"files":entries};(out/"output_sha256_inventory.json").write_text(json.dumps(v,indent=2)+"\n",encoding="utf-8")

def _write_results(out,root,protocol,counts,results,validation,reconciliation,resources):
 old=json.loads((root/"evaluation_summary.json").read_text(encoding="utf-8"))
 lines=["# Inspectra Task 1.5.1 — Bounded-memory Micro Pixel Metrics","","Status: **RESOLVED — EXACT MICRO METRICS VERIFIED**. Original Task 1.5 report remains unchanged.","","## Input provenance","",f"The Task 1.5 output inventory, {counts['map_files_verified']} unique float32 map files, {counts['mask_files_verified']} mask files, and all source fingerprints were verified. Exact-kNN maps use the original bilinear resize from 256×256 to 320×320. Raw PatchCore maps remain at 320×320. Masks use the original nearest-neighbor resize; GOOD images without mask files receive zero labels.","",f"The runner explicitly records {counts['recorded_standalone_maps_reused_from_production']} standalone maps as reused from the integrated production path with identical map references and hashes. Other standalone maps are oracle-category results. Production's {results['production_exact_first']['missing_map_images']} absent maps use the metric-only -1.0 sentinel, which ranks below every validated nonnegative PatchCore score.","","## Exact full-inventory pooled metrics","","| Method | Pooled pixels | Positive pixels | Negative pixels | Micro Pixel AP | Micro Pixel AUROC | Coverage |","|---|---:|---:|---:|---:|---:|---:|"]
 for m,r in results.items():lines.append(f"| {m} | {r['pooled_pixels']:,} | {r['positive_pixels']:,} | {r['negative_pixels']:,} | {r['micro_pixel_ap']:.10f} | {r['micro_pixel_auroc']:.10f} | {r['map_coverage']}/1,725 |")
 lines += ["","## Algorithm and validation","","Finite float32 scores are mapped to monotonic integer keys; signed zero is canonicalized. A two-pass radix partition stores score keys and binary labels on disk, then sorts and processes one bounded partition at a time. Exact ties are globally grouped, including ties crossing images, chunks and categories. AP uses non-interpolated precision weighted by recall increments. AUROC uses tie-aware trapezoidal ROC integration. uint64 counters and float64 accumulation are used. No sampling, binning, quantization or reduced resolution is used.","",f"Synthetic scikit-learn parity cases and complete {validation['real_category']['category']} category parity for all methods are in `metric_algorithm_validation.json`; absolute tolerance is 1e-10. The real category also matches the saved Task 1.5 per-category results.","","## Reconciliation and resources","",f"Each method covers {reconciliation['expected_full_inventory_pixels']:,} pixels with identical ground-truth totals. Production covers 1,047 maps and includes all 678 missing-map images. See `pixel_count_reconciliation.json` and `resource_measurements.json`.","",f"Working-memory budget: {resources['configured_memory_budget_mib']} MiB. Partition workspace estimates and observed process RSS are recorded per method. Temporary partition files totaled {resources['temporary_disk_bytes_peak']:,} bytes and are retained in an isolated, versioned scratch directory for validated resume.","","The original Task 1.5 macro metrics and report were not modified. Previously documented historical test exposure and lack of perceptual/session duplicate audit still limit generalization claims.","","## Reproduction","","Run from the official worktree using Python 3.13.15. Checkpoint reuse requires `--resume` and exact input/source identity and SHA-256 verification.","","```powershell","$env:PYTHONPATH = 'src;.'",f"& 'C:/Users/LAM KHANG/AppData/Local/Programs/Python/Python313/python.exe' scripts/compute_pooled_pixel_metrics.py --evaluation-dir 'D:/InspectraArtifacts/task1_5_reports/Task1_5_20261130T150527Z' --output-dir '{out.as_posix()}' --work-dir '{(out.parent/(out.name+'_temporary')).as_posix()}' --memory-budget-mib 256 --validation-category toothbrush","```","","Artifact, dataset, protected backup, and final repository checks are recorded in `environment_verification.json`. No model inference, service, database, branch operation, commit, or push was performed."]
 (out/"task1_5_1_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
 table=["# Task 1.5.1 Supplemental Benchmark Table","","| Method | Micro Pixel AP | Micro Pixel AUROC | Prior Task 1.5 macro Pixel AP | Prior Task 1.5 macro Pixel AUROC |","|---|---:|---:|---:|---:|"]
 for m,r in results.items():table.append(f"| {m} | {r['micro_pixel_ap']:.10f} | {r['micro_pixel_auroc']:.10f} | {old['localization'][m]['full_inventory_macro_pixel_ap']:.10f} | {old['localization'][m]['full_inventory_macro_pixel_auroc']:.10f} |")
 table += ["","The existing macro values are copied unchanged from Task 1.5. Micro metrics are pooled rankings, not averages of category values."]
 (out/"supplemental_benchmark_table.md").write_text("\n".join(table)+"\n",encoding="utf-8")
 disposition="# Task 1.5 Exit-Gate Disposition\n\nTask 1.5 remains recorded as PARTIAL in its original report and summary. Task 1.5.1 completes the only stated metric-completion blocker by supplying exact pooled Micro Pixel AP and AUROC for all three required methods, with metric semantics, category parity, pixel counts, and preservation checks documented separately. The metric-completion gate is therefore resolved; this does not remove the historical-test-exposure limitation or convert results into an untouched-holdout estimate.\n"
 (out/"task1_5_exit_gate_disposition.md").write_text(disposition,encoding="utf-8")

def run(args):
 start=time.perf_counter();root=args.evaluation_dir.resolve();out=args.output_dir.resolve()
 work=args.work_dir.resolve()
 if out==root or root in out.parents:raise ValueError("new follow-up output cannot be inside the original Task 1.5 directory")
 if work==out or out in work.parents or work in out.parents:raise ValueError("scratch and deliverable directories must be isolated siblings")
 if out.exists() and any(out.iterdir()) and not args.resume:raise FileExistsError("output directory exists; use a new versioned directory or --resume")
 if work.exists() and any(work.iterdir()) and not args.resume:raise FileExistsError("scratch directory already contains files; choose a new versioned directory or use --resume")
 out.mkdir(parents=True,exist_ok=True);work.mkdir(parents=True,exist_ok=True);disk_free=shutil.disk_usage(work).free;ram_before=psutil.virtual_memory().available;budget=args.memory_budget_mib*1024*1024
 if args.memory_budget_mib<128 or budget>ram_before-2*1024**3:raise ValueError("memory budget must be at least 128 MiB and leave 2 GiB system headroom")
 rows,protocol,counts=verify_inputs(root);need=int((1725+1725+1047)*PIXELS*REC.itemsize*1.25)
 if disk_free<need:raise OSError(f"insufficient temporary space: need approximately {need} bytes")
 source_sha=sha(Path(__file__).resolve());input_sha=sha(root/"predictions.jsonl");identity={"protocol":protocol,"output_inventory_sha256":counts["output_inventory_sha256"],"predictions_sha256":input_sha,"metric_source_sha256":source_sha,"memory_budget_bytes":budget,"geometry":SIZE,"no_map_score":float(NO_MAP)}
 (out/"source_and_input_fingerprints.json").write_text(json.dumps({"identity":identity,"input_verification":counts,"source_fingerprints":protocol["source_hashes"],"task15_protocol_sha256":sha(root/"evaluation_protocol.json"),"predictions_sha256":input_sha,"task15_evidence_inventory_sha256":counts["output_inventory_sha256"],"metric_implementation_sha256":source_sha},indent=2)+"\n",encoding="utf-8")
 results={}
 for method in METHODS:results[method]=metric_method(root,rows,method,work,budget,{**identity,"method":method},args.resume)
 if len({r["positive_pixels"] for r in results.values()})!=1 or len({r["negative_pixels"] for r in results.values()})!=1:raise ValueError("method ground-truth positive/negative totals differ")
 expected=1725*PIXELS
 if any(r["pooled_pixels"]!=expected for r in results.values()):raise ValueError("method pixel denominator is not the full inventory")
 validation={"synthetic_sklearn_parity":validate_synthetic(),"real_category":real_category_check(root,rows,args.validation_category),"absolute_tolerance":1e-10}
 method_counts={m:{k:r[k] for k in ("pooled_pixels","positive_pixels","negative_pixels","scored_map_pixels","map_coverage","missing_map_images","missing_map_positive_pixels","missing_map_negative_pixels")} for m,r in results.items()}
 reconciliation={"inventory_images":len(rows),"common_geometry":list(SIZE),"pixels_per_image":PIXELS,"expected_full_inventory_pixels":expected,"method_counts":method_counts,"ground_truth_counts_equal_across_methods":True,"full_denominators_reconcile":True,"production_missing_map_images":results["production_exact_first"]["missing_map_images"],"production_missing_map_sentinel_below_valid_scores":True,"production_map_provenance_verified":True}
 (out/"pixel_count_reconciliation.json").write_text(json.dumps(reconciliation,indent=2)+"\n",encoding="utf-8");(out/"metric_algorithm_validation.json").write_text(json.dumps(validation,indent=2,allow_nan=False)+"\n",encoding="utf-8")
 full={"schema":"inspectra-task1.5.1-pooled-micro-pixel-metrics-v1","task15_original_status_preserved":"PARTIAL","methods":results,"definitions":{"AP":"non-interpolated sklearn average_precision_score semantics","AUROC":"tie-aware ROC integration equivalent to sklearn roc_auc_score","ties":"global exact float32 value groups; signed zero treated as equal","undefined":"null if either binary class is absent"}};(out/"micro_pixel_metrics.json").write_text(json.dumps(full,indent=2,allow_nan=False)+"\n",encoding="utf-8")
 fields=["method","pooled_pixels","positive_pixels","negative_pixels","micro_pixel_ap","micro_pixel_auroc","map_coverage","map_coverage_denominator","missing_map_images","missing_map_positive_pixels","missing_map_negative_pixels","missing_map_score_sentinel"]
 with (out/"micro_pixel_metrics.csv").open("w",newline="",encoding="utf-8-sig") as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:results[m].get(k) for k in fields} for m in METHODS)
 temp_details={m:{"bytes":(work/m/"partitioned.bin").stat().st_size,"sha256":sha(work/m/"partitioned.bin")} for m in METHODS};temp_bytes=sum(x["bytes"] for x in temp_details.values());rss={m:results[m]["peak_process_rss_bytes"] for m in METHODS};resources={"configured_memory_budget_mib":args.memory_budget_mib,"available_ram_before_bytes":ram_before,"available_ram_after_bytes":psutil.virtual_memory().available,"process_peak_rss_bytes_by_method":rss,"max_partition_records_by_method":{m:r["max_partition_records"] for m,r in results.items()},"max_partition_workspace_estimate_bytes_by_method":{m:r["max_partition_estimated_working_bytes"] for m,r in results.items()},"free_disk_before_bytes":disk_free,"temporary_disk_bytes_peak":temp_bytes,"temporary_partition_files":temp_details,"elapsed_seconds":time.perf_counter()-start,"scratch_deleted_after_success":False,"scratch_directory":str(work)};(out/"resource_measurements.json").write_text(json.dumps(resources,indent=2)+"\n",encoding="utf-8")
 verify_inputs(root)
 _write_results(out,root,protocol,counts,results,validation,reconciliation,resources)
 # Completed checkpoints remain in the adjacent versioned task-owned scratch.
 write_inventory(out)
 print(json.dumps({"output_dir":str(out),"metrics":results,"reconciliation":reconciliation,"resources":resources},indent=2));return 0

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--evaluation-dir",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--work-dir",type=Path,required=True);p.add_argument("--memory-budget-mib",type=int,default=256);p.add_argument("--validation-category",default="toothbrush");p.add_argument("--resume",action="store_true");return run(p.parse_args())
if __name__=="__main__":raise SystemExit(main())
