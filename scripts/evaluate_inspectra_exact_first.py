#!/usr/bin/env python3
"""Frozen-artifact Task 1.5 evaluator using the actual Inspectra AI service."""
from __future__ import annotations

import argparse, csv, gc, hashlib, json, os, platform, sys, time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
from PIL import Image
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.services.mvtec_pipeline_service import MVTECPipelineService
from backend.services.patchcore_localization_service import PatchCoreLocalizationService
from mvtec_system.anomaly.pipeline import infer_image
from mvtec_system.data.preprocessing import SUPPORTED_IMAGE_EXTENSIONS
from mvtec_system.evaluation.inspectra_task15 import (binary_counts, binary_summary,
    expected_calibration_error, resize_mask, resize_score_map)

EXACT_SHA = "3ad11213e92beaef35ab7d384dc2edb9cea4eb18732ce9b9a9255bd907f5218d"
PATCH_SHA = "a943425d5b6cdeea2228f8a2f6dfe04544b0be337680050dc1c241992e8042f3"
SPLIT_SHA = "fac2c931624430c83e1a96f2122691cd5ad319c5f984b43c0bccf5ac7029d432"
RTOL, ATOL, SIZE, NO_MAP = 1e-6, 1e-7, (320, 320), -1.0


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, value: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def csv_write(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows: path.write_text("", encoding="utf-8"); return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def inventory(root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    cats = sorted(p.name for p in root.iterdir() if p.is_dir() and (p/"test").is_dir() and (p/"ground_truth").is_dir())
    rows = []
    for category in cats:
        for path in sorted((root/category/"test").rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS: continue
            subtype = path.parent.name
            rel = path.relative_to(root).as_posix()
            mask = None if subtype == "good" else root/category/"ground_truth"/subtype/f"{path.stem}_mask.png"
            if mask is not None and not mask.is_file(): raise ValueError(f"mask missing: {rel}")
            with Image.open(path) as im:
                im.load(); geometry = list(im.size); rgb = im.convert("RGB")
                decoded = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode()+rgb.tobytes()).hexdigest()
            mask_geometry = None
            if mask is not None:
                with Image.open(mask) as im:
                    im.load(); mask_geometry = list(im.size); labels = set(np.unique(np.asarray(im.convert("L"))).tolist())
                if mask_geometry != geometry: raise ValueError(f"source/mask geometry mismatch: {rel}")
                if not labels.issubset({0,255}): raise ValueError(f"invalid mask labels: {rel}")
            rows.append({"relative_path":rel,"category":category,"defect_type":subtype,
                "is_defect":subtype!="good","image_path":path,"mask_path":mask,
                "image_sha256":sha(path),"decoded_rgb_sha256":decoded,
                "mask_sha256":sha(mask) if mask else "","image_geometry":geometry,
                "mask_geometry":mask_geometry})
    return rows, cats


def audit_content_inventory(root: Path, baseline: Path) -> dict[str, Any]:
    expected={}
    with baseline.open(encoding="utf-8") as handle:
        for line in handle:
            row=json.loads(line);expected[row["relative_path"]]=(int(row["size_bytes"]),row["sha256"])
    actual={}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel=path.relative_to(root).as_posix();actual[rel]=(path.stat().st_size,sha(path))
    missing=sorted(set(expected)-set(actual));extra=sorted(set(actual)-set(expected))
    changed=sorted(k for k in set(expected)&set(actual) if expected[k]!=actual[k])
    return {"baseline_sha256":sha(baseline),"baseline_entries":len(expected),"actual_entries":len(actual),"missing_count":len(missing),"extra_count":len(extra),"mismatch_count":len(changed),"missing_examples":missing[:10],"extra_examples":extra[:10],"mismatch_examples":changed[:10],"passed":not missing and not extra and not changed,"actual_inventory_sha256":hashlib.sha256("\n".join(f"{k}\t{v[0]}\t{v[1]}" for k,v in sorted(actual.items())).encode()).hexdigest(),"_actual":actual}


def audit_dataset_roots(raw:Path,processed:Path,baseline_dir:Path)->dict[str,Any]:
    raw_result=audit_content_inventory(raw,baseline_dir/"raw_content_sha256_inventory.jsonl")
    processed_result=audit_content_inventory(processed,baseline_dir/"processed_content_sha256_inventory.jsonl")
    patchcore=[]
    with (baseline_dir/"patchcore_source_inventory_copy.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            r=json.loads(line);patchcore.append(r)
    source_mismatches=[]
    for source in patchcore:
        rel=source.get("relative_path")
        current=raw_result["_actual"].get(rel)
        if current is None or current[1]!=source.get("sha256") or (source.get("size_bytes") is not None and current[0]!=source.get("size_bytes")):
            source_mismatches.append(rel)
    raw_values=raw_result.pop("_actual");processed_values=processed_result.pop("_actual")
    current_trainval=set()
    current_test_hashes=set()
    for rel,(size,digest) in raw_values.items():
        parts=rel.split("/")
        if len(parts)>2 and parts[1] in {"train","test"}:
            if parts[1]=="test": current_test_hashes.add(digest)
            elif parts[2] in {"good","defect"}: current_trainval.add(digest)
    duplicate_hashes=sorted(current_test_hashes & current_trainval)
    decoded_audit_path=ROOT/"reports/experiments/goal_15_category_heatmap_methods_320/decoded_pixel_split_audit.json"
    decoded=json.loads(decoded_audit_path.read_text(encoding="utf-8")) if decoded_audit_path.is_file() else None
    return {"raw":raw_result,"processed":processed_result,"patchcore_build_source":{"entries":len(patchcore),"mismatch_count":len(source_mismatches),"mismatch_examples":source_mismatches[:10],"passed":not source_mismatches},"current_exact_content_cross_split_duplicate_sha_count":len(duplicate_hashes),"current_exact_content_cross_split_duplicate_examples":duplicate_hashes[:10],"available_decoded_pixel_audit":decoded,"passed":raw_result["passed"] and processed_result["passed"] and not source_mismatches}


def save_map(out: Path, key: str, index: int, value: np.ndarray | None) -> dict[str,str] | None:
    if value is None: return None
    path=out/"maps"/key/f"{index:04}.npy"; path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("wb") as f: np.save(f,np.asarray(value,dtype=np.float32),allow_pickle=False)
    return {"path":path.relative_to(out).as_posix(),"sha256":sha(path)}


def load_map(out: Path, desc: dict[str,str] | None) -> np.ndarray | None:
    if not desc: return None
    path=out/desc["path"]
    if sha(path)!=desc["sha256"]: raise ValueError(f"map hash mismatch: {desc['path']}")
    value=np.load(path,allow_pickle=False)
    if value.ndim!=2 or not np.isfinite(value).all(): raise ValueError(f"invalid map: {desc['path']}")
    return value.astype(np.float32,copy=False)


def source_hashes() -> dict[str,str]:
    names=[Path(__file__),ROOT/"src/mvtec_system/evaluation/inspectra_task15.py",
        ROOT/"backend/services/mvtec_pipeline_service.py",ROOT/"backend/services/patchcore_localization_service.py",
        ROOT/"src/mvtec_system/anomaly/pipeline.py",ROOT/"src/mvtec_system/core/dinov2.py"]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in names}


def identity_rows(out:Path, identity:dict[str,Any]) -> list[dict[str,Any]]:
    state=out/"run_identity.json"; stream=out/"predictions.jsonl"
    if not state.exists() and not stream.exists(): save_json(state,identity); return []
    if not state.exists() or json.loads(state.read_text(encoding="utf-8"))!=identity:
        raise ValueError("resume refused: source/artifact/inventory/config identity differs")
    rows=[json.loads(line) for line in stream.read_text(encoding="utf-8").splitlines()] if stream.exists() else []
    ids=[r["relative_path"] for r in rows]
    if len(ids)!=len(set(ids)): raise ValueError("resume refused: duplicate prediction rows")
    for row in rows:
        for key in ("exact_map","standalone_map","production_map"): load_map(out,row.get(key))
    return rows


def capture_infer(capture:list[dict[str,Any]], *args, **kwargs):
    start=time.perf_counter(); value=infer_image(*args,**kwargs)
    value["_eval_ms"]=(time.perf_counter()-start)*1000; capture.append(value); return value


def result_fields(result:dict[str,Any], raw:dict[str,Any]) -> dict[str,Any]:
    rejected=bool(raw.get("rejected")); score=raw.get("anomaly_score"); threshold=raw.get("threshold")
    return {"status":result.get("status","error"),"top1_category":raw.get("predicted_category") or result.get("predicted_category"),
        "confidence":raw.get("confidence") if raw.get("confidence") is not None else result.get("classification_confidence"),
        "routing_outcome":"rejected" if rejected else "accepted","routed_category":None if rejected else raw.get("category"),
        "rejection_reason":raw.get("reason","") if rejected else "","decision":None if rejected else raw.get("label"),
        "exact_score":score,"exact_threshold":threshold,"score_margin":float(score)-float(threshold) if score is not None and threshold is not None else None,
        "localization_eligible":not rejected and raw.get("label")=="DEFECT","global_distance_ood":raw.get("global_distance_ood")}


def compare(a:dict[str,Any],b:dict[str,Any]) -> dict[str,Any]:
    fields=("predicted_category","category","confidence","rejected","label","threshold")
    changes={k:[a.get(k),b.get(k)] for k in fields if a.get(k)!=b.get(k)}
    x,y=a.get("anomaly_score"),b.get("anomaly_score")
    diff=abs(float(x)-float(y)) if x is not None and y is not None else None
    violation=diff is not None and not np.isclose(x,y,rtol=RTOL,atol=ATOL)
    return {"same":not changes and not violation,"field_differences":changes,"score_difference":diff,"score_tolerance_violation":violation}


def plot_matrix(matrix:np.ndarray,labels:list[str],path:Path,title:str)->None:
    fig,ax=plt.subplots(figsize=(max(9,len(labels)*.5),max(7,len(labels)*.45)))
    im=ax.imshow(matrix,cmap="Blues",aspect="auto");fig.colorbar(im,ax=ax)
    ax.set_xticks(range(len(labels)),labels,rotation=60,ha="right");ax.set_yticks(range(len(labels)),labels)
    ax.set(xlabel="Predicted",ylabel="Ground truth",title=title);fig.tight_layout();fig.savefig(path,dpi=180);plt.close(fig)


def class_metrics(rows:list[dict[str,Any]],cats:list[str],out:Path)->dict[str,Any]:
    y=[r["category"] for r in rows]; top=[r["top1_category"] for r in rows]
    route=[r["routed_category"] or "UNKNOWN" for r in rows]; accepted=np.array([r["routing_outcome"]=="accepted" for r in rows])
    correct=np.asarray([a==b for a,b in zip(y,top)]); cm=confusion_matrix(y,top,labels=cats)
    cmr=confusion_matrix(y,route,labels=[*cats,"UNKNOWN"])
    plot_matrix(cm,cats,out/"product_classification_confusion_matrix.png","Product top-1 confusion")
    plot_matrix(cmr,[*cats,"UNKNOWN"],out/"product_routing_confusion_matrix.png","Product router confusion")
    conf=np.asarray([float(r["confidence"]) for r in rows]); defect=np.asarray([r["is_defect"] for r in rows])
    for mask,label,color in ((~defect,"GOOD","#3572b0"),(defect,"DEFECT","#dd792d")):
        plt.hist(conf[mask],bins=np.linspace(0,1,21),alpha=.55,label=f"{label} n={mask.sum()}",color=color)
    plt.xlabel("Top-1 confidence");plt.ylabel("Images");plt.title("Confidence by ground-truth defect status");plt.legend();plt.tight_layout();plt.savefig(out/"classification_confidence_distribution.png",dpi=180);plt.close()
    per=[]
    for cat in cats:
        ix=[i for i,v in enumerate(y) if v==cat]; t=[top[i] for i in ix]
        per.append({"category":cat,"support":len(ix),"top1_correct":int(sum(y[i]==top[i] for i in ix)),"top1_accuracy":float(np.mean([y[i]==top[i] for i in ix])),"accepted":int(accepted[ix].sum()),"router_acceptance_rate":float(accepted[ix].mean()),"correct_accepted":int(sum(accepted[i] and y[i]==route[i] for i in ix))})
    csv_write(out/"per_category_classification_metrics.csv",per)
    return {"total":len(rows),"top1_correct":int(correct.sum()),"top1_accuracy":float(correct.mean()),
        "correct_accepted":int(sum(accepted[i] and route[i]==y[i] for i in range(len(y))),),
        "accepted_only_accuracy":float(np.mean([route[i]==y[i] for i in range(len(y)) if accepted[i]])) if accepted.any() else None,
        "router_acceptance_rate":float(accepted.mean()),"accepted":int(accepted.sum()),"unknown":int((~accepted).sum()),"coverage":float(accepted.mean()),
        "macro_precision":float(precision_score(y,top,labels=cats,average="macro",zero_division=0)),"weighted_precision":float(precision_score(y,top,labels=cats,average="weighted",zero_division=0)),
        "macro_recall":float(recall_score(y,top,labels=cats,average="macro",zero_division=0)),"weighted_recall":float(recall_score(y,top,labels=cats,average="weighted",zero_division=0)),
        "macro_f1":float(f1_score(y,top,labels=cats,average="macro",zero_division=0)),"weighted_f1":float(f1_score(y,top,labels=cats,average="weighted",zero_division=0)),
        "confidence_mean":float(conf.mean()),"confidence_median":float(np.median(conf)),"confidence_min":float(conf.min()),"confidence_max":float(conf.max()),
        "ece_15_equal_width":expected_calibration_error(conf,correct,bins=15),"good_top1_accuracy":float(correct[~defect].mean()),"defect_top1_accuracy":float(correct[defect].mean()),
        "top1_confusion_matrix":cm.tolist(),"routed_confusion_matrix":cmr.tolist(),"routed_confusion_labels":[*cats,"UNKNOWN"],"per_category":per}


def defect_metrics(rows:list[dict[str,Any]],cats:list[str],out:Path)->dict[str,Any]:
    eligible=[r for r in rows if r["routing_outcome"]=="accepted" and r.get("decision") in {"GOOD","DEFECT"}]
    y=np.asarray([r["is_defect"] for r in eligible]); pred=np.asarray([r["decision"]=="DEFECT" for r in eligible]); scores=np.asarray([r["exact_score"] for r in eligible],dtype=float)
    tn,fp,fn,tp=(int(np.sum((~y)&(~pred))),int(np.sum((~y)&pred)),int(np.sum(y&(~pred))),int(np.sum(y&pred)))
    cm=np.array([[tn,fp],[fn,tp]]);plot_matrix(cm,["GOOD","DEFECT"],out/"defect_classification_confusion_matrix.png","Exact-kNN decision confusion")
    auc=float(roc_auc_score(y,scores)) if y.any() and (~y).any() else None;ap=float(average_precision_score(y,scores)) if y.any() else None
    if auc is not None:
        x,z,_=roc_curve(y,scores);plt.plot(x,z,label=f"AUROC {auc:.4f}");plt.plot([0,1],[0,1],"--",color="gray");plt.xlabel("FPR");plt.ylabel("TPR");plt.title("Exact-kNN image ROC, accepted only");plt.legend();plt.tight_layout();plt.savefig(out/"defect_classification_roc.png",dpi=180);plt.close()
    if ap is not None:
        p,r,_=precision_recall_curve(y,scores);plt.plot(r,p,label=f"AP {ap:.4f}");plt.xlabel("Recall");plt.ylabel("Precision");plt.title("Exact-kNN image precision-recall, accepted only");plt.legend();plt.tight_layout();plt.savefig(out/"defect_classification_precision_recall.png",dpi=180);plt.close()
    per=[]; macro_auc=[];macro_ap=[]
    for cat in cats:
        items=[r for r in eligible if r["category"]==cat]; cy=np.asarray([r["is_defect"] for r in items]);cp=np.asarray([r["decision"]=="DEFECT" for r in items]);cs=np.asarray([r["exact_score"] for r in items],float)
        ctn,cfp,cfn,ctp=int(np.sum(~cy&~cp)),int(np.sum(~cy&cp)),int(np.sum(cy&~cp)),int(np.sum(cy&cp))
        ca=float(roc_auc_score(cy,cs)) if cy.any() and (~cy).any() else None;cap=float(average_precision_score(cy,cs)) if cy.any() else None
        if ca is not None:macro_auc.append(ca)
        if cap is not None:macro_ap.append(cap)
        per.append({"category":cat,"support":len(items),"coverage":len(items)/max(1,sum(r["category"]==cat for r in rows)),"tn":ctn,"fp":cfp,"fn":cfn,"tp":ctp,"accuracy":(ctn+ctp)/max(1,len(items)),"precision":ctp/max(1,ctp+cfp),"recall":ctp/max(1,ctp+cfn),"specificity":ctn/max(1,ctn+cfp),"f1":2*ctp/max(1,2*ctp+cfp+cfn),"auroc":ca,"average_precision":cap})
    csv_write(out/"per_category_defect_metrics.csv",per)
    failed=[r for r in rows if r["status"]=="error" or r["routing_outcome"]!="accepted"]
    fp_rows=[r for r in rows if not r["is_defect"] and r.get("decision")=="DEFECT"]
    fn_rows=[r for r in rows if r["is_defect"] and (r.get("decision")!="DEFECT" or r["routing_outcome"]!="accepted")]
    csv_write(out/"failed_or_rejected_samples.csv",failed);csv_write(out/"false_positive_samples.csv",fp_rows);csv_write(out/"false_negative_samples.csv",fn_rows)
    unknown=len(rows)-len(eligible)
    return {"tn":tn,"fp":fp,"fn":fn,"tp":tp,"accuracy":(tn+tp)/max(1,len(eligible)),"balanced_accuracy":((tp/max(1,tp+fn))+(tn/max(1,tn+fp)))/2,"precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn),"specificity":tn/max(1,tn+fp),"f1":2*tp/max(1,2*tp+fp+fn),"mcc":float((tp*tn-fp*fn)/np.sqrt(max(1,(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))),"false_positive_rate":fp/max(1,fp+tn),"false_negative_rate":fn/max(1,fn+tp),"auroc_accepted_pooled_raw_score":auc,"average_precision_accepted_pooled_raw_score":ap,"macro_category_auroc":float(np.mean(macro_auc)) if macro_auc else None,"macro_category_ap":float(np.mean(macro_ap)) if macro_ap else None,"accepted_denominator":len(eligible),"coverage":len(eligible)/len(rows),"unknown_or_error_count":unknown,"unknown_or_error_good":sum(not r["is_defect"] for r in failed),"unknown_or_error_defect":sum(r["is_defect"] for r in failed),"end_to_end_missed_defects":sum(r["is_defect"] and r.get("decision")!="DEFECT" for r in rows),"all_record_correctness_rate":sum(r["status"]=="completed" and r["routing_outcome"]=="accepted" and ((r.get("decision")=="DEFECT")==r["is_defect"]) for r in rows)/len(rows),"per_category":per}


def local_metrics(rows:list[dict[str,Any]],cats:list[str],out:Path,thresholds:dict[str,dict[str,float]])->dict[str,Any]:
    modes={"exact_knn":"exact_map","standalone_patchcore":"standalone_map","production_exact_first":"production_map"}
    all_counts={m:dict(tn=0,fp=0,fn=0,tp=0) for m in modes};cov={m:0 for m in modes};defcov={m:0 for m in modes};per=[];auc_macro={m:[] for m in modes};ap_macro={m:[] for m in modes};prod_good_fp=0
    for cat in cats:
        items=[r for r in rows if r["category"]==cat]; catcounts={m:dict(tn=0,fp=0,fn=0,tp=0) for m in modes}; truths=[];score_lists={m:[] for m in modes}
        for r in items:
            if r.get("_mask_path"):
                with Image.open(r["_mask_path"]) as im: mask=np.asarray(im.convert("L"))
            else:
                with Image.open(r["_image_path"]) as im: w,h=im.size
                mask=np.zeros((h,w),dtype=np.uint8)
            truth=resize_mask(mask,SIZE);truths.append(truth.reshape(-1))
            for mode,field in modes.items():
                threshold=thresholds[mode][cat]
                m=load_map(out,r.get(field))
                if m is None:
                    scores=np.full(SIZE[0]*SIZE[1],NO_MAP,dtype=np.float32); pred=np.zeros(SIZE,dtype=bool)
                else:
                    cov[mode]+=1
                    if r["is_defect"]:defcov[mode]+=1
                    scores=resize_score_map(m,SIZE).reshape(-1);pred=scores.reshape(SIZE)>=threshold
                score_lists[mode].append(scores)
                c=binary_counts(truth.reshape(-1),pred.reshape(-1))
                for k in c:catcounts[mode][k]+=c[k];all_counts[mode][k]+=c[k]
                if mode=="production_exact_first" and not r["is_defect"] and c["fp"]:prod_good_fp+=1
        truth_all=np.concatenate(truths)
        for mode in modes:
            scores=np.concatenate(score_lists[mode]);auc=float(roc_auc_score(truth_all,scores)) if truth_all.any() and (~truth_all).any() else None;ap=float(average_precision_score(truth_all,scores)) if truth_all.any() else None
            if auc is not None:auc_macro[mode].append(auc)
            if ap is not None:ap_macro[mode].append(ap)
            per.append({"category":cat,"method":mode,"images":len(items),"map_coverage":sum(r.get(modes[mode]) is not None for r in items),"pixel_ap_full_inventory":ap,"pixel_auroc_full_inventory":auc,**binary_summary(catcounts[mode]),"pixel_threshold":thresholds[mode][cat],"positive_pixels":int(truth_all.sum())})
    csv_write(out/"per_category_localization_metrics.csv",per)
    result={}
    for mode in modes:
        cc={k:sum(r[k] for r in per if r["method"]==mode) for k in ("tn","fp","fn","tp")}
        result[mode]={"map_coverage_count":cov[mode],"map_coverage_rate":cov[mode]/len(rows),"true_defect_map_coverage_count":defcov[mode],"true_defect_map_coverage_rate":defcov[mode]/max(1,sum(r["is_defect"] for r in rows)),"full_inventory_macro_pixel_ap":float(np.mean(ap_macro[mode])) if ap_macro[mode] else None,"full_inventory_macro_pixel_auroc":float(np.mean(auc_macro[mode])) if auc_macro[mode] else None,"thresholded_full_inventory":binary_summary(cc),"per_category":[r for r in per if r["method"]==mode],"micro_pixel_ap":None,"micro_pixel_auroc":None,"micro_metric_status":"Not computed; full pooled score ranking requires >1 GB of arrays plus ranking workspace. Per-category exact metrics and pooled threshold counts are reported."}
    result["production_exact_first"].update({"accepted_defect_localization_eligibility":sum(r["localization_eligible"] for r in rows),"false_positive_localized_good_images":prod_good_fp,"continuous_no_map_metric_sentinel":NO_MAP,"sentinel_is_not_a_generated_map":True})
    return result


def qualitative(rows:list[dict[str,Any]],out:Path)->None:
    for cat in sorted({r["category"] for r in rows}):
        candidates=[r for r in rows if r["category"]==cat and r["is_defect"]]
        if not candidates:continue
        r=candidates[0]
        with Image.open(r["_image_path"]) as im:original=im.convert("RGB").resize(SIZE,Image.Resampling.LANCZOS)
        with Image.open(r["_mask_path"]) as im:mask=resize_mask(np.asarray(im.convert("L")),SIZE)
        exact=load_map(out,r.get("exact_map"));stand=load_map(out,r.get("standalone_map"));prod=load_map(out,r.get("production_map"))
        fig,axes=plt.subplots(1,6,figsize=(20,4));axes[0].imshow(original);axes[0].set_title("Original");axes[1].imshow(mask,cmap="gray",vmin=0,vmax=1);axes[1].set_title("Ground truth")
        axes[2].imshow(resize_score_map(exact) if exact is not None else np.zeros(SIZE),cmap="inferno");axes[2].set_title("Exact-kNN 256→320")
        axes[3].imshow(stand if stand is not None else np.zeros(SIZE),cmap="inferno");axes[3].set_title("Raw PatchCore standalone")
        axes[4].imshow(original);axes[4].imshow(stand,cmap="inferno",alpha=.45) if stand is not None else None;axes[4].set_title("PatchCore overlay")
        axes[5].imshow(original);axes[5].imshow(prod,cmap="inferno",alpha=.45) if prod is not None else axes[5].text(.5,.5,r.get("localization_status","no map"),transform=axes[5].transAxes,ha="center",color="white");axes[5].set_title(f"Production {r.get('localization_status')} / {r.get('decision')}")
        for ax in axes:ax.axis("off")
        fig.suptitle(f"{cat} / {r['defect_type']} / decision={r.get('decision')} / scores are not defect probabilities");fig.tight_layout();fig.savefig(out/f"qualitative_{cat}.png",dpi=180);plt.close(fig)


def evaluate(a:argparse.Namespace)->int:
    out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True);dataset=a.dataset_root.resolve();exact=a.exact_artifact_root.resolve();patch=a.patchcore_artifact_root.resolve()
    if sha(exact/"artifact_manifest.json")!=EXACT_SHA or sha(exact/"classification_split.csv")!=SPLIT_SHA or sha(patch/"manifest.json")!=PATCH_SHA:raise ValueError("Frozen artifact or split identity mismatch")
    dataset_audit=audit_dataset_roots(dataset,a.processed_dataset_root.resolve(),a.inventory_baseline_dir.resolve())
    save_json(out/"dataset_integrity.json",dataset_audit)
    if not dataset_audit["passed"]:raise ValueError("Dataset content differs from the verified reconciliation/build provenance")
    items,cats=inventory(dataset)
    if (len(items),sum(r["defect_type"]=="good" for r in items),sum(r["is_defect"] for r in items),len(cats))!=(1725,467,1258,15):raise ValueError("Official MVTec inventory counts differ from expected 1725/467/1258/15")
    with (exact/"classification_split.csv").open(newline="",encoding="utf-8-sig") as f:split={x["image_path"].replace("\\","/") for x in csv.DictReader(f)}
    if any(r["relative_path"] in split for r in items):raise ValueError("test overlaps frozen train/validation manifest")
    inv=[]
    for r in items:inv.append({k:(json.dumps(v) if isinstance(v,(list,dict)) else str(v) if isinstance(v,Path) else v) for k,v in r.items() if k not in {"image_path","mask_path"}})
    csv_write(out/"test_inventory.csv",inv);invsha=sha(out/"test_inventory.csv")
    config={"protocol":"Frozen-artifact evaluation on the historically exposed official MVTec AD test split","inventory_sha256":invsha,"exact_manifest_sha256":EXACT_SHA,"patchcore_manifest_sha256":PATCH_SHA,"split_sha256":SPLIT_SHA,"device":a.device,"common_pixel_geometry":SIZE,"mask_resize":"nearest","score_map_resize":"bilinear","no_localization_score_sentinel":NO_MAP,"sentinel_is_not_map":True,"decision_tolerances":{"rtol":RTOL,"atol":ATOL},"source_hashes":source_hashes()}
    ident={**config,"schema":1};state=out/"run_identity.json";stream=out/"predictions.jsonl"
    if state.exists():
        if not a.resume:raise ValueError("output directory already has a run; pass --resume to continue it")
        if json.loads(state.read_text(encoding="utf-8"))!=ident:raise ValueError("resume identity mismatch")
        rows=[json.loads(x) for x in stream.read_text(encoding="utf-8").splitlines()] if stream.exists() else []
        ids=[r["relative_path"] for r in rows]
        if len(ids)!=len(set(ids)):raise ValueError("resume predictions contain duplicates")
        for r in rows:
            for key in ("exact_map","standalone_map","production_map"):load_map(out,r.get(key))
    else:
        if a.resume:raise ValueError("--resume requested but no prior run identity exists")
        rows=[];save_json(state,ident)
    done={r["relative_path"] for r in rows};save_json(out/"evaluation_protocol.json",{**config,"inventory_counts":{"categories":15,"images":1725,"good":467,"defect":1258},"test_set_caveat":"Historically exposed; not an untouched holdout or proof of real-world generalization."})
    proc=psutil.Process();rss0=proc.memory_info().rss;t=time.perf_counter();localizer=PatchCoreLocalizationService(patch);legacy=MVTECPipelineService(exact,device=a.device)
    if not legacy.initialize():raise RuntimeError("legacy AI service did not initialize")
    init0=time.perf_counter()-t;t=time.perf_counter();enabled=MVTECPipelineService(exact,device=a.device,encoder_factory=lambda *args,**kwargs:legacy._encoder,localization_service=localizer)
    if not enabled.initialize():raise RuntimeError("enabled AI service did not initialize")
    init1=time.perf_counter()-t
    patch_thresholds={c:float(localizer._thresholds["categories"][c]["threshold"]) for c in cats}
    exact_threshold_record=json.loads((exact/"pixel_thresholds.json").read_text(encoding="utf-8"))
    exact_thresholds={c:float(exact_threshold_record["categories"][c]["threshold"]) for c in cats}
    thresholds={"exact_knn":exact_thresholds,"standalone_patchcore":patch_thresholds,"production_exact_first":patch_thresholds}
    f=stream.open("a",encoding="utf-8")
    try:
        for ix,item in enumerate(items):
            if item["relative_path"] in done:continue
            row={k:item[k] for k in ("relative_path","category","defect_type","is_defect","image_sha256","mask_sha256","image_geometry")};row.update({"_image_path":str(item["image_path"]),"_mask_path":str(item["mask_path"]) if item["mask_path"] else None,"exact_artifact":EXACT_SHA,"patchcore_artifact":PATCH_SHA})
            try:
                cap=[];legacy.inference_fn=lambda *x,_c=cap,**kw:capture_infer(_c,*x,**kw);t=time.perf_counter();old=legacy.predict(item["image_path"]);oldms=(time.perf_counter()-t)*1000;raw=cap[-1]
                row.update(result_fields(old,raw));row["legacy_service_ms"]=oldms;row["decision_ms"]=raw["_eval_ms"];row["exact_map"]=save_map(out,"exact_knn_256",ix,np.asarray(raw["anomaly_map"],dtype=np.float32) if raw.get("anomaly_map") is not None else None);legacy._bank_cache.clear()
                cap2=[];enabled.inference_fn=lambda *x,_c=cap2,**kw:capture_infer(_c,*x,**kw);t=time.perf_counter();new=enabled.predict(item["image_path"]);row["enabled_service_ms"]=(time.perf_counter()-t)*1000;raw2=cap2[-1];row["preservation"]=compare(raw,raw2)
                loc=new.get("localization",{});row.update({"localization_method":loc.get("method"),"localization_status":loc.get("status","not_run"),"localization_duration_ms":loc.get("duration_ms"),"pixel_threshold":loc.get("pixel_threshold"),"localization_error_type":loc.get("error_type")})
                prod=np.asarray(loc["anomaly_map"],dtype=np.float32) if loc.get("anomaly_map") is not None else None;row["production_map"]=save_map(out,"production_patchcore_320",ix,prod)
                if prod is not None and row["routed_category"]==item["category"]:
                    row["standalone_map"]=row["production_map"];row["standalone_status"]="success_reused_same_category_production_map"
                else:
                    oracle=localizer.localize(item["image_path"],item["category"],legacy._encoder);row["standalone_status"]=oracle.status;row["standalone_duration_ms"]=oracle.duration_ms;row["standalone_map"]=save_map(out,"standalone_oracle_320",ix,oracle.anomaly_map)
                row["status"]="completed";enabled._bank_cache.clear()
            except Exception as e:
                row.update({"status":"error","error_type":type(e).__name__,"error":str(e)[:250],"traceback":"".join(__import__("traceback").format_exc(limit=2)),"routing_outcome":"error","localization_status":"not_run","exact_map":None,"standalone_map":None,"production_map":None})
            f.write(json.dumps(row,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno());rows.append(row)
            save_json(out/"progress.json",{"completed":len(rows),"expected":len(items),"state":"in_progress","last_relative_path":item["relative_path"],"rss_bytes":proc.memory_info().rss})
            if len(rows)%25==0:print(f"{len(rows)}/{len(items)} RSS={proc.memory_info().rss}",flush=True)
    finally:f.close()
    csv_write(out/"classification_predictions.csv",[{k:v for k,v in r.items() if not k.startswith("_")} for r in rows])
    csv_write(out/"defect_predictions.csv",[{k:r.get(k) for k in ("relative_path","category","defect_type","is_defect","top1_category","confidence","routing_outcome","routed_category","rejection_reason","decision","exact_score","exact_threshold","score_margin","decision_ms","status")} for r in rows])
    csv_write(out/"localization_predictions.csv",[{k:r.get(k) for k in ("relative_path","category","defect_type","is_defect","top1_category","routed_category","decision","localization_eligible","localization_method","localization_status","pixel_threshold","localization_duration_ms","standalone_status","standalone_duration_ms","exact_map","standalone_map","production_map")} for r in rows])
    completed=[r for r in rows if r["status"]=="completed"]
    pres=[r["preservation"] for r in rows if r.get("preservation")];different=[p for p in pres if not p["same"]]
    preserve={"compared_records":len(pres),"matching_records":len(pres)-len(different),"decision_or_route_differences":len(different),"tolerance_violations":sum(p["score_tolerance_violation"] for p in pres),"max_exact_score_abs_difference":max([p["score_difference"] or 0 for p in pres],default=0),"rtol":RTOL,"atol":ATOL,"same_shared_encoder_object":legacy._encoder is enabled._encoder,"enabled_path_success_count":sum(r.get("localization_status")=="success" for r in rows)}
    save_json(out/"decision_preservation_report.json",preserve)
    localizer.close();legacy._bank_cache.clear();enabled._bank_cache.clear();del localizer,legacy,enabled;gc.collect()
    available_after_inference=psutil.virtual_memory().available
    csummary=class_metrics(completed,cats,out);dsummary=defect_metrics(rows,cats,out);lsummary=local_metrics(rows,cats,out,thresholds);qualitative(rows,out)
    save_json(out/"evaluation_summary.json",{"protocol":config["protocol"],"inventory_sha256":invsha,"classification":csummary,"exact_knn_defect":dsummary,"localization":lsummary,"decision_preservation":preserve,"runtime":{"legacy_initialization_seconds":init0,"enabled_initialization_seconds":init1,"rss_at_start_bytes":rss0,"rss_after_inference_bytes":proc.memory_info().rss,"available_ram_after_model_release_bytes":available_after_inference,"python":platform.python_version(),"torch":torch.__version__,"device":a.device,"torch_threads":torch.get_num_threads(),"enabled_service_throughput_images_per_second":len(rows)/max(1e-9,sum(float(r.get("enabled_service_ms",0)) for r in rows)/1000)},"completion":{"records":len(rows),"expected":len(items),"errors":sum(r.get("status")=="error" for r in rows)}})
    save_json(out/"progress.json",{"completed":len(rows),"expected":len(items),"state":"inference_and_aggregation_complete"})
    return 0 if len(rows)==len(items) and not different and not any(r.get("status")=="error" for r in rows) else 2


def main()->int:
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--dataset-root",type=Path,required=True);p.add_argument("--processed-dataset-root",type=Path,required=True);p.add_argument("--inventory-baseline-dir",type=Path,required=True);p.add_argument("--exact-artifact-root",type=Path,required=True);p.add_argument("--patchcore-artifact-root",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--device",default="cpu");p.add_argument("--resume",action="store_true",help="resume requires exact matching run_identity.json")
    return evaluate(p.parse_args())

if __name__=="__main__":raise SystemExit(main())
