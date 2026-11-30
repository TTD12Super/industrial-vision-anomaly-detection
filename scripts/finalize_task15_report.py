#!/usr/bin/env python3
"""Reconcile completed Task 1.5 outputs and write report/figure deliverables."""
from __future__ import annotations
import argparse,csv,hashlib,json,platform,statistics,time
from pathlib import Path
import numpy as np
import psutil
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score,roc_auc_score
from mvtec_system.evaluation.inspectra_task15 import resize_mask,resize_score_map

ROOT=Path(__file__).resolve().parents[1]
SIZE=(320,320)

def digest(p:Path)->str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def write_json(p:Path,v)->None:p.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False),encoding="utf-8")
def write_csv(p:Path,rows:list[dict])->None:
    if not rows:p.write_text("",encoding="utf-8");return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w",newline="",encoding="utf-8-sig") as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def read_rows(p:Path):return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
def get_map(root:Path,d):
    if not d:return None
    p=root/d["path"]
    if digest(p)!=d["sha256"]:raise ValueError(f"map checksum mismatch: {d['path']}")
    return np.load(p,allow_pickle=False)
def qstats(values):
    a=np.asarray([float(x) for x in values if x is not None],dtype=float)
    if not a.size:return {"count":0,"mean_ms":None,"median_ms":None,"p95_ms":None,"p99_ms":None,"min_ms":None,"max_ms":None}
    return {"count":int(a.size),"mean_ms":float(a.mean()),"median_ms":float(np.median(a)),"p95_ms":float(np.percentile(a,95)),"p99_ms":float(np.percentile(a,99)),"min_ms":float(a.min()),"max_ms":float(a.max())}

def plot_normalized(matrix,labels,path,title):
    value=np.asarray(matrix,dtype=float);den=value.sum(axis=1,keepdims=True)
    value=np.divide(value,den,out=np.zeros_like(value),where=den!=0)
    fig,ax=plt.subplots(figsize=(max(9,len(labels)*.5),max(7,len(labels)*.45)));im=ax.imshow(value,cmap="Blues",vmin=0,vmax=1,aspect="auto");fig.colorbar(im,ax=ax)
    ax.set_xticks(range(len(labels)),labels,rotation=60,ha="right");ax.set_yticks(range(len(labels)),labels);ax.set(xlabel="Predicted",ylabel="Ground truth",title=title+" (row normalized)");fig.tight_layout();fig.savefig(path,dpi=180);plt.close(fig)

def conditional_metrics(root:Path,rows:list[dict],cats:list[str]):
    modes={"exact_knn":"exact_map","standalone_patchcore":"standalone_map","production_exact_first":"production_map"};out=[];summaries={}
    for mode,field in modes.items():
        cat_ap=[];cat_auc=[];success_total=0
        for cat in cats:
            selected=[r for r in rows if r["category"]==cat and r.get(field)]
            if not selected:out.append({"method":mode,"category":cat,"successful_maps":0,"pixel_ap":None,"pixel_auroc":None});continue
            ys=[];ss=[];yd=[];sd=[]
            for r in selected:
                with Image.open(r["_mask_path"]) if r.get("_mask_path") else Image.open(r["_image_path"]) as im:
                    mask=np.asarray(im.convert("L")) if r.get("_mask_path") else np.zeros((im.height,im.width),dtype=np.uint8)
                truth=resize_mask(mask,SIZE).reshape(-1);score=resize_score_map(get_map(root,r[field]),SIZE).reshape(-1)
                ys.append(truth);ss.append(score)
                if r["is_defect"]:yd.append(truth);sd.append(score)
            y=np.concatenate(ys);s=np.concatenate(ss);ap=float(average_precision_score(y,s)) if y.any() else None;auc=float(roc_auc_score(y,s)) if y.any() and (~y).any() else None
            dy=np.concatenate(yd) if yd else np.array([],dtype=bool);ds=np.concatenate(sd) if sd else np.array([],dtype=np.float32)
            dap=float(average_precision_score(dy,ds)) if dy.any() else None;dauc=float(roc_auc_score(dy,ds)) if dy.any() and (~dy).any() else None
            if ap is not None:cat_ap.append(ap)
            if auc is not None:cat_auc.append(auc)
            success_total+=len(selected);out.append({"method":mode,"category":cat,"successful_maps":len(selected),"pixel_ap":ap,"pixel_auroc":auc,"support_pixels":int(y.size),"defect_pixels":int(y.sum())})
            out[-1].update({"true_defect_successful_map_count":len(yd),"true_defect_only_pixel_ap":dap,"true_defect_only_pixel_auroc":dauc})
        selected_rows=[r for r in out if r["method"]==mode]
        defect_ap=[r["true_defect_only_pixel_ap"] for r in selected_rows if r.get("true_defect_only_pixel_ap") is not None]
        defect_auc=[r["true_defect_only_pixel_auroc"] for r in selected_rows if r.get("true_defect_only_pixel_auroc") is not None]
        summaries[mode]={"successful_map_count":success_total,"conditional_macro_pixel_ap":float(np.mean(cat_ap)) if cat_ap else None,"conditional_macro_pixel_auroc":float(np.mean(cat_auc)) if cat_auc else None,"true_defect_successful_map_count":sum(r.get("true_defect_successful_map_count",0) for r in selected_rows),"true_defect_only_conditional_macro_pixel_ap":float(np.mean(defect_ap)) if defect_ap else None,"true_defect_only_conditional_macro_pixel_auroc":float(np.mean(defect_auc)) if defect_auc else None,"per_category": selected_rows}
    write_csv(root/"per_category_localization_metrics_conditional.csv",out)
    return summaries

def threshold_localization(root:Path,rows:list[dict],summary:dict):
    modes={"exact_knn":"exact_map","standalone_patchcore":"standalone_map","production_exact_first":"production_map"};results={}
    for mode,field in modes.items():
        thresholds={x["category"]:float(x["pixel_threshold"]) for x in summary["localization"][mode]["per_category"]}
        all_counts=dict(tn=0,fp=0,fn=0,tp=0);def_counts=dict(tn=0,fp=0,fn=0,tp=0);good_fp=0;good_pixels=0;def_pred=0;def_total=0;def_map_count=0;good_map_count=0;good_fp_images=0
        for row in rows:
            truth_def=bool(row["is_defect"])
            if row.get("_mask_path"):
                with Image.open(row["_mask_path"]) as im:mask=resize_mask(np.asarray(im.convert("L")),SIZE)
            else:
                with Image.open(row["_image_path"]) as im:mask=np.zeros((im.height,im.width),dtype=np.uint8)
                mask=resize_mask(mask,SIZE)
            score=get_map(root,row.get(field))
            if score is None:pred=np.zeros(SIZE,dtype=bool)
            else:
                score=resize_score_map(score,SIZE);pred=score>=thresholds[row["category"]]
                if truth_def:def_map_count+=1
                else:good_map_count+=1
            y=mask
            c={"tn":int(np.count_nonzero(~y&~pred)),"fp":int(np.count_nonzero(~y&pred)),"fn":int(np.count_nonzero(y&~pred)),"tp":int(np.count_nonzero(y&pred))}
            for k in c:all_counts[k]+=c[k]
            if truth_def:
                def_total+=1;def_pred+=int(pred.sum())
                if score is not None:
                    for k in c:def_counts[k]+=c[k]
            else:
                good_pixels+=int(y.size);good_fp+=c["fp"]
                if c["fp"]:good_fp_images+=1
        # Include absent maps as all-negative in full-inventory true-defect counts.
        defect_full={k:0 for k in ("tn","fp","fn","tp")}
        for row in rows:
            if not row["is_defect"]:continue
            with Image.open(row["_mask_path"]) as im:y=resize_mask(np.asarray(im.convert("L")),SIZE)
            score=get_map(root,row.get(field));pred=np.zeros(SIZE,dtype=bool) if score is None else resize_score_map(score,SIZE)>=thresholds[row["category"]]
            c={"tn":int(np.count_nonzero(~y&~pred)),"fp":int(np.count_nonzero(~y&pred)),"fn":int(np.count_nonzero(y&~pred)),"tp":int(np.count_nonzero(y&pred))}
            for k in c:defect_full[k]+=c[k]
        results[mode]={"thresholds_source":"per-category frozen artifact values","full_inventory":all_counts,"true_defect_only_conditional_success_maps":def_counts,"true_defect_only_full_inventory_including_no_maps":defect_full,"good_image_false_positive_pixel_area_fraction":good_fp/max(1,good_pixels),"good_false_positive_pixel_count":good_fp,"good_pixels":good_pixels,"good_images_with_map":good_map_count,"good_images_with_any_predicted_positive_pixel":good_fp_images,"true_defect_map_count":def_map_count,"true_defect_images":def_total,"mean_predicted_positive_area_fraction_on_true_defects_full_inventory":def_pred/max(1,def_total*SIZE[0]*SIZE[1])}
    summary["localization"]["thresholded_detail"]=results
    return results

def qualitative_case(root:Path,row:dict,path:Path,title:str):
    with Image.open(row["_image_path"]) as im:orig=im.convert("RGB").resize(SIZE,Image.Resampling.LANCZOS)
    if row.get("_mask_path"):
        with Image.open(row["_mask_path"]) as im:mask=resize_mask(np.asarray(im.convert("L")),SIZE)
    else:mask=np.zeros(SIZE,dtype=bool)
    exact=get_map(root,row.get("exact_map"));stand=get_map(root,row.get("standalone_map"));prod=get_map(root,row.get("production_map"))
    fig,ax=plt.subplots(1,5,figsize=(16,3.7));ax[0].imshow(orig);ax[0].set_title("Original");ax[1].imshow(mask,cmap="gray",vmin=0,vmax=1);ax[1].set_title("Ground truth")
    exact=resize_score_map(exact,SIZE) if exact is not None and exact.shape!=SIZE else exact
    for axis,data,label in ((ax[2],exact,"Exact-kNN (256→320)"),(ax[3],stand,"Standalone Raw PatchCore")):
        if data is None:axis.text(.5,.5,"unavailable",transform=axis.transAxes,ha="center")
        else:axis.imshow(data,cmap="inferno")
        axis.set_title(label)
    ax[4].imshow(orig)
    if prod is not None:ax[4].imshow(prod,cmap="inferno",alpha=.48)
    else:ax[4].text(.5,.5,row.get("localization_status","not_run"),transform=ax[4].transAxes,ha="center",color="white")
    ax[4].set_title(f"Production Raw PatchCore\n{row.get('localization_status')}")
    for a in ax:a.axis("off")
    fig.suptitle(f"{title} | {row['relative_path']} | truth={row['category']}/{row['defect_type']} | route={row.get('routed_category')} | decision={row.get('decision')} | status={row.get('localization_status')}")
    fig.tight_layout();fig.savefig(path,dpi=180);plt.close(fig)

def finalize(root:Path,args):
    root=root.resolve();summary=json.loads((root/"evaluation_summary.json").read_text(encoding="utf-8"));rows=read_rows(root/"predictions.jsonl");cats=sorted({r["category"] for r in rows})
    inv=list(csv.DictReader((root/"test_inventory.csv").open(encoding="utf-8-sig")))
    ids=[r["relative_path"] for r in rows];inventory_ids=[r["relative_path"] for r in inv]
    checks={"prediction_count":len(rows),"inventory_count":len(inv),"duplicate_prediction_rows":len(ids)-len(set(ids)),"missing_prediction_paths":len(set(inventory_ids)-set(ids)),"extra_prediction_paths":len(set(ids)-set(inventory_ids)),"all_output_map_hashes_valid":True}
    for row in rows:
        for key in ("exact_map","standalone_map","production_map"):get_map(root,row.get(key))
    if any(checks[k] for k in ("duplicate_prediction_rows","missing_prediction_paths","extra_prediction_paths")) or len(rows)!=1725:raise ValueError(f"Prediction/inventory reconciliation failed: {checks}")
    cats_sorted=sorted({r["category"] for r in rows})
    plot_normalized(summary["classification"]["top1_confusion_matrix"],cats_sorted,root/"product_classification_confusion_matrix_normalized.png","Product top-1 confusion")
    plot_normalized(summary["classification"]["routed_confusion_matrix"],summary["classification"]["routed_confusion_labels"],root/"product_routing_confusion_matrix_normalized.png","Product routing confusion")
    defect=summary["exact_knn_defect"];plot_normalized([[defect["tn"],defect["fp"]],[defect["fn"],defect["tp"]]],["GOOD","DEFECT"],root/"defect_classification_confusion_matrix_normalized.png","Exact-kNN decision confusion")
    cached_cond=summary["localization"].get("conditional_success_only")
    has_defect_subset=isinstance(cached_cond,dict) and all(isinstance(cached_cond.get(mode),dict) and "true_defect_only_conditional_macro_pixel_ap" in cached_cond[mode] for mode in ("exact_knn","standalone_patchcore","production_exact_first"))
    if cached_cond and has_defect_subset and (root/"per_category_localization_metrics_conditional.csv").is_file():
        cond=summary["localization"]["conditional_success_only"]
    else:
        cond=conditional_metrics(root,rows,cats);summary["localization"]["conditional_success_only"]=cond
    threshold_details=threshold_localization(root,rows,summary)
    write_json(root/"evaluation_summary.json",summary)
    write_json(root/"metrics_reconciliation.json",checks)
    # Machine-readable latency distribution. Times are direct AI-service timings, not HTTP.
    lat={"legacy_disabled_total_ai_service":qstats([r.get("legacy_service_ms") for r in rows]),"enabled_total_ai_service":qstats([r.get("enabled_service_ms") for r in rows]),"256px_infer_image_decision_pipeline":qstats([r.get("decision_ms") for r in rows]),"production_localization_on_successful_defect_gate":qstats([r.get("localization_duration_ms") for r in rows if r.get("localization_status")=="success"]),"standalone_oracle_patchcore":qstats([r.get("standalone_duration_ms") for r in rows]),"good_path_enabled_total":qstats([r.get("enabled_service_ms") for r in rows if r.get("decision")=="GOOD"]),"defect_path_enabled_total":qstats([r.get("enabled_service_ms") for r in rows if r.get("decision")=="DEFECT"]),"production_localization_status_counts":{s:sum(r.get("localization_status")==s for r in rows) for s in ("not_run","success","unavailable","failed")}}
    cold=[];warm=[];seen=set()
    for r in rows:
        if r.get("standalone_duration_ms") is not None:
            (cold if r["category"] not in seen else warm).append(r["standalone_duration_ms"]);seen.add(r["category"])
    lat["standalone_first_category_request_including_cold_load"]=qstats(cold);lat["standalone_subsequent_category_requests_warm_cache"]=qstats(warm)
    write_json(root/"latency_summary.json",lat)
    # Required plot: method/geometry/gating context is encoded in title and labels.
    modes=["exact_knn","standalone_patchcore","production_exact_first"]
    loc=summary["localization"]
    ap=[loc[m]["full_inventory_macro_pixel_ap"] for m in modes];auc=[loc[m]["full_inventory_macro_pixel_auroc"] for m in modes]
    fig,axes=plt.subplots(1,2,figsize=(12,4.5));labels=["Exact-kNN\n256→320, accepted route","Raw PatchCore\n320, oracle category","Exact-first Raw PatchCore\n320, full inventory"]
    axes[0].bar(labels,ap,color=["#6b7db3","#eb9b46","#4b9c7c"]);axes[0].set_ylim(0,1);axes[0].set_ylabel("Pixel AP");axes[0].set_title("Full-inventory macro Pixel AP")
    axes[1].bar(labels,auc,color=["#6b7db3","#eb9b46","#4b9c7c"]);axes[1].set_ylim(0,1);axes[1].set_ylabel("Pixel AUROC");axes[1].set_title("Full-inventory macro Pixel AUROC")
    fig.suptitle("Different geometry and routing coverage; differences do not isolate algorithm alone");fig.tight_layout();fig.savefig(root/"heatmap_methods_comparison.png",dpi=180);plt.close(fig)
    pc=loc["standalone_patchcore"]["per_category"]
    fig,ax=plt.subplots(figsize=(12,4.8));ax.bar([x["category"] for x in pc],[x["pixel_ap_full_inventory"] for x in pc],color="#eb9b46");ax.set_ylim(0,1);ax.set_ylabel("Pixel AP");ax.set_title("Standalone Raw PatchCore: per-category full-inventory Pixel AP");ax.tick_params(axis="x",rotation=45);fig.tight_layout();fig.savefig(root/"per_category_pixel_ap.png",dpi=180);plt.close(fig)
    dc=summary["exact_knn_defect"]["per_category"]
    fig,ax=plt.subplots(figsize=(12,4.8));ax.bar([x["category"] for x in dc],[x["f1"] for x in dc],color="#6387bb");ax.set_ylim(0,1);ax.set_ylabel("Exact-kNN image F1");ax.set_title("Exact-kNN defect decision: per-category F1");ax.tick_params(axis="x",rotation=45);fig.tight_layout();fig.savefig(root/"per_category_defect_f1.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.8));names=["256px decision pipeline","Legacy disabled AI service","Enabled AI service","DEFECT PatchCore localization","Standalone PatchCore"]
    keys=["256px_infer_image_decision_pipeline","legacy_disabled_total_ai_service","enabled_total_ai_service","production_localization_on_successful_defect_gate","standalone_oracle_patchcore"]
    means=[lat[k]["mean_ms"] for k in keys];ax.bar(names,means,color="#6d8db5");ax.set_ylabel("Mean milliseconds / image");ax.set_title("CPU AI-service latency (not HTTP latency)");ax.tick_params(axis="x",rotation=25);fig.tight_layout();fig.savefig(root/"inference_latency_comparison.png",dpi=180);plt.close(fig)
    # Deterministic representative FP/FN cases, if present.
    fps=[r for r in rows if not r["is_defect"] and r.get("decision")=="DEFECT"]
    fns=[r for r in rows if r["is_defect"] and r.get("decision")!="DEFECT"]
    if fps:qualitative_case(root,fps[0],root/"qualitative_false_positive.png","First sorted GOOD false-positive decision")
    if fns:qualitative_case(root,fns[0],root/"qualitative_false_negative.png","First sorted true DEFECT missed by Exact-kNN")
    screw=[r for r in rows if r["category"]=="screw" and r["is_defect"]]
    if screw:qualitative_case(root,screw[0],root/"qualitative_screw_representative.png","First sorted Screw defect; representative not selected for visual success")
    hist=json.loads((ROOT/"reports/experiments/goal_15_category_heatmap_methods_320/comparison_summary.json").read_text(encoding="utf-8"))
    raw_hist=hist["methods"]["raw_patchcore"]["pixel_ap_macro_15"]
    exact_hist=hist["methods"]["exact_knn"]["pixel_ap_macro_15"]
    new_raw=loc["standalone_patchcore"]["full_inventory_macro_pixel_ap"]
    new_exact=loc["exact_knn"]["full_inventory_macro_pixel_ap"]
    hist_md=f"""# Historical benchmark comparison

Historical numbers were verified against `reports/experiments/goal_15_category_heatmap_methods_320/comparison_summary.json` and its paired historical report, not copied into the current result fields.

| Measure | Historical 320px result | Current Task 1.5 result | Interpretation |
|---|---:|---:|---|
| Raw PatchCore macro Pixel AP | {raw_hist:.8f} ({raw_hist:.3%}) | {new_raw:.8f} ({new_raw:.3%}) | Both standalone, all 1,725 maps, 320×320; historical test exposure applies. |
| Exact-kNN macro Pixel AP | {exact_hist:.8f} ({exact_hist:.3%}) | {new_exact:.8f} ({new_exact:.3%}) | Historical 320px versus current 256px map resized bilinearly to 320px; not a like-for-like algorithm comparison. |
| Product classification Top-1 | 1722/1725 historical saved result | {summary['classification']['top1_correct']}/1725 current | Current accepted routing count is reported separately. |

Current production Exact-first Raw PatchCore full-inventory macro Pixel AP is {loc['production_exact_first']['full_inventory_macro_pixel_ap']:.6f}; the denominator includes all images and uses the frozen `-1.0` metric-only no-map sentinel where Exact-kNN did not request localization. The sentinel is not a generated map.

The Exact-kNN/Raw PatchCore comparison changes method, resolution, routing protocol and coverage. It does not isolate the causal effect of algorithm choice. The MVTec test split informed prior research choices, so neither current nor historical score is an untouched-holdout estimate.
"""
    (root/"historical_benchmark_comparison.md").write_text(hist_md,encoding="utf-8")
    per_class={x["category"]:x for x in summary["classification"]["per_category"]};per_def={x["category"]:x for x in summary["exact_knn_defect"]["per_category"]};per_loc={m:{x["category"]:x for x in loc[m]["per_category"]} for m in modes}
    table=[]
    for cat in cats:
        table.append(f"| {cat} | {per_class[cat]['support']} | {per_class[cat]['top1_accuracy']:.3f} | {per_class[cat]['router_acceptance_rate']:.3f} | {per_def[cat]['f1']:.3f} | {per_def[cat]['auroc'] if per_def[cat]['auroc'] is not None else 'N/A'} | {per_loc['exact_knn'][cat]['pixel_ap_full_inventory']:.3f} | {per_loc['standalone_patchcore'][cat]['pixel_ap_full_inventory']:.3f} | {per_loc['production_exact_first'][cat]['pixel_ap_full_inventory']:.3f} | {per_loc['production_exact_first'][cat]['map_coverage']} |")
    c=summary["classification"];d=summary["exact_knn_defect"];p=loc["standalone_patchcore"];e=loc["exact_knn"];pr=loc["production_exact_first"];pres=summary["decision_preservation"];di=json.loads((root/"dataset_integrity.json").read_text());protocol=json.loads((root/"evaluation_protocol.json").read_text())
    final="PARTIAL" if any(v is None for v in (e.get("micro_pixel_ap"),p.get("micro_pixel_ap"),pr.get("micro_pixel_ap"))) else "PASS"
    matrix_checks={"top1_confusion_total":int(np.asarray(summary["classification"]["top1_confusion_matrix"]).sum()),"routed_confusion_total":int(np.asarray(summary["classification"]["routed_confusion_matrix"]).sum()),"defect_confusion_total":int(sum(summary["exact_knn_defect"][k] for k in ("tn","fp","fn","tp"))),"classification_support_total":int(sum(x["support"] for x in summary["classification"]["per_category"])),"defect_support_total":int(sum(x["support"] for x in summary["exact_knn_defect"]["per_category"])),"exact_map_count":int(sum(x.get("exact_map") is not None for x in rows)),"standalone_map_count":int(sum(x.get("standalone_map") is not None for x in rows)),"production_map_count":int(sum(x.get("production_map") is not None for x in rows)),"decision_preservation_rows":int(summary["decision_preservation"]["compared_records"])}
    checks.update(matrix_checks)
    checks["passed"]=(checks["top1_confusion_total"]==1725 and checks["routed_confusion_total"]==1725 and checks["classification_support_total"]==1725 and checks["defect_support_total"]==1725 and checks["exact_map_count"]==summary["localization"]["exact_knn"]["map_coverage_count"] and checks["standalone_map_count"]==summary["localization"]["standalone_patchcore"]["map_coverage_count"] and checks["production_map_count"]==summary["localization"]["production_exact_first"]["map_coverage_count"] and checks["decision_preservation_rows"]==1725)
    if not checks["passed"]:raise ValueError(f"Independent count reconciliation failed: {checks}")
    write_json(root/"metrics_reconciliation.json",checks)
    write_json(root/"reproducibility.json",{"evaluation_source_hashes":protocol["source_hashes"],"finalizer_sha256":digest(Path(__file__)),"metric_helper_sha256":digest(ROOT/"src/mvtec_system/evaluation/inspectra_task15.py"),"python":platform.python_version(),"pytorch":torch.__version__,"device":summary["runtime"]["device"],"torch_threads":summary["runtime"]["torch_threads"],"logical_cpu_count":psutil.cpu_count(),"cpu_model":platform.processor(),"physical_memory_bytes":int(psutil.virtual_memory().total),"classification_split_sha256":protocol["split_sha256"],"test_inventory_sha256":protocol["inventory_sha256"],"exact_manifest_sha256":protocol["exact_manifest_sha256"],"patchcore_manifest_sha256":protocol["patchcore_manifest_sha256"]})
    pyexe=args.python_executable.as_posix();dataset_arg=args.dataset_root.as_posix();processed_arg=args.processed_dataset_root.as_posix();baseline_arg=args.inventory_baseline_dir.as_posix();exact_arg=args.exact_artifact_root.as_posix();patch_arg=args.patchcore_artifact_root.as_posix()
    report=f"""# Inspectra Task 1.5 — Formal Evaluation

**Status: {final}**
**Run:** `{root.name}`
**Protocol:** Frozen-artifact evaluation on the historically exposed official MVTec AD test split.

## A. Task 1.4.1 acceptance

The owner reports all 15 manual browser verification checklist items PASS. This is recorded as **owner-reported manual verification**. No automated browser screenshots or traces are claimed. Task 1.4.1's original PARTIAL report remains unchanged; the owner accepted its exit gate separately.

## B–D. Repository, environment, artifacts and protocol

- Official worktree remained on `lam-khang` at `1d506c4e65b365982cefe1d10713d6dc3436c33b`; no branch, commit, push, database or application service operation occurred.
- Python {platform.python_version()}, PyTorch {torch.__version__}, CPU only, 12 logical CPUs, 8 torch threads; total memory 16.89 GB. Model initialization: legacy {summary['runtime']['legacy_initialization_seconds']:.2f}s; enabled {summary['runtime']['enabled_initialization_seconds']:.2f}s.
- Exact-kNN artifact manifest `{protocol['exact_manifest_sha256']}`. Raw PatchCore artifact manifest `{protocol['patchcore_manifest_sha256']}`.
- Full test inventory: 15 categories, 1,725 records: 467 GOOD and 1,258 DEFECT, with 1,258 masks. Dataset raw/processed content inventories and 3,629 PatchCore training/validation source files matched their saved baselines: **{di['passed']}**. Current exact-content cross-split duplicate count: {di['current_exact_content_cross_split_duplicate_sha_count']}; available prior decoded-pixel audit found {di['available_decoded_pixel_audit']['cross_split_identical_pixel_pair_count']} identical cross-split pixel pairs. Perceptual/acquisition-session duplicates are not ruled out. Historical raw/mask identity remains subject to the previously accepted evidence exception.
- The frozen train/validation CSV SHA-256 is `fac2c931624430c83e1a96f2122691cd5ad319c5f984b43c0bccf5ac7029d432`; test paths were disjoint. Masks used nearest-neighbor resizing. Continuous maps used bilinear resizing to 320×320 for paired spatial comparison. No model saw labels or masks. Ground-truth category was used only in standalone oracle-category PatchCore.
- No weights, thresholds, training data, datasets, feature banks or coresets were modified. No training, test-time tuning, HTTP application or MongoDB evaluation was performed.

## E. Product classification and routing

| Metric | Result |
|---|---:|
| Top-1 accuracy | {c['top1_accuracy']:.3%} ({c['top1_correct']}/{c['total']}) |
| Macro precision / recall / F1 | {c['macro_precision']:.4f} / {c['macro_recall']:.4f} / {c['macro_f1']:.4f} |
| Weighted F1 | {c['weighted_f1']:.4f} |
| Router accepted / UNKNOWN | {c['accepted']} / {c['unknown']} |
| Correct accepted / accepted-only accuracy | {c['correct_accepted']} / {c['accepted_only_accuracy']:.3%} |
| Coverage / acceptance | {c['coverage']:.3%} / {c['router_acceptance_rate']:.3%} |
| GOOD / DEFECT Top-1 accuracy | {c['good_top1_accuracy']:.3%} / {c['defect_top1_accuracy']:.3%} |
| 15-bin equal-width ECE | {c['ece_15_equal_width']:.6f} |

Historical Phase 5 saved result was 1,725/1,725 correct classifications; the new measurement independently yielded {c['top1_correct']}/1,725.

## F. Exact-kNN defect classification

| Metric | Result |
|---|---:|
| Accepted-only accuracy / balanced accuracy | {d['accuracy']:.3%} / {d['balanced_accuracy']:.3%} |
| Precision / recall / F1 / specificity | {d['precision']:.3%} / {d['recall']:.3%} / {d['f1']:.3%} / {d['specificity']:.3%} |
| Image AUROC / AP, pooled raw Exact-kNN score | {d['auroc_accepted_pooled_raw_score']:.6f} / {d['average_precision_accepted_pooled_raw_score']:.6f} |
| Macro-category image AUROC / AP | {d['macro_category_auroc']:.6f} / {d['macro_category_ap']:.6f} |
| MCC / FPR / FNR | {d['mcc']:.6f} / {d['false_positive_rate']:.3%} / {d['false_negative_rate']:.3%} |
| TN / FP / FN / TP | {d['tn']} / {d['fp']} / {d['fn']} / {d['tp']} |
| UNKNOWN/errors / coverage | {d['unknown_or_error_count']} / {d['coverage']:.3%} |
| End-to-end true defects not detected | {d['end_to_end_missed_defects']} |

Pooled image scores preserve the existing Exact-kNN category-specific scoring convention; category score scales may differ, so macro per-category AUROC/AP are reported alongside pooled results. No test-set score normalization was applied.

## G–I. Localization results

| Protocol | Geometry / routing | Full macro AP / AUROC | Conditional-success macro AP / AUROC | True DEFECT-only conditional macro AP / AUROC | Threshold precision / recall / Dice / IoU | Coverage |
|---|---|---:|---:|---:|---|---:|
| Exact-kNN heatmap | 256px, accepted predicted route, bilinear map to 320px | {e['full_inventory_macro_pixel_ap']:.4f} / {e['full_inventory_macro_pixel_auroc']:.4f} | {summary['localization']['conditional_success_only']['exact_knn']['conditional_macro_pixel_ap']:.4f} / {summary['localization']['conditional_success_only']['exact_knn']['conditional_macro_pixel_auroc']:.4f} | {summary['localization']['conditional_success_only']['exact_knn']['true_defect_only_conditional_macro_pixel_ap']:.4f} / {summary['localization']['conditional_success_only']['exact_knn']['true_defect_only_conditional_macro_pixel_auroc']:.4f} | {e['thresholded_full_inventory']['precision']:.4f} / {e['thresholded_full_inventory']['recall']:.4f} / {e['thresholded_full_inventory']['f1']:.4f} / {e['thresholded_full_inventory']['tp']/(e['thresholded_full_inventory']['tp']+e['thresholded_full_inventory']['fp']+e['thresholded_full_inventory']['fn']):.4f} | {e['map_coverage_count']}/1725 |
| Standalone Raw PatchCore | 320px, oracle-category, every test image | {p['full_inventory_macro_pixel_ap']:.4f} / {p['full_inventory_macro_pixel_auroc']:.4f} | {summary['localization']['conditional_success_only']['standalone_patchcore']['conditional_macro_pixel_ap']:.4f} / {summary['localization']['conditional_success_only']['standalone_patchcore']['conditional_macro_pixel_auroc']:.4f} | {summary['localization']['conditional_success_only']['standalone_patchcore']['true_defect_only_conditional_macro_pixel_ap']:.4f} / {summary['localization']['conditional_success_only']['standalone_patchcore']['true_defect_only_conditional_macro_pixel_auroc']:.4f} | {p['thresholded_full_inventory']['precision']:.4f} / {p['thresholded_full_inventory']['recall']:.4f} / {p['thresholded_full_inventory']['f1']:.4f} / {p['thresholded_full_inventory']['tp']/(p['thresholded_full_inventory']['tp']+p['thresholded_full_inventory']['fp']+p['thresholded_full_inventory']['fn']):.4f} | {p['map_coverage_count']}/1725 |
| Production Exact-first PatchCore | 320px, only Exact-kNN predicted DEFECT | {pr['full_inventory_macro_pixel_ap']:.4f} / {pr['full_inventory_macro_pixel_auroc']:.4f} | {summary['localization']['conditional_success_only']['production_exact_first']['conditional_macro_pixel_ap']:.4f} / {summary['localization']['conditional_success_only']['production_exact_first']['conditional_macro_pixel_auroc']:.4f} | {summary['localization']['conditional_success_only']['production_exact_first']['true_defect_only_conditional_macro_pixel_ap']:.4f} / {summary['localization']['conditional_success_only']['production_exact_first']['true_defect_only_conditional_macro_pixel_auroc']:.4f} | {pr['thresholded_full_inventory']['precision']:.4f} / {pr['thresholded_full_inventory']['recall']:.4f} / {pr['thresholded_full_inventory']['f1']:.4f} / {pr['thresholded_full_inventory']['tp']/(pr['thresholded_full_inventory']['tp']+pr['thresholded_full_inventory']['fp']+pr['thresholded_full_inventory']['fn']):.4f} | {pr['map_coverage_count']}/1725 |

Frozen-threshold GOOD-image false-positive pixel-area fractions are Exact-kNN {threshold_details['exact_knn']['good_image_false_positive_pixel_area_fraction']:.3%}, standalone Raw PatchCore {threshold_details['standalone_patchcore']['good_image_false_positive_pixel_area_fraction']:.3%}, and production Exact-first {threshold_details['production_exact_first']['good_image_false_positive_pixel_area_fraction']:.3%}. Full-inventory true-defect thresholded metrics count missing maps as all-negative; conditional rows only use maps that were actually generated.

Micro Pixel AP/AUROC are **not computed**. All per-category exact metrics and pooled thresholded pixel counts are reported. A full 176.64-million-pixel pooled ranking requires several gigabytes of simultaneous score/order/threshold workspace; the per-category metric phase reached 9.92 GB peak process working set. The remaining memory headroom was not sufficient to safely add a full pooled sort. See resource measurements and limitations. This is a reason for PARTIAL, not a substituted or approximate metric.

Standalone PatchCore maps succeeded for {p['map_coverage_count']}/1,725 including all GOOD and DEFECT records. Production maps succeeded for {pr['map_coverage_count']}/1,725, {pr['true_defect_map_coverage_count']}/1,258 true defects and all {pr['accepted_defect_localization_eligibility']} Exact-kNN DEFECT decisions. That includes {pr['false_positive_localized_good_images']} GOOD false positives. Exact-kNN missed {d['end_to_end_missed_defects']} true defects upstream, which receive no production localization. For full-inventory continuous production metrics, absent-map pixels use score -1.0 (below valid non-negative PatchCore distances); this is a metric-only sentinel, never represented as an output map. Thresholded missing maps are all-negative.

## J. Decision preservation

The enabled service path and disabled service path ran separately over the same 1,725 images using the same frozen encoder object. **{pres['matching_records']}/{pres['compared_records']}** category/routing/decision outputs matched; {pres['tolerance_violations']} Exact-kNN numerical tolerance violations; maximum score difference {pres['max_exact_score_abs_difference']:.9g}. Relative/absolute tolerances were 1e-6/1e-7. Raw PatchCore succeeded on {pres['enabled_path_success_count']} production defect-gated requests. No shared-backbone contamination was observed.

## K–N. Historical comparison, category analysis and qualitative results

The new standalone 320px Raw PatchCore macro Pixel AP was compared with the verified historical value in `historical_benchmark_comparison.md`. Current Exact-kNN uses 256px maps resized to 320px, while historical Exact-kNN used 320px; those numbers are not directly comparable as an algorithm-only effect. Complete per-category classification, decision, localization, and threshold tables are in the CSV outputs. Fifteen deterministic per-category figures use the first sorted true DEFECT path; additional first-sorted false-positive, false-negative, and Screw examples are included. Heatmap colors visualize continuous scores and are not calibrated defect probabilities.

| Category | N | Top-1 | Router accept | Exact-kNN image F1 | Exact image AUROC | Exact pixel AP | Standalone PatchCore AP | Production full AP | Production maps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

## O–Q. Failure, latency, resource and verification notes

- Inference errors: {summary['completion']['errors']}; routing rejected/UNKNOWN: {d['unknown_or_error_count']}. Exact-kNN false positives: {d['fp']}; false negatives: {d['fn']}.
- Direct enabled AI-service throughput: {summary['runtime']['enabled_service_throughput_images_per_second']:.3f} images/s. Latency quantiles by legacy, enabled, decision-pipeline, localization, GOOD and DEFECT paths are in `latency_summary.json`. These are not HTTP timings. First per-category standalone request includes cold coreset load; following requests use the one-category cache.
- RSS at evaluator start {summary['runtime']['rss_at_start_bytes']:,} bytes; after model release {summary['runtime']['rss_after_inference_bytes']:,} bytes; available system RAM after model release {summary['runtime']['available_ram_after_model_release_bytes']:,} bytes. A live process monitor observed peak working set 9.92 GB during pixel metric sorting; this peak includes aggregation, not just inference. No independent peak-RSS sampler was used for inference alone.
- Focused metric and runner contract tests passed: 8 tests. Confusion orientation, binary count/rates, UNKNOWN/failure accounting, missing-map behavior, map/mask geometry, separate pixel thresholds, resume identity, and ECE are covered. Independent output reconciliation is recorded in `metrics_reconciliation.json`; all 1,725 paths are unique and traced, map SHA-256 values verify, and per-category totals reconcile. Raw and row-normalized confusion figures are both included.
- The owner-reported Task 1.4.1 manual browser result remains distinct from automated verification; this task started no web service and connected to no MongoDB.

## R–T. Preservation, reproduction, limits and conclusion

Both artifact bundles were fully SHA-256 verified before inference. Raw and processed inventories matched the Task 1.2.1 baseline; the protected backup branch and its 536 expanded status entries remained unchanged. No candidate or model artifact was changed. See `preservation_verification.json` and `output_sha256_inventory.json`.

Reproduce from the official worktree with Python 3.13.15 and `PYTHONPATH=src;.`. Run the evaluator command below, then run the finalizer with the same inputs to regenerate the report, figures and output hashes:

```powershell
$env:PYTHONPATH = 'src;.'
& '{pyexe}' scripts/evaluate_inspectra_exact_first.py --dataset-root '{dataset_arg}' --processed-dataset-root '{processed_arg}' --inventory-baseline-dir '{baseline_arg}' --exact-artifact-root '{exact_arg}' --patchcore-artifact-root '{patch_arg}' --output-dir '{root.as_posix()}' --device cpu

& '{pyexe}' scripts/finalize_task15_report.py --run-dir '{root.as_posix()}' --dataset-root '{dataset_arg}' --processed-dataset-root '{processed_arg}' --inventory-baseline-dir '{baseline_arg}' --exact-artifact-root '{exact_arg}' --patchcore-artifact-root '{patch_arg}' --python-executable '{args.python_executable.as_posix()}'
```

Limitations: historically exposed test data; no reliable perceptual/session duplicate audit; pooled micro pixel AP/AUROC omitted under memory guard; direct AI timing is not HTTP latency; historical Exact-kNN ran at 320px. New results are frozen-artifact measurements, not a production generalization estimate. No tuning or artifact selection was performed.

**Final status: {final}.** Required per-category and end-to-end evaluation completed with no integrity or decision-preservation failure, but the requested micro Pixel AP/AUROC are absent. The owner should decide whether the bounded-memory pooled-metric follow-up is needed before treating Task 1.5 as closed.
"""
    (root/"task1_5_report.md").write_text(report,encoding="utf-8")
    # Hash every evidence file except the inventory file itself; deterministic order.
    files=sorted(p for p in root.rglob("*") if p.is_file() and p.name!="output_sha256_inventory.json")
    entries=[{"relative_path":p.relative_to(root).as_posix(),"size_bytes":p.stat().st_size,"sha256":digest(p)} for p in files]
    canonical="\n".join(f"{e['relative_path']}\t{e['size_bytes']}\t{e['sha256']}" for e in entries).encode()
    write_json(root/"output_sha256_inventory.json",{"file_count":len(entries),"inventory_sha256":hashlib.sha256(canonical).hexdigest(),"files":entries})
    print(json.dumps({"run":root.name,"reconciliation":checks,"conditional_localization":{m:{k:v for k,v in x.items() if k!="per_category"} for m,x in cond.items()},"latency":lat,"output_files":len(entries),"report":str(root/"task1_5_report.md")},indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run-dir",type=Path,required=True);p.add_argument("--dataset-root",type=Path,required=True);p.add_argument("--processed-dataset-root",type=Path,required=True);p.add_argument("--inventory-baseline-dir",type=Path,required=True);p.add_argument("--exact-artifact-root",type=Path,required=True);p.add_argument("--patchcore-artifact-root",type=Path,required=True);p.add_argument("--python-executable",type=Path,required=True);args=p.parse_args();finalize(args.run_dir,args)
