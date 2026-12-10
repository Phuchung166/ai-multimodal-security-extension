"""Build the paired DOM relation graph evaluation notebook."""
from __future__ import annotations
import json
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
TARGETS = [BACKEND / "notebooks/paired_deepfake_phishing_fusion_evaluation.ipynb",
           BACKEND / "reports/paired_deepfake_phishing_fusion_v1/paired_deepfake_phishing_fusion_evaluation.ipynb"]

def cell(kind, text):
    item = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
    if kind == "code": item.update({"execution_count": None, "outputs": []})
    return item

cells = [
cell("markdown", r'''# Đánh giá hợp nhất đồ thị bằng chứng DOM Deepfake–Phishing

Notebook đánh giá phương pháp runtime: kết hợp cờ DINOv2 và Phishing bằng các cạnh DOM nối ảnh, ngữ cảnh gắn ảnh và CTA.

## Pipeline
1. Nạp manifest trang–media đã adjudicate.
2. Xác minh nhãn, group split, provenance và hash snapshot/ảnh.
3. In EDA nhãn, nguồn, cạnh DOM và đồng thuận annotator.
4. So sánh detector riêng, OR/AND, ON-4C cũ, graph STRONG/REVIEW và ablation.
5. Chấm test theo đúng ngưỡng runtime; không huấn luyện fusion.
6. In metric, CI theo group, so sánh paired, phân tích lỗi và lưu artifact.

Không cần SigLIP2. Không gộp điểm detector khác loại thành xác suất.'''),
cell("markdown", r'''## Phương pháp

Đồ thị cục bộ gồm page, image, context (FIGCAPTION/ALT/NEARBY_TEXT), CTA và cờ hai detector. Mức quan hệ: STRONG khi ảnh nằm trong anchor/button trực tiếp hoặc cùng semantic container với CTA và có FIGCAPTION/ALT; MODERATE khi cùng semantic container nhưng thiếu FIGCAPTION/ALT; WEAK khi chỉ cùng parent; NONE khi không có cạnh.

Deepfake + Phishing + CTA nhạy cảm + STRONG tạo STRUCTURAL_CONVERGENCE. Cùng tín hiệu nhưng MODERATE/WEAK tạo REVIEW_RELATIONAL_SUPPORT. Đây là mức bằng chứng cấu trúc, không phải xác suất hay kết luận ngữ nghĩa. Nghiên cứu Phishing trước đây đã kết hợp URL, DOM graph, ảnh và văn bản; phần cần kiểm định của đồ án là đường liên hệ từ kết quả Deepfake cấp ảnh tới CTA trên trang. [DOM–URL graph (2024)](https://www.mdpi.com/2079-9292/13/16/3344), [KnowPhish (USENIX 2024)](https://arxiv.org/abs/2403.02253), [DOM/URL autoencoder ensemble (2025)](https://jok.kiise.or.kr/pub-reader/1862).'''),
cell("markdown", "## 0. Cấu hình và preflight"),
cell("code", r'''import hashlib, json, os
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import display
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score

SEED, N_BOOT = 42, 1000
RELATION_LABELS_PATH_OVERRIDE = None
if RELATION_LABELS_PATH_OVERRIDE:
    LABELS = Path(RELATION_LABELS_PATH_OVERRIDE).expanduser().resolve()
else:
    ROOT = next((p.resolve() for p in (Path.cwd(), *Path.cwd().parents) if (p/"backend/data/fusion_relation_annotation_template.csv").is_file()), None)
    paths = [ROOT/"backend/data/fusion_relation_annotations.csv"] if ROOT else []
    if Path("/kaggle/input").is_dir(): paths += list(Path("/kaggle/input").glob("**/fusion_relation_annotations.csv"))
    LABELS = next((p.resolve() for p in paths if p.is_file()), paths[0] if paths else Path("fusion_relation_annotations.csv"))
OUT = ROOT/"backend/reports/paired_deepfake_phishing_fusion_v1" if ROOT else Path("/kaggle/working/paired_deepfake_phishing_fusion_v1")
OUT.mkdir(parents=True, exist_ok=True)
print("Manifest:", LABELS, "exists:", LABELS.is_file(), "| output:", OUT)

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def bincol(s,name):
    out=s.astype(str).str.strip().str.casefold().map({"1":1,"true":1,"yes":1,"y":1,"0":0,"false":0,"no":0,"n":0})
    if out.isna().any(): raise ValueError(f"{name} phải là 0/1")
    return out.astype(int)

def metrics(y,pred,name):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"method":name,"n_pages":len(y),"accuracy":accuracy_score(y,pred),"balanced_accuracy":balanced_accuracy_score(y,pred),
      "precision":precision_score(y,pred,zero_division=0),"recall":recall_score(y,pred,zero_division=0),"F1":f1_score(y,pred,zero_division=0),
      "specificity":tn/max(1,tn+fp),"FPR":fp/max(1,tn+fp),"MCC":matthews_corrcoef(y,pred) if len(set(pred))>1 else 0.0,
      "TN":int(tn),"FP":int(fp),"FN":int(fn),"TP":int(tp)}

status="NOT_RUN_NO_PAIRED_ANNOTATIONS"; ready=False
if LABELS.is_file():
    df=pd.read_csv(LABELS,keep_default_na=False,encoding="utf-8-sig")
    required={"sample_id","media_id","group_id","split","page_snapshot_path","page_snapshot_sha256","image_path","image_sha256","context_text","context_sha256","context_source","dom_relation","dom_container_type","relation_strength","page_label","media_label","claim_link_label","action_link_label","sensitive_action_label","relation_label","page_label_a","page_label_b","media_label_a","media_label_b","claim_link_label_a","claim_link_label_b","action_link_label_a","action_link_label_b","sensitive_action_label_a","sensitive_action_label_b","page_phishing_flag","deepfake_flag","dom_same_action_container","direct_action_link","sensitive_action_flag","deepfake_score","phishing_score","deepfake_score_type","phishing_score_type","deepfake_model_version","phishing_model_version","annotation_status","annotation_complete"}
    if required-set(df.columns): raise ValueError(f"Thiếu cột: {sorted(required-set(df.columns))}")
    if df.duplicated(["sample_id","media_id"]).any(): raise ValueError("Cặp sample/media trùng.")
    if not df.split.isin(["selection","test"]).all(): raise ValueError("split chỉ nhận selection/test.")
    if not df.annotation_status.str.casefold().eq("adjudicated").all() or not bincol(df.annotation_complete,"annotation_complete").eq(1).all(): raise ValueError("Chỉ dùng annotation adjudicated và đầy đủ.")
    for col in ("page_snapshot_sha256","image_sha256","context_sha256"):
        if not df[col].astype(str).str.lower().str.fullmatch(r"[0-9a-f]{64}").all(): raise ValueError(f"{col} sai SHA-256.")
    if not df.context_sha256.astype(str).str.lower().equals(df.context_text.astype(str).map(lambda s:hashlib.sha256(s.encode()).hexdigest())): raise ValueError("Hash context sai.")
    checked={}
    for pc,hc in (("page_snapshot_path","page_snapshot_sha256"),("image_path","image_sha256")):
        for raw,expected in df[[pc,hc]].itertuples(index=False,name=None):
            f=Path(str(raw)).expanduser(); f=f if f.is_absolute() else LABELS.parent/f; f=f.resolve()
            if not f.is_file(): raise FileNotFoundError(f)
            if f not in checked: checked[f]=sha256(f)
            if checked[f]!=str(expected).lower(): raise ValueError(f"Hash không khớp: {f}")
    label_cols=["page_label","media_label","claim_link_label","action_link_label","sensitive_action_label","relation_label"]
    for col in label_cols: df[col]=bincol(df[col],col)
    if not df.relation_label.equals(df.page_label*df.media_label*df.claim_link_label*df.action_link_label*df.sensitive_action_label): raise ValueError("relation_label sai định nghĩa strict.")
    for col in ("page_phishing_flag","deepfake_flag","dom_same_action_container","direct_action_link","sensitive_action_flag"): df[col]=bincol(df[col],col)
    if not np.isfinite(df[["deepfake_score","phishing_score"]].astype(float)).all().all(): raise ValueError("Điểm model không hữu hạn.")
    def derive(r):
        if r.dom_relation=="DIRECT_IMAGE_ACTION": return "STRONG"
        if r.dom_relation=="SAME_SEMANTIC_CONTAINER": return "STRONG" if r.context_source in {"FIGCAPTION","ALT"} else "MODERATE"
        if r.dom_relation=="SAME_PARENT": return "WEAK"
        if r.dom_relation=="NONE": return "NONE"
        raise ValueError("dom_relation ngoài rulebook")
    if not df.apply(derive,axis=1).equals(df.relation_strength): raise ValueError("relation_strength sai rulebook.")
    for col in ("group_id","source_domain_group","campaign_group","source_id","generator_group","page_snapshot_sha256","image_sha256"):
        vals=df[col].astype(str); known=~vals.str.casefold().isin({"","unknown","n/a","not_applicable"})
        if (df.loc[known].assign(_k=vals[known]).groupby("_k").split.nunique()>1).any(): raise ValueError(f"Rò rỉ split: {col}")
    if not df.groupby("sample_id")[["split","group_id","page_label","page_phishing_flag","phishing_score","page_snapshot_sha256"]].nunique().eq(1).all().all(): raise ValueError("Metadata cấp trang không nhất quán.")
    page_eda=df.groupby(["split","sample_id"]).agg(group_id=("group_id","first"),label=("relation_label","max"),media_n=("media_id","size")).reset_index()
    print("EDA trang:"); display(page_eda.groupby("split").agg(pages=("sample_id","nunique"),groups=("group_id","nunique"),positive=("label","sum"),media_mean=("media_n","mean")).round(3))
    print("EDA nhãn:"); display(df.groupby("split")[label_cols].mean().round(3))
    print("Cạnh DOM:"); display(df.groupby(["split","dom_relation","context_source","relation_strength"]).size().rename("n").to_frame())
    print("Nguồn trang:"); display(df.groupby(["split","source_domain_group"]).size().rename("media_rows").to_frame().sort_values("media_rows",ascending=False).head(30))
    agreement=[]
    for col in ("page_label","media_label","claim_link_label","action_link_label","sensitive_action_label"):
        a=pd.to_numeric(df[f"{col}_a"],errors="coerce"); b=pd.to_numeric(df[f"{col}_b"],errors="coerce"); valid=a.isin([0,1])&b.isin([0,1])
        if valid.any():
            agreement.append({"label":col,"n":int(valid.sum()),"agreement":float((a[valid]==b[valid]).mean()),
              "cohen_kappa":float(cohen_kappa_score(a[valid],b[valid]))})
    print("Đồng thuận trước adjudication:"); display(pd.DataFrame(agreement) if agreement else "Chưa có nhãn annotator_1/annotator_2 hợp lệ.")
    cc=page_eda.groupby("split").label.nunique().to_dict(); ready=set(cc)=={"selection","test"} and cc.get("selection")==2 and cc.get("test")==2
    if not ready: status="NOT_RUN_INSUFFICIENT_SELECTION_OR_TEST_CLASSES"
    else: status="READY_TO_EVALUATE"
else:
    print("Chưa có manifest paired; notebook không tạo metric giả.")'''),
cell("markdown", "## 1. So sánh phương pháp và phân tích lỗi"),
cell("code", r'''if not ready:
    print("Chưa chạy test:",status,". Cần cả hai lớp trong selection và test.")
else:
    df["branch_and"]=df.deepfake_flag*df.page_phishing_flag
    df["branch_or"]=np.maximum(df.deepfake_flag,df.page_phishing_flag)
    df["on4c_old"]=df.branch_and*df.dom_same_action_container*df.sensitive_action_flag
    df["graph_strong"]=df.branch_and*df.sensitive_action_flag*df.relation_strength.eq("STRONG").astype(int)
    df["graph_review"]=df.branch_and*df.sensitive_action_flag*df.relation_strength.isin(["STRONG","MODERATE","WEAK"]).astype(int)
    df["ablation_no_caption"]=df.branch_and*df.sensitive_action_flag*df.dom_relation.isin(["DIRECT_IMAGE_ACTION","SAME_SEMANTIC_CONTAINER"]).astype(int)
    df["ablation_no_cta"]=df.branch_and*df.relation_strength.eq("STRONG").astype(int)
    pages=df.groupby("sample_id",as_index=False).agg(group_id=("group_id","first"),split=("split","first"),label=("relation_label","max"),page_label=("page_label","first"),
      deepfake_only=("deepfake_flag","max"),phishing_only=("page_phishing_flag","first"),branch_or=("branch_or","max"),branch_and=("branch_and","max"),on4c_old=("on4c_old","max"),
      graph_strong=("graph_strong","max"),graph_review=("graph_review","max"),ablation_no_caption=("ablation_no_caption","max"),ablation_no_cta=("ablation_no_cta","max"),media_n=("media_id","size"),
      deepfake_score=("deepfake_score","max"),phishing_score=("phishing_score","first"))
    test=pages[pages.split=="test"].reset_index(drop=True); y=test.label.astype(int).to_numpy(); groups=test.group_id.astype(str).to_numpy()
    methods={"Deepfake only":"deepfake_only","Phishing only":"phishing_only","Either branch":"branch_or","Both branches AND":"branch_and","ON-4C old":"on4c_old",
      "Graph STRONG":"graph_strong","Graph REVIEW":"graph_review","Ablation no caption/alt":"ablation_no_caption","Ablation no CTA":"ablation_no_cta"}
    preds=test[["sample_id","group_id","label","page_label","media_n"]].copy(); rows=[]
    for name,col in methods.items():
        pred=test[col].astype(int).to_numpy(); preds[name]=pred; rows.append(metrics(y,pred,name))
    result=pd.DataFrame(rows).sort_values(["F1","MCC"],ascending=False).reset_index(drop=True)
    print("Metric test, đơn vị là trang:"); display(result.round(4))
    rng=np.random.default_rng(SEED); unique=np.unique(groups); ci={}; keys=("precision","recall","F1","specificity","FPR","MCC")
    for name,col in methods.items():
        vals={k:[] for k in keys}; pred=test[col].astype(int).to_numpy()
        for _ in range(N_BOOT):
            chosen=rng.choice(unique,len(unique),replace=True); ix=np.concatenate([np.flatnonzero(groups==g) for g in chosen]); m=metrics(y[ix],pred[ix],"boot")
            for k in keys: vals[k].append(m[k])
        ci[name]={k:{"mean":float(np.mean(v)),"low95":float(np.quantile(v,.025)),"high95":float(np.quantile(v,.975))} for k,v in vals.items()}
    def delta_ci(a,b):
        vals={k:[] for k in ("FPR","recall","precision","F1","MCC")}
        for _ in range(N_BOOT):
            chosen=rng.choice(unique,len(unique),replace=True); ix=np.concatenate([np.flatnonzero(groups==g) for g in chosen]); ma=metrics(y[ix],a[ix],"a"); mb=metrics(y[ix],b[ix],"b")
            for k in vals: vals[k].append(ma[k]-mb[k])
        return {k:{"mean_delta":float(np.mean(v)),"low95":float(np.quantile(v,.025)),"high95":float(np.quantile(v,.975))} for k,v in vals.items()}
    delta={"graph_strong_minus_on4c_old":delta_ci(test.graph_strong.to_numpy(int),test.on4c_old.to_numpy(int)),
           "graph_review_minus_on4c_old":delta_ci(test.graph_review.to_numpy(int),test.on4c_old.to_numpy(int))}
    print("CI bootstrap theo group:"); display(pd.json_normalize(ci,sep="_").T.rename(columns={0:"value"}))
    print("Delta paired; FPR âm là giảm false alert:"); display(pd.json_normalize(delta,sep="_").T.rename(columns={0:"value"}))
    removed=(test.on4c_old.to_numpy(int)==1)&(test.graph_strong.to_numpy(int)==0)
    print({"alerts_removed":int(removed.sum()),"false_alerts_removed":int((removed&(y==0)).sum()),"true_alerts_missed":int((removed&(y==1)).sum())})
    preds["prediction"]=test.graph_strong.to_numpy(int); preds["error_type"]=np.where((y==0)&(preds.prediction==1),"false_positive",np.where((y==1)&(preds.prediction==0),"false_negative","correct"))
    errors=preds[preds.error_type!="correct"].copy(); print("Trang bị lỗi:"); display(errors.head(50))
    status="PAIRED_RELATION_EVALUATED"'''),
cell("markdown", r'''## 2. Kết quả và giới hạn

Fusion là nhãn rời rạc nên không tính AUC/AP cho fusion; AUC/AP của từng detector được báo riêng theo nhãn nhánh. Kết luận phải xem đồng thời FPR, recall và CI paired. Nếu manifest chưa có, notebook lưu trạng thái chưa đánh giá.'''),
cell("code", r'''report={"evaluation_status":status}
if status=="PAIRED_RELATION_EVALUATED":
    result.to_csv(OUT/"relation_graph_method_comparison_test.csv",index=False,encoding="utf-8-sig")
    preds.to_csv(OUT/"relation_graph_page_test_predictions.csv",index=False,encoding="utf-8-sig")
    errors.to_csv(OUT/"relation_graph_error_analysis.csv",index=False,encoding="utf-8-sig")
    (OUT/"relation_graph_group_ci.json").write_text(json.dumps(ci,ensure_ascii=False,indent=2),encoding="utf-8")
    (OUT/"relation_graph_paired_delta.json").write_text(json.dumps(delta,ensure_ascii=False,indent=2),encoding="utf-8")
    report.update({"metrics":result.to_dict(orient="records"),"group_ci":ci,"paired_delta":delta,"test_pages":int(len(test)),"test_groups":int(len(unique))})
elif LABELS.is_file():
    report["note"]="Manifest present but strict test conditions are not met; no test metrics were generated."
else:
    report["note"]="Paired annotations are absent; no joint metrics were generated."
(OUT/"relation_graph_test_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,default=float),encoding="utf-8")
print("Trạng thái:",status,"| output:",OUT)'''),
]

nb={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11.0"}},"nbformat":4,"nbformat_minor":5}
for target in TARGETS:
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
    print("Built",target)

if __name__ == "__main__":
    pass
