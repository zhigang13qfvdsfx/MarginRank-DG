"""Post hoc audit of frozen predictions, with aggregate output only. Python 3.12.
See README for source inputs, implementation choices and usage restrictions.
"""
import argparse
import gzip
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy.special import expit
from sksurv.metrics import concordance_index_ipcw, concordance_index_censored
from sksurv.util import Surv

# Chen et al., PLoS ONE 2015, S6 Table, gene-level microarray PC1 column.
# HIST1H3H is now H3C10. C16orf74 in PurIST is now CLMB.
CHEN = dict(zip("C6ORF15 CAPN8 HIST1H3H IGF2BP3 KIF14 KRT6A PMAIP1 PPBP RTKN2 SCEL SERPINB5 SLC2A1 SLC45A3 TMPRSS3 UCA1".split(),
                [.183,.194,.252,.260,.289,.271,.277,.183,.290,.275,.296,.311,.304,.233,.200],strict=True))
DEV = """tcga_paad cptac_pdacc gse62452 gse85916 emtab6134 gse183795_v3_development
gse57495_external gse79668_external paca_au_v2_confirmation gse71729_v2_confirmation""".split()

def extract_paca(data, clinical, genes):
    """Return the exact donor, specimen, sample and analysis combinations from script 40."""
    raw = data / "raw"
    h = pd.read_csv(raw/"hgnc_complete_set_20260721.txt",sep="\t",dtype=str,low_memory=False)
    names = {"CLMB":"C16ORF74","H3C10":"HIST1H3H"}
    sym = {}
    for g, ids in h.loc[h.status.eq("Approved"),["symbol","ensembl_gene_id"]].dropna().itertuples(index=False):
        g = names.get(g.upper(),g.upper())
        for gene_id in ids.split("|"):
            sym.setdefault(gene_id.strip().split(".")[0],g)
    lookup = {i:g for i,g in sym.items() if g in genes}
    assert set(lookup.values())==genes
    ic = raw/"icgc_release28"
    columns = gzip.open(ic/"headers/exp_seq.tsv.gz","rt").readline().strip().split("\t")
    use = ["icgc_donor_id","project_code","icgc_specimen_id","icgc_sample_id","analysis_id","gene_id","normalized_read_count"]
    ids = [columns.index(s) for s in use]
    sel = set(clinical[["PATIENT_ID","SPECIMEN_ID","SAMPLE_ID","ANALYSIS_ID"]].itertuples(index=False,name=None))
    assert len(sel)==168
    records = []
    for donor in sorted(clinical.PATIENT_ID.unique()):
        for obj in sorted((ic/"data"/"PACA-CA"/donor/"exp_seq").glob("*.gz")):
            with gzip.open(obj,"rt",encoding="utf8") as f:
                for line in f:
                    fields = line.rstrip("\r\n").split("\t",max(ids)+1)
                    gene_id = fields[ids[5]].split(".")[0]
                    if gene_id not in lookup: continue
                    d,cohort,sp,s,a,_,v = [fields[k] for k in ids]
                    if cohort=="PACA-CA" and (d,sp,s,a) in sel:
                        records.append((s,lookup[gene_id],v))
    f = pd.DataFrame(records,columns=["sample","gene","x"])
    f["x"] = pd.to_numeric(f["x"],errors="coerce")
    x = f.groupby(["sample","gene"]).x.median().unstack().reindex(index=clinical.SAMPLE_ID,columns=sorted(genes))
    old = pd.read_parquet(data/"processed"/"paca_ca_v4_fresh_expression.parquet").loc[x.index]
    same = old.columns.intersection(x.columns)
    assert len(same)>=10
    np.testing.assert_allclose(old[same],x[same],rtol=1e-6,atol=1e-9,equal_nan=True)
    print("Source cross-check",len(same),"genes. Missing values:",x.isna().sum()[x.isna().any()].to_dict(),flush=True)
    return x

def purist_inputs(folder):
    """Load separate original research files, without redistributing the model."""
    import rdata
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message='Missing constructor for R class "ncvreg".*')
        cl = next(iter(rdata.read_rda(folder/"fitteds_public_2019-02-12.Rdata")["classifs"].values()))
    b = np.asarray(cl["fit"]["beta"]).ravel()
    pairs = np.char.upper(np.asarray(cl["TSPs"],dtype=str).reshape((-1,2),order="F")[b[1:]!=0])
    assert pairs.shape==(8,2)
    def score(x):
        m = x[list(pairs.ravel())].notna().all(axis=1)
        X = np.column_stack([x[a].to_numpy()>x[c].to_numpy() for a,c in pairs]).astype(float)
        return pd.Series(expit(b[0]+X@b[1:][b[1:]!=0]),index=x.index).where(m)
    ex = rdata.read_rda(folder/"example.Rdata")["dat"].to_pandas().T
    ex.columns = ex.columns.str.upper()
    import re
    reference = [float(x) for x in re.findall(r"^Sample_\d+\s+([0-9.]+)",(folder/"README.md").read_text(encoding="utf8"),re.M)][:10]
    assert len(reference)==10
    np.testing.assert_allclose(score(ex),reference,atol=1e-9,rtol=0)
    print("PurIST author examples verified",len(reference),flush=True)
    return set(pairs.ravel()),score

def prince_verify(data,pr):
    src = data/"raw"/"paad_iatlas_prince_2022"
    sam,pt = [pd.read_csv(src/("data_clinical_"+q+".txt"),comment="#",sep="\t",dtype=str) for q in ("sample","patient")]
    expr = pd.read_csv(src/"data_mrna_seq_expression.txt",sep="\t",nrows=0).columns
    pre = sam.loc[sam.SAMPLE_TREATMENT.eq("Pre")].merge(pt,on="PATIENT_ID",validate="many_to_one")
    keep = pre.loc[pre.SAMPLE_ID.isin(expr)&pd.to_numeric(pre.OS_MONTHS,errors="coerce").gt(0)&pre.OS_STATUS.isin(["1:DECEASED","0:LIVING"])]
    check = keep.merge(pr,on=["PATIENT_ID","SAMPLE_ID"],validate="one_to_one")
    assert len(check)==len(keep)==len(pr)==keep.PATIENT_ID.nunique()
    np.testing.assert_allclose(check.OS_MONTHS.astype(float),check.OS_TIME)
    np.testing.assert_array_equal(check.OS_STATUS.eq("1:DECEASED").astype(int),check.OS_EVENT)
    return dict(samples=len(sam),patients=len(pt),pre=len(pre),linked=len(check),deaths=int(check.OS_EVENT.sum()),censored=int((1-check.OS_EVENT).sum()))

def cox(d,pen,rob,label):
    model = CoxPHFitter(penalizer=pen).fit(d,"OS_TIME","OS_EVENT",robust=rob)
    beta = float(model.params_["score"])
    se = float(model.standard_errors_["score"])
    return dict(analysis=label,n=len(d),events=int(d.OS_EVENT.sum()),penalty=pen,variance="robust" if rob else "model",log_hr_se=se,
                hr=np.exp(beta),lo=np.exp(beta-1.96*se),hi=np.exp(beta+1.96*se),p=float(model.summary.loc["score","p"]))

def cox_models(c,p):
    def base(f):
        a=f[["OS_TIME","OS_EVENT"]].copy()
        a["score"]=(f.v4_risk-f.v4_risk.mean())/f.v4_risk.std(ddof=0)
        return a
    a=base(c)
    age=pd.to_numeric(c.AGE_AT_DIAGNOSIS,errors="coerce")
    sex=c.SEX.fillna("").str.strip().str.lower()
    stage=c.TUMOUR_STAGE.fillna("").str.strip().str.upper()
    grade=c.TUMOUR_GRADE.fillna("").str.strip().str.lower()
    a["age"]=(age.fillna(65)-65)/10
    a["age_missing"]=age.isna().astype(float)
    a["male"]=sex.eq("male").astype(float)
    a["advanced"]=stage.isin(["IIB","III","IV"]).astype(float)
    a["stage_missing"]=(~stage.isin(["IA","IB","IIA","T3N0M0","IIB","III","IV"])).astype(float)
    a["poor"]=grade.isin(["poorly differentiated","undifferentiated","g3"]).astype(float)
    a["grade_missing"]=(~grade.isin(["poorly differentiated","undifferentiated","g3","well differentiated","moderately differentiated"])).astype(float)
    missing=["age_missing","stage_missing","grade_missing"]
    assert a[missing].sum().tolist()==[18,55,54]
    complete=(a[missing].sum(axis=1)==0)&sex.isin(["male","female"])
    r=[cox(a,.01,True,"PACA-CA original"),cox(a.loc[complete].drop(columns=missing),.01,True,"PACA-CA complete cases")]
    assert abs(r[0]["hr"]-1.2667171)<1e-5
    b=base(p)
    r.append(cox(b,1e-5,True,"PRINCE unadjusted"))
    age=pd.to_numeric(p.AGE_AT_DIAGNOSIS,errors="coerce")
    b["age"]=(age.fillna(age.median())-age.median())/10
    b["male"]=p.SEX.fillna("").str.lower().eq("male").astype(float)
    b["iv"]=p.CLINICAL_STAGE.fillna("").str.upper().eq("IV").astype(float)
    for robust in [True,False]:
        r.append(cox(b,.10,robust,"PRINCE adjusted"))
    assert abs(r[-2]["hr"]-.67784865)<1e-5
    return pd.DataFrame(r)

def surv(d):
    return Surv.from_arrays(d.OS_EVENT.to_numpy(bool),d.OS_TIME.to_numpy(float))

def audit(pred,train,cohort,tau,repeat,seed,other=None):
    y=surv(pred)
    risks={"MarginRank-DG":pred.v4_risk.to_numpy()}
    if other is not None:
        risks.update({k:np.asarray(v) for k,v in other.items()})
    assert all(np.isfinite(v).all() for v in risks.values())
    # The original code truncates observations beyond pooled development support.
    # That support exceeds both requested horizons. Truncation cannot move
    # any observations across the horizon or change their earlier comparisons.
    assert max(train["time"])>tau+1
    def run(idx):
        test=y[idx]
        def uno(ref,v):
            return concordance_index_ipcw(ref,test,v[idx],tau=tau)[0]
        return [uno(train,v) for v in risks.values()]+[uno(test,risks["MarginRank-DG"])]
    point=np.asarray(run(np.arange(len(y))))
    rng=np.random.default_rng(seed)
    boot=[]
    for j in range(repeat):
        ii=rng.integers(0,len(y),len(y))
        if cohort=="PRINCE" and (y[ii]["event"].sum()<2 or len(np.unique(y[ii]["time"]))<3):continue
        if not (y[ii]["event"]&(y[ii]["time"]<tau)).any():continue
        boot.append(run(ii))
    dist=np.array(boot)
    assert np.isfinite(dist).all()
    out=[]
    for j,lab in enumerate([*risks,"MarginRank-DG"]):
        lo,hi=np.quantile(dist[:,j],[.025,.975])
        delta=dist[:,0]-dist[:,j]
        l,h=np.quantile(delta,[.025,.975])
        out.append(dict(cohort=cohort,n=len(y),events=int(y["event"].sum()),months=tau,
            weights="development" if j<len(risks) else "cohort",model=lab,
            harrell=concordance_index_censored(y["event"],y["time"],risks[lab])[0],
            uno=point[j],lo=lo,hi=hi,ref_minus_est=point[0]-point[j],delta_lo=l,delta_hi=h,
            attempted=repeat,valid=len(dist),seed=seed))
    return pd.DataFrame(out)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ["data","results","output"]:
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--purist",type=Path,help="Author repository. For permitted non-profit research use only.")
    parser.add_argument("--bootstrap",type=int,default=2000)
    a=parser.parse_args()
    out=a.output
    out.mkdir(exist_ok=True,parents=True)
    proc=a.data/"processed"
    c=pd.read_csv(a.results/"41_v4_paca_ca_predictions.csv")
    c=c.merge(pd.read_csv(proc/"paca_ca_v4_fresh_clinical.csv"),on=["PATIENT_ID","SAMPLE_ID"],validate="one_to_one",suffixes=("","_raw"))
    np.testing.assert_allclose(c.OS_TIME,c.OS_TIME_raw,rtol=1e-12)
    np.testing.assert_array_equal(c.OS_EVENT,c.OS_EVENT_raw)
    p=pd.read_csv(a.results/"48_v4_prince_predictions.csv")
    assert len(c)==168 and c.OS_EVENT.sum()==136
    assert c.SPECIMEN_TREATMENT.isna().sum()==52 and c.SPECIMEN_TREATMENT.eq("no treatment").sum()==116
    verified=prince_verify(a.data,p)
    print(verified)
    pd.DataFrame([verified]).to_csv(out/"prince_linkage.csv",index=False)
    coef=pd.read_csv(a.results/"39_v4_final_feature_coefficients.csv")
    assert len(coef)==40
    rc=coef.assign(discordant=coef.meta_z*coef.coefficient<0)
    rc[["gene","meta_z","coefficient","discordant"]].to_csv(out/"model_directions.csv",index=False)
    models=cox_models(c,p)
    print(models.to_string(index=False),flush=True)
    models.to_csv(out/"cox_checks.csv",index=False)
    train=surv(pd.concat([pd.read_csv(proc/(j+"_clinical.csv")) for j in DEV]))
    assert len(train)==1181 and train["event"].sum()==768
    needed=set(CHEN)
    if a.purist:
        pur,score=purist_inputs(a.purist)
        needed|=pur
    x=extract_paca(a.data,c,needed)
    assert x.index.tolist()==c.SAMPLE_ID.tolist()
    other={"PurIST basal-like probability":score(x)} if a.purist else {}
    mask=x[list(CHEN)].notna().all(axis=1).to_numpy()
    # Compare only like-for-like donors. Neither zeros nor partial signatures substitute for missing data.
    z=np.log2(1+x.loc[mask,list(CHEN)])
    z=(z-z.mean())/z.std(ddof=0)
    chen={"Chen 15-gene RNA-seq adaptation":z.to_numpy()@np.array(list(CHEN.values()))}
    print("Chen complete cases:",len(z),"events:",int(c.loc[mask].OS_EVENT.sum()),flush=True)
    ca=audit(c,train,"PACA-CA",36.,a.bootstrap,410040,other)
    paired=audit(c.loc[mask],train,"PACA-CA Chen subset",36.,a.bootstrap,261215,chen)
    pr=audit(p,train,"PRINCE",18.,a.bootstrap,480048)
    assert round(ca.uno.iloc[0],3)==.609 and round(pr.uno.iloc[0],3)==.338
    df=pd.concat([ca,paired,pr],ignore_index=True)
    print(df.to_string(index=False),flush=True)
    df.to_csv(out/"concordance_checks.csv",index=False)

if __name__=="__main__":main()
