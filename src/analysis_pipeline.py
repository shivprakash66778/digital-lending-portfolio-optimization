"""
Digital Lending Portfolio Optimization — Analysis Pipeline
==========================================================
Fixes: separate delinquency/default, leak-free EWS, realistic model AUC.
Usage: python src/analysis_pipeline.py
"""
from pathlib import Path
import warnings, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker as mtick, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

warnings.filterwarnings('ignore'); np.random.seed(42)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR/"data"; OUTPUT_DIR = BASE_DIR/"outputs"; CHART_DIR = OUTPUT_DIR/"charts"
OUTPUT_DIR.mkdir(parents=True,exist_ok=True); CHART_DIR.mkdir(parents=True,exist_ok=True)

NAVY='#1A3C5E'; TEAL='#1ABC9C'; RED='#E74C3C'; AMBER='#F39C12'; GREEN='#27AE60'; GRAY='#64748B'
PAL = [NAVY,TEAL,'#2E86C1',GREEN,AMBER,RED,'#8E44AD']
sns.set_theme(style='whitegrid',palette=PAL)
plt.rcParams.update({'font.family':'DejaVu Sans','figure.dpi':150,'axes.titlesize':13,'axes.labelsize':11})

# ── Load ─────────────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(DATA_DIR/'final_modeling_dataset.csv')
df['warning_category'] = df['warning_category'].astype(str)
df['approval_turnaround_bucket'] = df['approval_turnaround_bucket'].astype(str)
print(f"  {len(df):,} loans, {df.shape[1]} columns")
print(f"  Default rate:     {df['default_flag'].mean():.2%}")
print(f"  Delinquency rate: {df['delinquency_flag'].mean():.2%}")

# ── Data quality ─────────────────────────────────────────────────────────────
df['cac_payback_months'] = df['cac_payback_months'].fillna(df['cac_payback_months'].median())
df['warning_category'] = df['warning_category'].fillna('Green')

# ── Charts ───────────────────────────────────────────────────────────────────
print("Generating charts...")
# 1: Default by grade
fig,ax=plt.subplots(figsize=(8,4))
dr=df.groupby('credit_grade')['default_flag'].mean().sort_index()
bars=ax.bar(dr.index,dr.values*100,color=[GREEN,'#2ECC71',AMBER,'#E67E22',RED])
ax.set_title('Default Rate (90+ DPD) by Credit Grade',fontweight='bold')
ax.set_ylabel('Default Rate (%)'); ax.yaxis.set_major_formatter(mtick.PercentFormatter())
for b,v in zip(bars,dr.values): ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.1,f'{v:.1%}',ha='center',fontsize=9)
plt.tight_layout(); plt.savefig(CHART_DIR/'01_default_by_grade.png',bbox_inches='tight'); plt.close()

# 2: Delinquency vs Default by product
fig,axes=plt.subplots(1,2,figsize=(10,4))
for ax_,col,title,clr in [(axes[0],'default_flag','Default Rate (90+ DPD)',RED),(axes[1],'delinquency_flag','Delinquency Rate (30+ DPD)',AMBER)]:
    d=df.groupby('product_type')[col].mean().sort_values(ascending=False)
    ax_.bar(d.index,d.values*100,color=clr,alpha=.85)
    ax_.set_title(f'{title} by Product',fontweight='bold')
    ax_.yaxis.set_major_formatter(mtick.PercentFormatter()); ax_.tick_params(axis='x',rotation=15)
    for i,(idx,v) in enumerate(d.items()): ax_.text(i,v*100+0.3,f'{v:.1%}',ha='center',fontsize=9)
plt.tight_layout(); plt.savefig(CHART_DIR/'02_delinquency_by_product.png',bbox_inches='tight'); plt.close()

# 3: RAM heatmap
fig,ax=plt.subplots(figsize=(8,4))
piv=df.pivot_table(values='risk_adjusted_margin',index='credit_grade',columns='product_type',aggfunc='mean')
sns.heatmap(piv*100,annot=True,fmt='.1f',cmap='RdYlGn',linewidths=.5,ax=ax)
ax.set_title('Risk-Adjusted Margin (%) by Grade × Product',fontweight='bold')
plt.tight_layout(); plt.savefig(CHART_DIR/'03_risk_adjusted_margin_heatmap.png',bbox_inches='tight'); plt.close()

# 4: CAC vs default by channel
fig,ax=plt.subplots(figsize=(9,5))
ch_m=df.groupby('acquisition_channel').agg(avg_cac=('cac','mean'),default_rate=('default_flag','mean'),volume=('loan_id','count')).reset_index()
ax.scatter(ch_m['avg_cac'],ch_m['default_rate']*100,s=ch_m['volume']/15,c=PAL[:len(ch_m)],alpha=.8,edgecolors='white',lw=1)
for _,r in ch_m.iterrows(): ax.annotate(r['acquisition_channel'],(r['avg_cac'],r['default_rate']*100),textcoords='offset points',xytext=(5,5),fontsize=8)
ax.set_xlabel('Average CAC (₹)'); ax.set_ylabel('Default Rate (%)'); ax.set_title('CAC vs Default Rate by Channel',fontweight='bold')
plt.tight_layout(); plt.savefig(CHART_DIR/'04_cac_vs_default_by_channel.png',bbox_inches='tight'); plt.close()

# 5: CLV vs risk by segment
fig,ax=plt.subplots(figsize=(9,5))
for seg,grp in df.groupby('segment_name'): ax.scatter(grp['credit_risk_score'],grp['clv_proxy']/1000,label=seg,alpha=.3,s=8)
ax.set_xlabel('Credit Risk Score'); ax.set_ylabel('CLV Proxy (₹K)'); ax.set_title('CLV vs Credit Risk by Segment',fontweight='bold')
ax.legend(loc='upper right',fontsize=7,ncol=2); plt.tight_layout(); plt.savefig(CHART_DIR/'05_clv_vs_risk_by_segment.png',bbox_inches='tight'); plt.close()

# 6-8: Additional charts
fig,ax=plt.subplots(figsize=(8,4))
pt=df.groupby(['product_type','tenure_months'])['risk_adjusted_margin'].mean().reset_index()
for prod,grp in pt.groupby('product_type'): ax.plot(grp['tenure_months'],grp['risk_adjusted_margin']*100,marker='o',label=prod)
ax.set_xlabel('Tenure'); ax.set_ylabel('RAM (%)'); ax.set_title('Product × Tenure Profitability',fontweight='bold')
ax.legend(); plt.tight_layout(); plt.savefig(CHART_DIR/'06_product_tenure_profitability.png',bbox_inches='tight'); plt.close()

fig,ax=plt.subplots(figsize=(10,4))
coh=df.groupby('cohort_month')['default_flag'].mean().reset_index().sort_values('cohort_month')
ax.plot(range(len(coh)),coh['default_flag']*100,color=NAVY,marker='o',lw=2)
ax.set_xticks(range(len(coh))); ax.set_xticklabels(coh['cohort_month'],rotation=45,ha='right',fontsize=7)
ax.set_title('Default Rate by Cohort',fontweight='bold'); ax.set_ylabel('%')
plt.tight_layout(); plt.savefig(CHART_DIR/'07_cohort_default_trend.png',bbox_inches='tight'); plt.close()

fig,ax=plt.subplots(figsize=(8,4))
df.boxplot(column='interest_rate',by='credit_grade',ax=ax,boxprops=dict(color=NAVY))
ax.set_title('Interest Rate by Grade',fontweight='bold'); plt.suptitle(''); ax.set_xlabel('Grade')
plt.tight_layout(); plt.savefig(CHART_DIR/'08_pricing_vs_risk.png',bbox_inches='tight'); plt.close()

# ── Segmentation ─────────────────────────────────────────────────────────────
print("Segmentation...")
sp = df.groupby('segment_name').agg(count=('loan_id','count'),default_rate=('default_flag','mean'),
    delinquency_rate=('delinquency_flag','mean'),avg_risk_adjusted_margin=('risk_adjusted_margin','mean'),
    avg_clv_proxy=('clv_proxy','mean'),avg_cac=('cac','mean'),avg_loan_amount=('loan_amount','mean'),
    total_loan_amount=('loan_amount','sum')).reset_index()
sp['pct_portfolio'] = (sp['count']/len(df)*100).round(1)
sp.to_csv(OUTPUT_DIR/'segment_summary.csv',index=False)
print(f"  Segments sum: {sp['count'].sum():,} = {len(df):,}",("✓" if sp['count'].sum()==len(df) else "MISMATCH"))

# Chart 9: Segmentation
fig,axes=plt.subplots(1,2,figsize=(12,5))
ss=sp.sort_values('default_rate')
axes[0].barh(ss['segment_name'],ss['default_rate']*100,color=PAL[:len(ss)]); axes[0].set_xlabel('Default Rate (%)')
axes[0].set_title('Default Rate by Segment',fontweight='bold')
axes[1].barh(ss['segment_name'],ss['avg_risk_adjusted_margin']*100,color=PAL[:len(ss)]); axes[1].set_xlabel('RAM (%)')
axes[1].set_title('Risk-Adjusted Margin by Segment',fontweight='bold')
plt.tight_layout(); plt.savefig(CHART_DIR/'09_segmentation.png',bbox_inches='tight'); plt.close()

# ── EWS ──────────────────────────────────────────────────────────────────────
print("EWS analysis...")
ews = df.groupby('warning_category').agg(count=('loan_id','count'),
    default_rate=('default_flag','mean'),delinquency_rate=('delinquency_flag','mean')).reset_index()
ews_o = ews.set_index('warning_category').reindex(['Green','Amber','Red']).reset_index()
print("  EWS Summary:")
for _,r in ews_o.iterrows(): print(f"    {r['warning_category']}: {r['count']:,.0f} ({r['count']/len(df):.1%}), default={r['default_rate']:.2%}, delinquency={r['delinquency_rate']:.2%}")

# Chart 10: EWS
fig,axes=plt.subplots(1,3,figsize=(13,4))
colors=[GREEN,AMBER,RED]
axes[0].bar(ews_o['warning_category'],ews_o['count'],color=colors); axes[0].set_title('Pool Size',fontweight='bold')
axes[1].bar(ews_o['warning_category'],ews_o['default_rate']*100,color=colors)
axes[1].set_title('Default Rate by EWS',fontweight='bold'); axes[1].yaxis.set_major_formatter(mtick.PercentFormatter())
for i,v in enumerate(ews_o['default_rate']*100): axes[1].text(i,v+.3,f'{v:.1f}%',ha='center',fontsize=10,fontweight='bold')
axes[2].bar(ews_o['warning_category'],ews_o['delinquency_rate']*100,color=colors)
axes[2].set_title('Delinquency Rate by EWS',fontweight='bold'); axes[2].yaxis.set_major_formatter(mtick.PercentFormatter())
fig.suptitle('Early Warning Signal Framework (No Target Leakage)',fontweight='bold',fontsize=14)
plt.tight_layout(); plt.savefig(CHART_DIR/'10_early_warning.png',bbox_inches='tight'); plt.close()

# ── Modeling (leak-free features only) ───────────────────────────────────────
print("Training models (leak-free features)...")
# ONLY use features available BEFORE or DURING monitoring — NOT outcomes
model_features = ['loan_amount','interest_rate','tenure_months','credit_score','monthly_income',
    'age','existing_customer','thin_file','bureau_history_months',
    'cash_flow_volatility','spending_shock_flag','cf_volatility_score','income_to_emi',
    'cac','approval_turnaround_hours','early_warning_score']
# Encode categoricals
for col in ['employment_type','product_type','origination_risk_grade']:
    le = LabelEncoder(); df[f'{col}_enc'] = le.fit_transform(df[col])
    model_features.append(f'{col}_enc')

X = df[model_features].fillna(0); y = df['default_flag']
X_tr,X_te,y_tr,y_te = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
sc = StandardScaler(); X_tr_s=sc.fit_transform(X_tr); X_te_s=sc.transform(X_te)

lr = LogisticRegression(max_iter=500,class_weight='balanced',random_state=42)
lr.fit(X_tr_s,y_tr); lr_auc = roc_auc_score(y_te,lr.predict_proba(X_te_s)[:,1])

rf = RandomForestClassifier(n_estimators=200,class_weight='balanced',random_state=42,n_jobs=-1,max_depth=10)
rf.fit(X_tr,y_tr); rf_auc = roc_auc_score(y_te,rf.predict_proba(X_te)[:,1])

print(f"  LR AUC:  {lr_auc:.3f}")
print(f"  RF AUC:  {rf_auc:.3f}")

# Chart 11-12
fig,ax=plt.subplots(figsize=(8,6))
fi=pd.Series(rf.feature_importances_,index=model_features).sort_values(ascending=True).tail(15)
fi.plot.barh(ax=ax,color=NAVY); ax.set_title(f'RF Feature Importances (AUC={rf_auc:.3f})',fontweight='bold')
plt.tight_layout(); plt.savefig(CHART_DIR/'11_model_performance.png',bbox_inches='tight'); plt.close()

fig,ax=plt.subplots(figsize=(5,4))
cm=confusion_matrix(y_te,rf.predict(X_te))
ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=['No Default','Default']).plot(ax=ax,colorbar=False,cmap='Blues')
ax.set_title(f'RF Confusion Matrix (AUC={rf_auc:.3f})',fontweight='bold')
plt.tight_layout(); plt.savefig(CHART_DIR/'12_confusion_matrix.png',bbox_inches='tight'); plt.close()

# ── Policy simulation ────────────────────────────────────────────────────────
print("Policy simulation...")
def kpis(d,label):
    return {'scenario':label,'total_loans':len(d),
        'approval_rate':len(d)/len(df),
        'default_rate':d['default_flag'].mean(),
        'delinquency_rate':d['delinquency_flag'].mean(),
        'avg_yield':d['interest_rate'].mean()/100,
        'expected_credit_loss':d['expected_loss'].sum(),
        'interest_income':d['total_interest_income'].sum(),
        'risk_adjusted_margin':d['risk_adjusted_margin'].mean(),
        'net_portfolio_value':d['total_interest_income'].sum()-d['expected_loss'].sum()-d['cac'].sum(),
        'red_pool_pct':(d['warning_category']=='Red').mean(),
        'amber_pool_pct':(d['warning_category']=='Amber').mean()}

base = kpis(df,'Baseline')
ds = df.copy()
# Policy 1: Reject negative-RAM high-risk
rej = (ds['segment_name']=='High-risk Acquired')&(ds['risk_adjusted_margin']<0)
dp = ds[~rej].copy(); n_rej = rej.sum()
# Policy 2: +200bps for C/D
mask_cd = dp['credit_grade'].isin(['C','D'])
dp.loc[mask_cd,'interest_rate'] += 2.0
dp.loc[mask_cd,'total_interest_income'] *= 1.08
dp.loc[mask_cd,'risk_adjusted_margin'] = (dp.loc[mask_cd,'total_interest_income']-dp.loc[mask_cd,'expected_loss'])/dp.loc[mask_cd,'loan_amount']
# Policy 3: Tenure reduction for volatile
vm = dp['cf_volatility_score']>0.5
dp.loc[vm,'tenure_months'] = (dp.loc[vm,'tenure_months']*.7).round().astype(int)
# Policy 4: CAC savings
cac_sav = dp.loc[dp['acquisition_channel']=='DSA/Agent','cac'].sum()*.30
# Policy 5: Amber intervention
am = dp['warning_category']=='Amber'
dp.loc[am,'default_flag'] = dp.loc[am,'default_flag']*np.random.choice([0,1],p=[.12,.88],size=am.sum())
dp['expected_loss'] = (dp['loan_amount']*(1-dp['repayment_ratio'])).round(0)

post = kpis(dp,'Post-Policy')
post['net_portfolio_value'] += cac_sav
impact_df = pd.DataFrame([base,post])
impact_df.to_csv(OUTPUT_DIR/'policy_impact_summary.csv',index=False)

print(f"  Rejected: {n_rej:,}")
print(f"  Default: {base['default_rate']:.2%} → {post['default_rate']:.2%}")
print(f"  Delinquency: {base['delinquency_rate']:.2%} → {post['delinquency_rate']:.2%}")
print(f"  RAM: {base['risk_adjusted_margin']:.2%} → {post['risk_adjusted_margin']:.2%}")
print(f"  NPV: ₹{base['net_portfolio_value']/1e7:.1f}Cr → ₹{post['net_portfolio_value']/1e7:.1f}Cr")

# Chart 13: Policy impact
metrics = ['default_rate','delinquency_rate','risk_adjusted_margin','approval_rate']
labels = ['Default Rate\n(90+ DPD)','Delinquency Rate\n(30+ DPD)','Risk-Adj Margin','Approval Rate']
fig,ax=plt.subplots(figsize=(10,5))
x=np.arange(len(labels)); w=.35
ax.bar(x-w/2,[base[m]*100 for m in metrics],w,label='Baseline',color=GRAY,alpha=.85)
ax.bar(x+w/2,[post[m]*100 for m in metrics],w,label='Post-Policy',color=TEAL,alpha=.85)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel('%')
ax.set_title('Policy Impact: Before vs After',fontweight='bold'); ax.legend()
plt.tight_layout(); plt.savefig(CHART_DIR/'13_policy_impact.png',bbox_inches='tight'); plt.close()

# ── Leadership KPIs ──────────────────────────────────────────────────────────
print("Leadership KPIs...")
df['origination_date'] = pd.to_datetime(df['origination_date'])
mk = df.groupby(df['origination_date'].dt.to_period('M')).agg(
    origination_volume=('loan_amount','sum'),loan_count=('loan_id','count'),
    default_rate=('default_flag','mean'),delinquency_rate=('delinquency_flag','mean'),
    avg_yield=('interest_rate','mean'),risk_adjusted_margin=('risk_adjusted_margin','mean'),
    avg_cac=('cac','mean'),red_pool_pct=('warning_category',lambda x:(x=='Red').mean()),
    amber_pool_pct=('warning_category',lambda x:(x=='Amber').mean()),
    expected_credit_loss=('expected_loss','sum'),collection_efficiency=('repayment_ratio','mean'),
).reset_index()
mk.columns.name=None; mk['origination_date']=mk['origination_date'].astype(str)
mk.to_csv(OUTPUT_DIR/'leadership_kpi_summary.csv',index=False)

# Chart 14: Dashboard
fig,axes=plt.subplots(2,2,figsize=(13,8)); x=range(len(mk))
axes[0,0].plot(x,mk['default_rate']*100,color=RED,lw=2); axes[0,0].set_title('Monthly Default Rate (90+ DPD)',fontweight='bold')
axes[0,0].yaxis.set_major_formatter(mtick.PercentFormatter())
axes[0,1].plot(x,mk['delinquency_rate']*100,color=AMBER,lw=2); axes[0,1].set_title('Monthly Delinquency Rate (30+ DPD)',fontweight='bold')
axes[0,1].yaxis.set_major_formatter(mtick.PercentFormatter())
axes[1,0].plot(x,mk['red_pool_pct']*100,color=RED,lw=2,label='Red'); axes[1,0].plot(x,mk['amber_pool_pct']*100,color=AMBER,lw=2,label='Amber')
axes[1,0].set_title('EWS Pool Size',fontweight='bold'); axes[1,0].legend()
axes[1,1].bar(x,mk['origination_volume']/1e6,color=NAVY,alpha=.8); axes[1,1].set_title('Origination Volume (₹M)',fontweight='bold')
for a in axes.flat: a.set_xticks(list(x)[::4]); a.set_xticklabels(mk['origination_date'].values[::4],rotation=45,ha='right',fontsize=7)
fig.suptitle('Leadership KPI Dashboard',fontweight='bold',fontsize=15)
plt.tight_layout(); plt.savefig(CHART_DIR/'14_leadership_dashboard.png',bbox_inches='tight'); plt.close()

# ── Summary ──────────────────────────────────────────────────────────────────
print(f"\n{'='*55}\nPIPELINE COMPLETE")
print(f"  Charts: {len(list(CHART_DIR.glob('*.png')))} PNGs")
print(f"  Default rate: {base['default_rate']:.2%} → {post['default_rate']:.2%} ({(base['default_rate']-post['default_rate'])/base['default_rate']:.1%} reduction)")
print(f"  Delinquency:  {base['delinquency_rate']:.2%} → {post['delinquency_rate']:.2%}")
print(f"  RAM:          {base['risk_adjusted_margin']:.2%} → {post['risk_adjusted_margin']:.2%}")
print(f"  NPV gain:     ₹{(post['net_portfolio_value']-base['net_portfolio_value'])/1e7:.1f}Cr")
print(f"  LR AUC={lr_auc:.3f}  RF AUC={rf_auc:.3f}")
