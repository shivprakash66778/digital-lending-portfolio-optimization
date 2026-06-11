"""
Digital Lending Portfolio Optimization — Synthetic Dataset Generator
====================================================================
Generates ~30,000 loan-level records across 6 CSV files.

Key fix (v3): delinquency_flag (max_dpd>=30) is SEPARATE from default_flag (max_dpd>=90).
Non-default loans can still hit 30-60 DPD, making delinquency_rate >> default_rate.

Usage: python src/generate_synthetic_data.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from datetime import datetime, timedelta
import warnings; warnings.filterwarnings('ignore')
np.random.seed(42)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

N_CUSTOMERS, N_LOANS = 25_000, 30_000

# ── 1. CUSTOMERS ────────────────────────────────────────────────────────────
print("Generating customers...")
customer_ids = [f"CUST_{i:06d}" for i in range(1, N_CUSTOMERS+1)]
cid2idx = {c:i for i,c in enumerate(customer_ids)}

cities = ['Mumbai','Delhi','Bangalore','Hyderabad','Chennai','Pune','Kolkata','Ahmedabad','Jaipur','Lucknow','Chandigarh','Indore','Coimbatore','Nagpur','Bhopal']
city_wts = [.15,.14,.13,.10,.08,.07,.06,.05,.04,.04,.03,.03,.03,.03,.02]
geography = np.random.choice(cities, N_CUSTOMERS, p=city_wts)
region_map = {'Mumbai':'West','Pune':'West','Ahmedabad':'West','Indore':'West','Delhi':'North','Jaipur':'North','Lucknow':'North','Chandigarh':'North','Bhopal':'North','Bangalore':'South','Hyderabad':'South','Chennai':'South','Coimbatore':'South','Kolkata':'East','Nagpur':'Central'}
region = np.array([region_map[c] for c in geography])

emp_types = ['Salaried','Self-employed','Freelancer','Gig-worker','Business-owner']
emp_wts = [.40,.20,.15,.15,.10]
employment_type = np.random.choice(emp_types, N_CUSTOMERS, p=emp_wts)

inc_p = {'Salaried':(55000,20000),'Self-employed':(45000,25000),'Freelancer':(38000,18000),'Gig-worker':(28000,10000),'Business-owner':(70000,35000)}
monthly_income = np.array([max(8000,np.random.normal(*inc_p[e])) for e in employment_type]).round(0)
age = np.random.randint(21,60,N_CUSTOMERS)
existing_cust = (np.random.random(N_CUSTOMERS)<0.35).astype(int)

def build_cs(inc,emp,a,ex):
    i_s = min(250,(inc-8000)/(120000-8000)*250)
    e_m = {'Salaried':100,'Business-owner':85,'Self-employed':65,'Freelancer':50,'Gig-worker':30}
    return int(np.clip(350+i_s+e_m.get(emp,50)+min(40,max(0,(a-21)/(55-21)*40))+(30 if ex else 0)+np.random.normal(0,30),300,900))

credit_score = np.array([build_cs(monthly_income[i],employment_type[i],age[i],existing_cust[i]) for i in range(N_CUSTOMERS)])
def s2g(s):
    if s>=750: return 'A'
    if s>=680: return 'B'
    if s>=610: return 'C'
    if s>=530: return 'D'
    return 'E'
credit_grade = np.array([s2g(s) for s in credit_score])
bureau_months = np.clip(np.random.exponential(24,N_CUSTOMERS),0,120).astype(int)
thin_file = (bureau_months<6).astype(int)
customer_since = [(datetime(2020,1,1)+timedelta(days=int(np.random.uniform(0,1500)))).strftime('%Y-%m-%d') for _ in range(N_CUSTOMERS)]

customers_df = pd.DataFrame({'customer_id':customer_ids,'age':age,'gender':np.random.choice(['Male','Female'],N_CUSTOMERS,p=[.62,.38]),
    'geography':geography,'region':region,'employment_type':employment_type,'monthly_income':monthly_income,
    'existing_customer':existing_cust,'credit_score':credit_score,'credit_grade':credit_grade,
    'bureau_history_months':bureau_months,'thin_file':thin_file,'customer_since':customer_since})

# ── 2. LOANS ────────────────────────────────────────────────────────────────
print("Generating loans...")
loan_ids = [f"LOAN_{i:06d}" for i in range(1,N_LOANS+1)]
loan_cids = np.random.choice(customer_ids,N_LOANS,replace=True)
prod_arr = np.random.choice(['Personal Loan','BNPL','SME Working Capital'],N_LOANS,p=[.55,.25,.20])

amt_cfg = {'Personal Loan':(150000,80000,20000,500000),'BNPL':(15000,8000,2000,50000),'SME Working Capital':(350000,150000,50000,1500000)}
loan_amount = np.array([float(np.clip(np.random.normal(amt_cfg[p][0],amt_cfg[p][1]),amt_cfg[p][2],amt_cfg[p][3])) for p in prod_arr]).round(-2)

ten_cfg = {'Personal Loan':(24,12,6,60),'BNPL':(6,3,3,24),'SME Working Capital':(18,8,6,48)}
tenure_months = np.array([int(np.clip(np.random.normal(ten_cfg[p][0],ten_cfg[p][1]),ten_cfg[p][2],ten_cfg[p][3])) for p in prod_arr])

grade_order = ['A','B','C','D','E']
orig_grades = []
for i in range(N_LOANS):
    g = credit_grade[cid2idx[loan_cids[i]]]
    tf = thin_file[cid2idx[loan_cids[i]]]
    if tf and np.random.random()<0.4:
        orig_grades.append(grade_order[min(4,grade_order.index(g)+1)])
    else:
        orig_grades.append(g)
orig_grade = np.array(orig_grades)

rate_map = {'A':11.5,'B':14.5,'C':17.5,'D':21.5,'E':26.0}
rate_sp = {'Personal Loan':0,'BNPL':3.0,'SME Working Capital':-1.0}
interest_rate = np.array([round(rate_map[orig_grade[i]]+rate_sp[prod_arr[i]]+np.random.normal(0,1.2),1) for i in range(N_LOANS)]).clip(8,35)
emi_amount = (loan_amount*(interest_rate/100/12)/(1-(1+interest_rate/100/12)**(-tenure_months))).round(0)
orig_date = np.array([(datetime(2023,1,1)+timedelta(days=int(np.random.uniform(0,900)))).strftime('%Y-%m-%d') for _ in range(N_LOANS)])

loans_df = pd.DataFrame({'loan_id':loan_ids,'customer_id':loan_cids,'product_type':prod_arr,
    'loan_amount':loan_amount,'interest_rate':interest_rate,'tenure_months':tenure_months,
    'emi_amount':emi_amount,'origination_date':orig_date,
    'credit_grade':[credit_grade[cid2idx[c]] for c in loan_cids],'origination_risk_grade':orig_grade})

# ── 3. REPAYMENTS (delinquency ≠ default) ────────────────────────────────
print("Generating repayments...")
default_probs = {'A':0.010,'B':0.025,'C':0.055,'D':0.085,'E':0.115}
prod_def_mult = {'Personal Loan':1.0,'BNPL':1.15,'SME Working Capital':1.20}

# Delinquency probability (30+ DPD) is HIGHER than default prob
delinq_probs = {'A':0.05,'B':0.12,'C':0.22,'D':0.35,'E':0.50}
prod_delinq_mult = {'Personal Loan':1.0,'BNPL':1.3,'SME Working Capital':1.15}

rows = []
loan_status_arr, default_flag_arr = [], []

for i in range(N_LOANS):
    ci = cid2idx[loan_cids[i]]
    grade = orig_grade[i]
    product = prod_arr[i]
    tenor = int(tenure_months[i])

    # Default (90+ DPD)
    dp = min(0.40, default_probs.get(grade,0.08)*prod_def_mult[product])
    is_default = np.random.random() < dp
    default_month = int(np.random.uniform(max(1,tenor//3),tenor)) if is_default else None

    # Delinquency for non-defaulting loans (30-60 DPD occasionally)
    dq = min(0.70, delinq_probs.get(grade,0.20)*prod_delinq_mult[product])
    is_delinq_loan = (not is_default) and (np.random.random() < dq)
    delinq_months = set()
    if is_delinq_loan:
        n_delinq = max(1, int(np.random.exponential(1.5)))
        delinq_months = set(np.random.choice(range(1,tenor+1), min(n_delinq, tenor), replace=False))

    loan_status = 'Default' if is_default else ('Active' if np.random.random()<0.3 else 'Closed')
    loan_status_arr.append(loan_status)
    default_flag_arr.append(1 if is_default else 0)

    orig = datetime.strptime(orig_date[i],'%Y-%m-%d')
    for m in range(1, tenor+1):
        due = orig + timedelta(days=30*m)
        amt_due = float(emi_amount[i])

        if is_default and m >= default_month:
            dpd = min(180, 90+(m-default_month)*30+np.random.randint(0,15))
            amt_paid = 0.0; status = 'Missed'
        elif m in delinq_months:
            # Delinquent but NOT default: DPD 30-60
            dpd = np.random.choice([30,35,40,45,50,55,60],p=[.25,.15,.15,.15,.10,.10,.10])
            amt_paid = round(amt_due*np.random.uniform(0.4,0.85),0); status = 'Partial'
        else:
            r = np.random.random()
            if r < 0.80:
                dpd=0; amt_paid=amt_due; status='On-Time'
            elif r < 0.92:
                dpd=np.random.choice([1,3,5,8,12],p=[.35,.25,.20,.12,.08])
                amt_paid=amt_due; status='Late'
            elif r < 0.97:
                dpd=np.random.choice([5,10,15,20],p=[.40,.30,.20,.10])
                amt_paid=round(amt_due*np.random.uniform(0.5,0.9),0); status='Partial'
            else:
                dpd=np.random.choice([1,5,8],p=[.50,.30,.20])
                amt_paid=0.0; status='Missed'

        rows.append({'repayment_id':f"REP_{len(rows)+1:07d}",'loan_id':loan_ids[i],'emi_number':m,
            'due_date':due.strftime('%Y-%m-%d'),
            'payment_date':(due+timedelta(days=int(dpd))).strftime('%Y-%m-%d') if dpd>0 and amt_paid>0 else None,
            'amount_due':amt_due,'amount_paid':amt_paid,'dpd':dpd,'payment_status':status})

repayments_df = pd.DataFrame(rows)
loans_df['loan_status'] = loan_status_arr
loans_df['default_flag'] = default_flag_arr

# ── 4. BEHAVIORAL SIGNALS ────────────────────────────────────────────────
print("Generating behavioral signals...")
beh = []
for i in range(N_LOANS):
    ci = cid2idx[loan_cids[i]]
    emp = employment_type[ci]; inc = monthly_income[ci]
    is_def = default_flag_arr[i]; product = prod_arr[i]
    bv = {'Salaried':.15,'Business-owner':.30,'Self-employed':.28,'Freelancer':.42,'Gig-worker':.52}[emp]
    if product=='SME Working Capital': bv+=.12
    if is_def: bv+=.18
    avg_bal = float(np.clip(np.random.normal(inc*.6,inc*.25),1000,inc*3))
    bal_vol = float(np.clip(np.random.normal(bv,.07),.04,.92))
    cf_con  = float(np.clip(1-bal_vol+np.random.normal(0,.04),.1,1.0))
    shock   = int(np.random.random()<(.08+.12*is_def+.08*(emp=='Gig-worker')))
    dig     = float(np.clip(np.random.beta(3,2)-.08*is_def,0,1))
    beh.append({'loan_id':loan_ids[i],'avg_monthly_balance':round(avg_bal,0),
        'cash_flow_volatility':round(bal_vol,3),'cash_flow_consistency':round(cf_con,3),
        'spending_shock_flag':shock,'digital_engagement_score':round(dig,3)})
behavioral_df = pd.DataFrame(beh)

# ── 5. ACQUISITION CHANNELS ──────────────────────────────────────────────
print("Generating acquisition channels...")
ch_cfg = {'Referral':(.102,287,12),'Direct App':(.099,311,10),'Organic Search':(.116,546,16),
    'Social Media':(.118,798,20),'Aggregator':(.140,1190,24),'Paid Digital':(.221,1269,18),'DSA/Agent':(.203,1651,36)}
ch_n = list(ch_cfg.keys()); ch_w = [v[0] for v in ch_cfg.values()]; ch_w = [w/sum(ch_w) for w in ch_w]
channels = np.random.choice(ch_n, N_LOANS, p=ch_w)
acq = []
for i,ch in enumerate(channels):
    c = ch_cfg[ch]
    acq.append({'loan_id':loan_ids[i],'acquisition_channel':ch,
        'cac':int(max(50,c[1]+np.random.normal(0,c[1]*.18))),
        'approval_turnaround_hours':max(1,int(c[2]+np.random.normal(0,c[2]*.25)))})
acquisition_df = pd.DataFrame(acq)

# ── 6. FINAL MODELING DATASET ────────────────────────────────────────────
print("Building final modeling dataset...")
ra = repayments_df.groupby('loan_id').agg(
    max_dpd=('dpd','max'),avg_dpd=('dpd','mean'),
    total_amount_paid=('amount_paid','sum'),total_amount_due=('amount_due','sum'),
    on_time_count=('payment_status',lambda x:(x=='On-Time').sum()),
    late_count=('payment_status',lambda x:(x=='Late').sum()),
    partial_count=('payment_status',lambda x:(x=='Partial').sum()),
    missed_count=('payment_status',lambda x:(x=='Missed').sum()),
    total_payments=('payment_status','count'),
).reset_index()

ra['repayment_ratio'] = (ra['total_amount_paid']/ra['total_amount_due']).round(3).clip(0,1)
ra['partial_payment_ratio'] = (ra['partial_count']/ra['total_payments']).round(3)
# KEY FIX: separate flags
ra['delinquency_flag'] = (ra['max_dpd']>=30).astype(int)  # 30+ DPD ever

f = (loans_df.merge(customers_df[['customer_id','age','gender','geography','region','employment_type','monthly_income','existing_customer','credit_score','bureau_history_months','thin_file']],on='customer_id')
    .merge(ra[['loan_id','max_dpd','avg_dpd','repayment_ratio','partial_payment_ratio','delinquency_flag','total_amount_paid','total_amount_due','on_time_count','late_count','partial_count','missed_count','total_payments']],on='loan_id')
    .merge(behavioral_df,on='loan_id').merge(acquisition_df,on='loan_id'))

# Engineered features
f['dpd'] = f['max_dpd']
f['dpd_bucket'] = f['max_dpd'].apply(lambda d:'0 DPD' if d==0 else '1-29 DPD' if d<30 else '30-59 DPD' if d<60 else '60-89 DPD' if d<90 else '90+ DPD')
f['payment_discipline_score'] = (f['on_time_count']/f['total_payments']).round(3)
f['cf_volatility_score'] = (f['cash_flow_volatility']*.6+(1-f['cash_flow_consistency'])*.4).round(3)
f['income_to_emi'] = (f['monthly_income']/f['emi_amount']).round(2)
f['total_interest_income'] = (f['emi_amount']*f['tenure_months']-f['loan_amount']).round(0)
f['expected_loss'] = (f['loan_amount']*(1-f['repayment_ratio'])).round(0)
mrev = f['total_interest_income']/f['tenure_months']
f['customer_value_proxy'] = (mrev*f['tenure_months']/12*f['repayment_ratio']).round(0)
f['clv_proxy'] = f['customer_value_proxy']
f['net_revenue'] = (f['total_interest_income']-f['expected_loss']-f['cac']).round(0)
f['risk_adjusted_margin'] = np.where(f['loan_amount']>0,((f['total_interest_income']-f['expected_loss'])/f['loan_amount']).round(4),0.0)
f['cac_payback_months'] = np.where(mrev>0,(f['cac']/mrev).round(1),np.nan)
f['approval_turnaround_bucket'] = pd.cut(f['approval_turnaround_hours'],bins=[0,12,24,48,999],labels=['Instant','Same-Day','Next-Day','Slow'])
f['cohort_month'] = pd.to_datetime(f['origination_date']).dt.to_period('M').astype(str)

f['credit_risk_score'] = ((1-f['repayment_ratio'])*.40+f['partial_payment_ratio']*.20+(f['max_dpd'].clip(0,90)/90)*.20+(1-f['payment_discipline_score'])*.20).round(3)

# EWS: NO leakage - uses only leading indicators, NOT delinquency_flag/default_flag/max_dpd>=90
f['ews_partial'] = (f['partial_payment_ratio']>0.10).astype(int)
f['ews_volatility'] = (f['cf_volatility_score']>0.45).astype(int)
f['ews_shock'] = f['spending_shock_flag']
f['ews_leverage'] = (f['income_to_emi']<3).astype(int)
f['ews_low_discipline'] = (f['payment_discipline_score']<0.70).astype(int)
f['early_warning_score'] = f['ews_partial']+f['ews_volatility']+f['ews_shock']+f['ews_leverage']+f['ews_low_discipline']
f['warning_category'] = pd.cut(f['early_warning_score'],bins=[-1,1,3,5],labels=['Green','Amber','Red'])

# Segment
def assign_seg(row):
    g = row['origination_risk_grade']; p = row['product_type']
    if g in ('A','B') and row['credit_risk_score']<0.35 and row['clv_proxy']>0: return 'Prime Profitable'
    if p=='BNPL' and row['delinquency_flag']==1: return 'BNPL Early Stress'
    if p=='SME Working Capital' and row['cf_volatility_score']>0.5: return 'Volatile Cashflow SME'
    if row['thin_file']==1: return 'Thin-file Watchlist'
    if g in ('D','E') and row['cac']>1200: return 'High-risk Acquired'
    if g in ('B','C') and row['net_revenue']>0: return 'Growth Stable'
    return 'Other / Standard Portfolio'
f['segment_name'] = f.apply(assign_seg,axis=1)

# Save
print("\nSaving...")
customers_df.to_csv(DATA_DIR/'customers.csv',index=False)
loans_df.to_csv(DATA_DIR/'loans.csv',index=False)
repayments_df.to_csv(DATA_DIR/'repayments.csv',index=False)
behavioral_df.to_csv(DATA_DIR/'behavioral_signals.csv',index=False)
acquisition_df.to_csv(DATA_DIR/'acquisition_channels.csv',index=False)
f.to_csv(DATA_DIR/'final_modeling_dataset.csv',index=False)

print(f"\n=== Summary ===")
print(f"Loans: {len(f):,}  Columns: {f.shape[1]}")
print(f"Default rate (90+ DPD): {f['default_flag'].mean():.2%}")
print(f"Delinquency rate (30+ DPD): {f['delinquency_flag'].mean():.2%}")
print(f"Green/Amber/Red: {(f['warning_category']=='Green').mean():.1%} / {(f['warning_category']=='Amber').mean():.1%} / {(f['warning_category']=='Red').mean():.1%}")
ews = f.groupby('warning_category')['default_flag'].agg(['count','mean']).reindex(['Green','Amber','Red'])
for cat,row in ews.iterrows():
    print(f"  {cat}: {row['count']:,.0f} loans, default rate = {row['mean']:.2%}")
seg = f['segment_name'].value_counts()
for s,c in seg.items(): print(f"  {s:<40} {c:>6,} ({c/len(f):.1%})")
print(f"  TOTAL: {seg.sum():,}",("✓" if seg.sum()==len(f) else "MISMATCH"))
print(f"Files saved to: {DATA_DIR}")
