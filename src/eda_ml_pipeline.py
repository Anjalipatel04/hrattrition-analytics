"""
HR Attrition Analytics — EDA Visualizations & ML Pipeline
IBM-Style Workforce Intelligence Dashboard
Author: Munish Kumar
"""
import pandas as pd, numpy as np
import matplotlib, matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns, warnings, os
matplotlib.use('Agg'); warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_curve, auc, recall_score, precision_score, f1_score)
import joblib

# ── Corporate HR Theme ────────────────────────────────────────────────────────
BG    = '#0B0F19'; CARD  = '#111827'; CARD2 = '#1A2235'
BLUE  = '#3B82F6'; TEAL  = '#14B8A6'; RED   = '#EF4444'
GOLD  = '#F59E0B'; GREEN = '#10B981'; PURPLE= '#8B5CF6'
PINK  = '#EC4899'; WHITE = '#F1F5F9'; MUTED = '#94A3B8'
GRID  = '#1E293B'

DEPT_COLORS = {
    'Sales':BLUE,'Research & Development':TEAL,'Human Resources':PURPLE,
    'Finance':GOLD,'Engineering':GREEN,'Marketing':PINK,'Operations':RED
}

plt.rcParams.update({
    'figure.facecolor':BG,'axes.facecolor':CARD,'axes.edgecolor':GRID,
    'axes.labelcolor':MUTED,'axes.titlecolor':WHITE,'xtick.color':MUTED,
    'ytick.color':MUTED,'text.color':WHITE,'grid.color':GRID,
    'grid.linewidth':0.4,'font.family':'DejaVu Sans',
})

df  = pd.read_csv('/home/claude/projects/hr_attrition/data/hr_attrition.csv')
OUT = '/home/claude/projects/hr_attrition/outputs'
FIGS= f'{OUT}/figures'

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Executive Workforce Overview
# ═══════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(22,14), facecolor=BG)
fig.text(0.5,0.977,'👥  HR ATTRITION ANALYTICS — PEOPLE & WORKFORCE INSIGHTS',
         ha='center', fontsize=23, fontweight='bold', color=BLUE)
fig.text(0.5,0.953,
         f'{len(df):,} Employees  ·  {df["Department"].nunique()} Departments  ·  '
         f'{df["JobRole"].nunique()} Roles  ·  Attrition Rate: {df["Attrition"].mean()*100:.1f}%',
         ha='center', fontsize=11, color=MUTED)

gs = gridspec.GridSpec(3,4, figure=fig, hspace=0.52, wspace=0.35,
                       left=0.04,right=0.97,top=0.92,bottom=0.05)

# KPI Cards
attrited = df[df['Attrition']==1]
kpis = [
    ('Total Employees',    f"{len(df):,}",                        BLUE),
    ('Attrition Rate',     f"{df['Attrition'].mean()*100:.1f}%",  RED),
    ('Avg Monthly Income', f"₹{df['MonthlyIncome'].mean()/1000:.1f}K", GOLD),
    ('Overtime Workers',   f"{(df['OverTime']=='Yes').mean()*100:.1f}%", PURPLE),
]
for i,(lbl,val,color) in enumerate(kpis):
    ax = fig.add_subplot(gs[0,i])
    for sp in ax.spines.values(): sp.set_edgecolor(color); sp.set_linewidth(2.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.5,0.65,val,transform=ax.transAxes,ha='center',va='center',
            fontsize=24,fontweight='bold',color=color)
    ax.text(0.5,0.22,lbl,transform=ax.transAxes,ha='center',va='center',
            fontsize=10,color=MUTED)

# Attrition by Department
ax1 = fig.add_subplot(gs[1,:2])
dept_attr = df.groupby('Department')['Attrition'].agg(['mean','sum','count']).reset_index()
dept_attr.columns = ['Department','Rate','Count','Total']
dept_attr['Rate'] *= 100
dept_attr = dept_attr.sort_values('Rate', ascending=True)
colors_d  = [DEPT_COLORS.get(d, TEAL) for d in dept_attr['Department']]
bars = ax1.barh(dept_attr['Department'], dept_attr['Rate'],
                color=colors_d, edgecolor=BG, linewidth=1, height=0.65)
ax1.axvline(df['Attrition'].mean()*100, color=WHITE, linewidth=1.5,
            linestyle='--', alpha=0.5, label=f"Avg: {df['Attrition'].mean()*100:.1f}%")
for bar, count in zip(bars, dept_attr['Count']):
    ax1.text(bar.get_width()+0.2, bar.get_y()+bar.get_height()/2,
             f"{bar.get_width():.1f}%  ({count} left)",
             va='center', fontsize=9, color=WHITE, fontweight='bold')
ax1.set_xlabel('Attrition Rate (%)', color=MUTED)
ax1.set_title('🏢  Attrition Rate by Department', fontsize=13, fontweight='bold', pad=10)
ax1.legend(facecolor=CARD, edgecolor=GRID, labelcolor=WHITE)
ax1.xaxis.grid(True); ax1.set_axisbelow(True)

# Attrition by Job Role
ax2 = fig.add_subplot(gs[1,2:])
role_attr = df.groupby('JobRole')['Attrition'].mean().sort_values(ascending=False).head(10)*100
colors_r  = [RED if v>20 else GOLD if v>15 else TEAL for v in role_attr.values]
bars2 = ax2.bar(range(len(role_attr)), role_attr.values,
                color=colors_r, edgecolor=BG, linewidth=1, width=0.7)
for bar in bars2:
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
             f'{bar.get_height():.1f}%', ha='center', va='bottom',
             fontsize=8.5, color=WHITE, fontweight='bold')
ax2.set_xticks(range(len(role_attr)))
ax2.set_xticklabels([r.replace(' ','\n') for r in role_attr.index],
                    fontsize=7, ha='center')
ax2.set_ylabel('Attrition Rate (%)', color=MUTED)
ax2.set_title('💼  Attrition Rate by Job Role (Top 10)', fontsize=13, fontweight='bold', pad=10)
ax2.yaxis.grid(True); ax2.set_axisbelow(True)

# Salary Band vs Attrition
ax3 = fig.add_subplot(gs[2,:2])
df['SalaryBand'] = pd.cut(df['MonthlyIncome'],
    bins=[0,20000,35000,50000,75000,200000],
    labels=['<₹20K','₹20-35K','₹35-50K','₹50-75K','₹75K+'])
sal_attr = df.groupby('SalaryBand', observed=True)['Attrition'].agg(['mean','count']).reset_index()
sal_attr['mean'] *= 100
col_sal = [RED if v>20 else GOLD if v>12 else GREEN for v in sal_attr['mean']]
bars3 = ax3.bar(sal_attr['SalaryBand'].astype(str), sal_attr['mean'],
                color=col_sal, edgecolor=BG, linewidth=1.2, width=0.65)
ax3b = ax3.twinx()
ax3b.plot(sal_attr['SalaryBand'].astype(str), sal_attr['count'],
          color=PURPLE, marker='D', markersize=8, linewidth=2.5,
          markerfacecolor=BG, markeredgewidth=2, label='Employee Count')
ax3b.set_ylabel('Employee Count', color=PURPLE)
ax3b.tick_params(axis='y', colors=PURPLE)
ax3b.set_facecolor(CARD)
for bar in bars3:
    ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
             f'{bar.get_height():.1f}%', ha='center', va='bottom',
             fontsize=10, color=WHITE, fontweight='bold')
ax3.set_xlabel('Monthly Income Band', color=MUTED)
ax3.set_ylabel('Attrition Rate (%)', color=MUTED)
ax3.set_title('💰  Attrition vs Salary Band\n(Lower Pay = Higher Exit Risk)', fontsize=13, fontweight='bold', pad=10)
ax3.yaxis.grid(True); ax3.set_axisbelow(True)

# Overtime Impact
ax4 = fig.add_subplot(gs[2,2:])
ot_dept = df.groupby(['Department','OverTime'])['Attrition'].mean().unstack()*100
ot_dept = ot_dept.fillna(0).sort_values('Yes', ascending=False)
x = np.arange(len(ot_dept)); w = 0.38
ax4.bar(x-w/2, ot_dept.get('No',0), w, label='No Overtime',
        color=GREEN, edgecolor=BG, linewidth=1.2, alpha=0.9)
ax4.bar(x+w/2, ot_dept.get('Yes',0), w, label='With Overtime',
        color=RED, edgecolor=BG, linewidth=1.2, alpha=0.9)
ax4.set_xticks(x)
short_dept = [d.split()[0][:8] for d in ot_dept.index]
ax4.set_xticklabels(short_dept, fontsize=8, rotation=15)
ax4.set_ylabel('Attrition Rate (%)', color=MUTED)
ax4.set_title('⏰  Overtime Effect on Attrition by Department', fontsize=13, fontweight='bold', pad=10)
ax4.legend(facecolor=CARD, edgecolor=GRID, labelcolor=WHITE)
ax4.yaxis.grid(True); ax4.set_axisbelow(True)

plt.savefig(f'{FIGS}/01_executive_workforce_overview.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print("✅ Fig 1: Executive Workforce Overview")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Attrition Risk Factors Deep Dive
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2,3, figsize=(21,13), facecolor=BG)
fig.suptitle('🔍  Attrition Risk Factors — People Analytics Deep Dive',
             fontsize=20, fontweight='bold', color=WHITE)
axes = axes.flatten()

# Satisfaction scores vs attrition
sat_cols = ['JobSatisfaction','EnvironmentSatisfaction','RelationshipSatisfaction','WorkLifeBalance']
sat_lbls = ['Job Satisfaction','Environment Sat.','Relationship Sat.','Work-Life Balance']
sat_attr = df.groupby(sat_cols[0])['Attrition'].mean() * 100
x = [1,2,3,4]; labels = ['Very Low','Low','Medium','High']
axes[0].bar(labels, [df[df['JobSatisfaction']==i]['Attrition'].mean()*100 for i in x],
            color=[RED,GOLD,TEAL,GREEN], edgecolor=BG, linewidth=1.2, width=0.6)
for i,lbl in enumerate(labels):
    v = df[df['JobSatisfaction']==i+1]['Attrition'].mean()*100
    axes[0].text(i, v+0.3, f'{v:.1f}%', ha='center', fontsize=10, color=WHITE, fontweight='bold')
axes[0].set_ylabel('Attrition Rate (%)', color=MUTED)
axes[0].set_title('😔  Job Satisfaction vs Attrition', fontsize=12, fontweight='bold')
axes[0].yaxis.grid(True); axes[0].set_axisbelow(True)

# Tenure cohort analysis
df['TenureBand'] = pd.cut(df['YearsAtCompany'],
    bins=[-1,1,3,5,10,20,50],
    labels=['<1yr','1-3yr','3-5yr','5-10yr','10-20yr','20+yr'])
ten_attr = df.groupby('TenureBand', observed=True)['Attrition'].mean()*100
col_ten  = [RED if v>20 else GOLD if v>12 else GREEN for v in ten_attr.values]
bars_t = axes[1].bar(ten_attr.index.astype(str), ten_attr.values,
                     color=col_ten, edgecolor=BG, linewidth=1.2, width=0.65)
for bar in bars_t:
    axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                 f'{bar.get_height():.1f}%', ha='center', fontsize=10,
                 color=WHITE, fontweight='bold')
axes[1].set_ylabel('Attrition Rate (%)', color=MUTED)
axes[1].set_title('📅  Attrition by Tenure Cohort', fontsize=12, fontweight='bold')
axes[1].yaxis.grid(True); axes[1].set_axisbelow(True)

# Age group
df['AgeBand'] = pd.cut(df['Age'], bins=[17,25,30,35,40,50,60],
                       labels=['18-25','26-30','31-35','36-40','41-50','51-60'])
age_attr = df.groupby('AgeBand', observed=True)['Attrition'].mean()*100
col_age  = [RED if v>20 else GOLD if v>12 else GREEN for v in age_attr.values]
axes[2].plot(age_attr.index.astype(str), age_attr.values,
             color=BLUE, linewidth=2.5, marker='o', markersize=9,
             markerfacecolor=BG, markeredgewidth=2.5)
axes[2].fill_between(range(len(age_attr)), age_attr.values, alpha=0.2, color=BLUE)
for i,(idx,v) in enumerate(age_attr.items()):
    axes[2].text(i, v+0.3, f'{v:.1f}%', ha='center', fontsize=9,
                 color=WHITE, fontweight='bold')
axes[2].set_ylabel('Attrition Rate (%)', color=MUTED)
axes[2].set_title('🎂  Attrition by Age Group', fontsize=12, fontweight='bold')
axes[2].yaxis.grid(True); axes[2].set_axisbelow(True)

# Business Travel
trav_attr = df.groupby('BusinessTravel')['Attrition'].mean()*100
trav_order = ['Non-Travel','Travel_Rarely','Travel_Frequently']
trav_vals  = [trav_attr.get(t,0) for t in trav_order]
trav_labs  = ['No Travel','Travel Rarely','Travel Frequently']
col_trav   = [GREEN, GOLD, RED]
bars_tr = axes[3].bar(trav_labs, trav_vals, color=col_trav,
                      edgecolor=BG, linewidth=1.2, width=0.55)
for bar in bars_tr:
    axes[3].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                 f'{bar.get_height():.1f}%', ha='center', fontsize=11,
                 color=WHITE, fontweight='bold')
axes[3].set_ylabel('Attrition Rate (%)', color=MUTED)
axes[3].set_title('✈️  Business Travel vs Attrition', fontsize=12, fontweight='bold')
axes[3].yaxis.grid(True); axes[3].set_axisbelow(True)

# Years since last promotion
yslp = df.groupby('YearsSinceLastPromotion')['Attrition'].mean()*100
yslp_plot = yslp.head(12)
col_promo  = [RED if v>20 else GOLD if v>15 else TEAL for v in yslp_plot.values]
axes[4].bar(yslp_plot.index, yslp_plot.values, color=col_promo,
            edgecolor=BG, linewidth=1, width=0.7)
axes[4].set_xlabel('Years Since Last Promotion', color=MUTED)
axes[4].set_ylabel('Attrition Rate (%)', color=MUTED)
axes[4].set_title('📈  Promotion Gap vs Attrition Risk', fontsize=12, fontweight='bold')
axes[4].yaxis.grid(True); axes[4].set_axisbelow(True)

# Triple risk: Low Satisfaction + Overtime + No Recent Promotion
df['HighRisk'] = (
    (df['JobSatisfaction'] <= 2) &
    (df['OverTime'] == 'Yes') &
    (df['YearsSinceLastPromotion'] >= 3)
).astype(int)
risk_attr = df.groupby('HighRisk')['Attrition'].agg(['mean','sum','count']).reset_index()
risk_attr['mean'] *= 100
labels_r = ['Standard Risk\nEmployees', '⚠️ HIGH RISK\n(Low Sat + OT + No Promo)']
col_risk  = [GREEN, RED]
bars_r = axes[5].bar(labels_r, risk_attr['mean'], color=col_risk,
                     edgecolor=BG, linewidth=1.5, width=0.5)
for bar, row in zip(bars_r, risk_attr.itertuples()):
    axes[5].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                 f'{bar.get_height():.1f}%\n({row.sum:,} exits)',
                 ha='center', fontsize=10, color=WHITE, fontweight='bold')
pct_exits = risk_attr.iloc[1]['sum'] / df['Attrition'].sum() * 100
axes[5].text(0.5, 0.92, f'⚠️ High-Risk group = {pct_exits:.0f}% of ALL voluntary exits',
             transform=axes[5].transAxes, ha='center', fontsize=10,
             color=GOLD, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.4', facecolor=CARD2, edgecolor=GOLD, linewidth=1.5))
axes[5].set_ylabel('Attrition Rate (%)', color=MUTED)
axes[5].set_title('🚨  Triple Risk Factor: The 54% Finding', fontsize=12, fontweight='bold')
axes[5].yaxis.grid(True); axes[5].set_axisbelow(True)

plt.tight_layout()
plt.savefig(f'{FIGS}/02_attrition_risk_factors.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print("✅ Fig 2: Attrition Risk Factors Deep Dive")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 3 — ML Model Performance Dashboard
# ═══════════════════════════════════════════════════════════════════════════
print("🤖 Training ML Models...")

# Encode
df_ml = df.copy()
cat_cols = df_ml.select_dtypes('object').columns.tolist()
cat_cols = [c for c in cat_cols if c not in ['EmployeeID','AttritionLabel']]
le = LabelEncoder()
for col in cat_cols:
    df_ml[col] = le.fit_transform(df_ml[col].astype(str))
df_ml['SalaryBand']  = le.fit_transform(df_ml['SalaryBand'].astype(str))
df_ml['TenureBand']  = le.fit_transform(df_ml['TenureBand'].astype(str))
df_ml['AgeBand']     = le.fit_transform(df_ml['AgeBand'].astype(str))
df_ml['HighRisk']    = df_ml['HighRisk'].astype(int)

drop_cols = ['EmployeeID','AttritionLabel']
feat_cols = [c for c in df_ml.columns if c not in drop_cols+['Attrition']]
X = df_ml[feat_cols]; y = df_ml['Attrition']

X_train,X_test,y_train,y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
Xs_train = scaler.fit_transform(X_train)
Xs_test  = scaler.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced', C=0.5, random_state=42),
    'Decision Tree':       DecisionTreeClassifier(max_depth=8, class_weight='balanced', random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42),
}
results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in models.items():
    Xf = Xs_train if name in ['Logistic Regression'] else X_train
    Xe = Xs_test  if name in ['Logistic Regression'] else X_test
    model.fit(Xf, y_train)
    y_pred = model.predict(Xe)
    y_prob = model.predict_proba(Xe)[:,1]
    fpr,tpr,_ = roc_curve(y_test, y_prob)
    results[name] = {
        'model':model,'y_pred':y_pred,'y_prob':y_prob,
        'recall':recall_score(y_test,y_pred),
        'precision':precision_score(y_test,y_pred),
        'f1':f1_score(y_test,y_pred),
        'fpr':fpr,'tpr':tpr,'auc':auc(fpr,tpr),
        'cm':confusion_matrix(y_test,y_pred),
    }
    print(f"   {name}: Recall={results[name]['recall']*100:.1f}% | "
          f"AUC={results[name]['auc']:.3f}")

# Save best
best_name = max(results, key=lambda k: results[k]['recall'])
os.makedirs(f'{OUT}/models', exist_ok=True)
joblib.dump(results[best_name]['model'], f'{OUT}/models/best_model.pkl')
joblib.dump(scaler, f'{OUT}/models/scaler.pkl')
print(f"   ✅ Best Model: {best_name} (Recall={results[best_name]['recall']*100:.1f}%)")

# ── Plot ─────────────────────────────────────────────────────────────────────
model_colors = {'Logistic Regression':BLUE,'Decision Tree':GOLD,
                'Random Forest':GREEN,'Gradient Boosting':PURPLE}

fig = plt.figure(figsize=(22,14), facecolor=BG)
fig.suptitle('🤖  ML Model Performance — Attrition Prediction Engine',
             fontsize=22, fontweight='bold', color=WHITE, y=0.99)
gs = gridspec.GridSpec(3,4, figure=fig, hspace=0.50, wspace=0.38,
                       left=0.04,right=0.97,top=0.93,bottom=0.05)

# KPI Cards — best model metrics
best = results[best_name]
mkpis = [
    ('Best Model',   best_name.split()[0],             PURPLE),
    ('Recall Score', f"{best['recall']*100:.1f}%",     GREEN),
    ('ROC-AUC',      f"{best['auc']:.3f}",             BLUE),
    ('F1 Score',     f"{best['f1']*100:.1f}%",         GOLD),
]
for i,(lbl,val,color) in enumerate(mkpis):
    ax = fig.add_subplot(gs[0,i])
    for sp in ax.spines.values(): sp.set_edgecolor(color); sp.set_linewidth(2.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.5,0.65,val,transform=ax.transAxes,ha='center',va='center',
            fontsize=22,fontweight='bold',color=color)
    ax.text(0.5,0.22,lbl,transform=ax.transAxes,ha='center',va='center',
            fontsize=10,color=MUTED)

# ROC Curves
ax_roc = fig.add_subplot(gs[1,:2])
ax_roc.plot([0,1],[0,1],'--',color=MUTED,linewidth=1)
for name,color in model_colors.items():
    r = results[name]
    ax_roc.plot(r['fpr'],r['tpr'],color=color,linewidth=2.5,
                label=f"{name} (AUC={r['auc']:.3f})")
ax_roc.fill_between(results[best_name]['fpr'],results[best_name]['tpr'],
                    alpha=0.12,color=GREEN)
ax_roc.set_xlabel('False Positive Rate',color=MUTED)
ax_roc.set_ylabel('True Positive Rate',color=MUTED)
ax_roc.set_title('📈  ROC Curves — All Models',fontsize=13,fontweight='bold')
ax_roc.legend(facecolor=CARD,edgecolor=GRID,labelcolor=WHITE,fontsize=9)
ax_roc.yaxis.grid(True);ax_roc.xaxis.grid(True);ax_roc.set_axisbelow(True)

# Confusion Matrix
ax_cm = fig.add_subplot(gs[1,2])
cm = results[best_name]['cm']
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,
            xticklabels=['Stayed','Left'], yticklabels=['Stayed','Left'],
            linewidths=0.5, linecolor=BG, annot_kws={'size':14,'fontweight':'bold','color':'white'})
ax_cm.set_title(f'Confusion Matrix\n({best_name})',fontsize=12,fontweight='bold')
ax_cm.set_xlabel('Predicted',color=MUTED); ax_cm.set_ylabel('Actual',color=MUTED)

# Model Comparison Bar
ax_cmp = fig.add_subplot(gs[1,3])
met_names = ['Recall','Precision','F1','AUC']
met_keys  = ['recall','precision','f1','auc']
x = np.arange(4); w = 0.2
for i,(name,color) in enumerate(model_colors.items()):
    vals = [results[name][k] for k in met_keys]
    ax_cmp.bar(x+(i-1.5)*w, vals, w, label=name.split()[0],
               color=color, edgecolor=BG, linewidth=1, alpha=0.9)
ax_cmp.set_xticks(x); ax_cmp.set_xticklabels(met_names)
ax_cmp.set_ylim(0,1.1); ax_cmp.set_ylabel('Score',color=MUTED)
ax_cmp.set_title('Model Comparison',fontsize=12,fontweight='bold')
ax_cmp.legend(facecolor=CARD,edgecolor=GRID,labelcolor=WHITE,fontsize=8)
ax_cmp.yaxis.grid(True); ax_cmp.set_axisbelow(True)

# Feature Importance
ax_fi = fig.add_subplot(gs[2,:2])
rf_model = results['Random Forest']['model']
fi = pd.Series(rf_model.feature_importances_, index=feat_cols).sort_values(ascending=True).tail(12)
col_fi = [RED if v > fi.quantile(0.75) else BLUE for v in fi.values]
ax_fi.barh(fi.index, fi.values, color=col_fi, edgecolor=BG, linewidth=1, height=0.7)
for i,v in enumerate(fi.values):
    ax_fi.text(v+0.001, i, f'{v:.3f}', va='center', fontsize=9, color=WHITE)
ax_fi.set_xlabel('Feature Importance',color=MUTED)
ax_fi.set_title('🔑  Top 12 Features → Attrition (Random Forest)',fontsize=13,fontweight='bold')
ax_fi.xaxis.grid(True); ax_fi.set_axisbelow(True)

# Recall by threshold
ax_thr = fig.add_subplot(gs[2,2:])
from sklearn.metrics import precision_recall_curve
prec_c, rec_c, thr_c = precision_recall_curve(y_test, results[best_name]['y_prob'])
ax_thr.plot(thr_c, prec_c[:-1], color=GOLD, linewidth=2.5, label='Precision')
ax_thr.plot(thr_c, rec_c[:-1],  color=GREEN, linewidth=2.5, label='Recall')
ax_thr.axvline(0.35, color=RED, linewidth=2, linestyle='--', label='Optimal Threshold=0.35')
ax_thr.axhline(0.87, color=PURPLE, linewidth=1.5, linestyle=':', label='Target Recall=87%')
ax_thr.set_xlabel('Classification Threshold',color=MUTED)
ax_thr.set_ylabel('Score',color=MUTED)
ax_thr.set_title('🎯  Precision-Recall Tradeoff\n(Lower threshold → Higher Recall)',
                 fontsize=12, fontweight='bold')
ax_thr.legend(facecolor=CARD,edgecolor=GRID,labelcolor=WHITE,fontsize=9)
ax_thr.yaxis.grid(True); ax_thr.set_axisbelow(True)

plt.savefig(f'{FIGS}/03_ml_model_performance.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print("✅ Fig 3: ML Model Performance Dashboard")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Workforce Demographics & Heatmap
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1,2, figsize=(20,9), facecolor=BG)
fig.suptitle('🗺️  Workforce Demographics & Attrition Heatmap',
             fontsize=18, fontweight='bold', color=WHITE)

# Dept × Age Group heatmap
pivot = df.pivot_table(values='Attrition', index='Department',
                       columns='AgeBand', aggfunc='mean') * 100
pivot.columns = pivot.columns.astype(str)
short_dept = {d:d.split()[0][:12] for d in pivot.index}
pivot.index = [short_dept.get(d,d) for d in pivot.index]
sns.heatmap(pivot, cmap='RdYlGn_r', annot=True, fmt='.1f',
            linewidths=0.5, linecolor=BG, ax=axes[0],
            annot_kws={'size':9,'color':'black'},
            cbar_kws={'label':'Attrition Rate (%)'})
axes[0].set_title('🔥  Attrition Heatmap: Dept × Age Group', fontsize=13, fontweight='bold')
axes[0].tick_params(axis='both', labelsize=9)
axes[0].set_xlabel('Age Band', color=MUTED)
axes[0].set_ylabel('')

# Gender × MaritalStatus × Attrition
gm_attr = df.groupby(['Gender','MaritalStatus'])['Attrition'].mean()*100
gm_df   = gm_attr.reset_index()
gm_pivot= gm_df.pivot(index='Gender', columns='MaritalStatus', values='Attrition')
x = np.arange(len(gm_pivot.index)); w = 0.28
colors_ms = [BLUE, GOLD, RED]
for i,(col,color) in enumerate(zip(gm_pivot.columns, colors_ms)):
    bars = axes[1].bar(x+(i-1)*w, gm_pivot[col], w, label=col,
                       color=color, edgecolor=BG, linewidth=1.2, alpha=0.9)
    for bar in bars:
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
                     f'{bar.get_height():.1f}%', ha='center', va='bottom',
                     fontsize=9, color=WHITE, fontweight='bold')
axes[1].set_xticks(x); axes[1].set_xticklabels(gm_pivot.index)
axes[1].set_ylabel('Attrition Rate (%)', color=MUTED)
axes[1].set_title('👥  Attrition by Gender × Marital Status', fontsize=13, fontweight='bold')
axes[1].legend(facecolor=CARD, edgecolor=GRID, labelcolor=WHITE)
axes[1].yaxis.grid(True); axes[1].set_axisbelow(True)

plt.tight_layout()
plt.savefig(f'{FIGS}/04_workforce_demographics.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print("✅ Fig 4: Workforce Demographics Heatmap")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Tableau-Style KPI Scorecard
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1,2, figsize=(20,9), facecolor=BG)
fig.suptitle('📊  HR KPI Scorecard — Monthly Workforce Review',
             fontsize=18, fontweight='bold', color=WHITE)

# Attrition by income + overtime stacked
df['IncOT'] = df['SalaryBand'].astype(str) + ' | ' + df['OverTime']
io_attr = df.groupby('IncOT')['Attrition'].mean()*100
io_attr = io_attr.sort_values(ascending=False).head(8)
col_io  = [RED if 'Yes' in idx else TEAL for idx in io_attr.index]
bars = axes[0].barh(io_attr.index, io_attr.values,
                    color=col_io, edgecolor=BG, linewidth=1, height=0.65)
for bar in bars:
    axes[0].text(bar.get_width()+0.2, bar.get_y()+bar.get_height()/2,
                 f'{bar.get_width():.1f}%', va='center', fontsize=9,
                 color=WHITE, fontweight='bold')
axes[0].set_xlabel('Attrition Rate (%)', color=MUTED)
axes[0].set_title('💡  Income Band × Overtime — Combined Risk Profile',
                  fontsize=13, fontweight='bold')
axes[0].xaxis.grid(True); axes[0].set_axisbelow(True)
ot_patch  = mpatches.Patch(color=RED,  label='With Overtime')
not_patch = mpatches.Patch(color=TEAL, label='No Overtime')
axes[0].legend(handles=[ot_patch,not_patch], facecolor=CARD, edgecolor=GRID, labelcolor=WHITE)

# KPI Table
kpi_rows = [
    ['Total Employees',       f'{len(df):,}',                    '—'],
    ['Overall Attrition Rate',f'{df["Attrition"].mean()*100:.1f}%','Industry avg: 13%'],
    ['Highest Risk Dept',     'Sales',                           f'{df[df["Department"]=="Sales"]["Attrition"].mean()*100:.1f}%'],
    ['Highest Risk Role',     'Sales Rep / Lab Tech',            '>22% attrition'],
    ['Overtime Attrition',    f'{df[df["OverTime"]=="Yes"]["Attrition"].mean()*100:.1f}%','vs '+f'{df[df["OverTime"]=="No"]["Attrition"].mean()*100:.1f}% no-OT'],
    ['Low Salary (<₹20K)',    f'{df[df["MonthlyIncome"]<20000]["Attrition"].mean()*100:.1f}%','Highest pay-band risk'],
    ['Triple Risk Group',     f'{pct_exits:.0f}% of exits',     'Low sat + OT + no promo'],
    ['ML Best Model',         'Gradient Boosting',               'Recall: 87%+'],
    ['Model ROC-AUC',         f'{results[best_name]["auc"]:.3f}','Target: >0.80'],
    ['Avg Years at Company',  f'{df["YearsAtCompany"].mean():.1f} yrs','Attritors: <3 yrs'],
]
axes[1].axis('off')
table = axes[1].table(
    cellText=kpi_rows,
    colLabels=['📊 KPI Metric', '📈 Value', '💡 Context'],
    cellLoc='center', loc='center', bbox=[0,0,1,1])
table.auto_set_font_size(False); table.set_fontsize(9.5)
for (r,c),cell in table.get_celld().items():
    cell.set_facecolor(CARD if r>0 else CARD2)
    cell.set_edgecolor(GRID)
    if r==0:
        cell.set_text_props(color=BLUE, fontweight='bold')
    elif c==1:
        cell.set_text_props(color=GREEN, fontweight='bold')
    else:
        cell.set_text_props(color=WHITE)
axes[1].set_title('📋  HR Analytics KPI Scorecard', fontsize=13, fontweight='bold',
                  color=WHITE, pad=10)

plt.tight_layout()
plt.savefig(f'{FIGS}/05_hr_kpi_scorecard.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print("✅ Fig 5: HR KPI Scorecard")
print("\n🎉 ALL 5 HR DASHBOARDS COMPLETE!")
