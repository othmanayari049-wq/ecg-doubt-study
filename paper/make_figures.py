"""Every figure of the paper, drawn from the result files and, for the ECG traces, from the signals. python3 make_figures.py [name ...]"""
import json, sys, os, glob, re, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm; from matplotlib.colors import LinearSegmentedColormap
for p in glob.glob('/usr/share/fonts/truetype/liberation/LiberationSans-*.ttf'): fm.fontManager.addfont(p)
plt.rcParams.update({'font.family':['Liberation Sans','DejaVu Sans'],'font.size':8,'text.color':'#191919','pdf.fonttype':42,'axes.labelsize':8,'axes.labelcolor':'#444444'})
os.makedirs('figures',exist_ok=True); J=lambda n:json.load(open('../results/'+n)); LEADS='I II III aVR aVL aVF V1 V2 V3 V4 V5 V6'.split()
S='#444444'; L='#e6e6e6'; B='#257de0'; Y='#8a8a8a'; K='#d9652b'; N='#1b9e77'; DB='#174f9e'
def clean(x,ax):
    if ax: x.grid(axis=ax,color=L,lw=.6)
    x.set_axisbelow(True); x.tick_params(length=0,colors=S,pad=3); [s.set_visible(False) for s in x.spines.values()]
def title(x,a,t,dx=0,pad=8): x.set_title(f'{a}   {t}' if a else t,loc='left',fontsize=8.6,fontweight='bold',pad=pad,x=dx)
def save(f,n): f.savefig(f'figures/{n}.pdf',bbox_inches='tight',pad_inches=.02); f.savefig(f'figures/{n}.png',dpi=300,bbox_inches='tight',pad_inches=.03); plt.close(f)
def paper(x,w,h):  # ECG paper: 1 small box = 40 ms, 0.1 mV
    x.set_xlim(0,w); x.set_ylim(*h); x.set_xticks(np.arange(0,w+.01,.2)); x.set_xticks(np.arange(0,w+.01,.04),minor=True); x.set_yticks(np.arange(np.ceil(h[0]*2)/2,h[1]+.01,.5)); x.set_yticks(np.arange(np.ceil(h[0]*10)/10,h[1]+.01,.1),minor=True)
    x.grid(which='minor',color='#fbe3e1',lw=.3); x.grid(which='major',color='#f3bdb8',lw=.5); x.set_axisbelow(True); x.tick_params(which='both',length=0,labelbottom=False,labelleft=False); [s.set(color='#f3bdb8',lw=.5) for s in x.spines.values()]
def sig(e):
    import pandas as pd
    ix=pd.read_csv('../data/ptbxl_database.csv',usecols=['ecg_id']).ecg_id.to_numpy(); return np.array(np.load('../sig/X.npy',mmap_mode='r')[int(np.where(ix==e)[0][0])])

def examples():
    P=[('Settled as infarct','high',7028,7052,['V1','V2','V3','V4'],'“infarct, anteroseptal,\nold, possible”','4 days later:\n“infarct, anteroseptal,\nold, certain”'),('Settled as no infarct','low',5628,5567,['II','III','aVF','V2'],'“inferior infarct,\npossible”','17 days earlier:\n“otherwise normal ECG”'),('Settled as no infarct','high',4058,4112,['II','III','aVF','V2'],'“consider inferior\nmyocardial damage”','6 days later:\nno infarct named')]
    f,a=plt.subplots(2,3,figsize=(7.1,4.95),gridspec_kw=dict(wspace=.06,hspace=.06)); s=J('results_examples.json'); fs=100; w=3.2
    for j,(t,_,e,o,ld,q1,q2) in enumerate(P):
        for i,(k,q) in enumerate(((e,q1),(o,q2))):
            x=a[i][j]; X=sig(k); paper(x,w,(-5.9,2.3)); z=np.arange(int(w*fs))/fs
            for m,l in enumerate(ld): v=X[LEADS.index(l)]; b0={7052:124,4112:113}.get(k,100); v=v[b0:b0+len(z)]; x.plot(z,v-np.median(v)-1.65*m,color='#111111',lw=.75,solid_joinstyle='round'); x.text(.04,-1.65*m+.4,l,fontsize=7,fontweight='bold',bbox=dict(fc='white',ec='none',alpha=.8,pad=.6))
            x.text(.05,2.2,q,fontsize=6.9,va='top',ha='left',linespacing=1.15,bbox=dict(fc='white',ec='none',alpha=.85,pad=1.2))
            if i==0: (x.set_title(f"{'abc'[j]}   {t}",loc='left',fontsize=8.6,fontweight='bold',pad=17),x.text(0,2.42,f"Network score {s[str(e)]:+.1f}".replace('-','−'),fontsize=7.6,color=DB,fontweight='bold',va='bottom'))
            if j==0: x.set_ylabel(('Doubtful ECG','Certain ECG, same patient')[i],fontsize=8.2,fontweight='bold',color='#191919',labelpad=5)
    save(f,'examples')

def twelve():
    X=sig(7028); f,x=plt.subplots(figsize=(7.1,3.75)); paper(x,10,(-6.6,1.5)); G=[['I','aVR','V1','V4'],['II','aVL','V2','V5'],['III','aVF','V3','V6']]
    for i,r in enumerate(G):
        for j,l in enumerate(r): v=X[LEADS.index(l)]; u=slice(j*250,(j+1)*250); x.plot(np.arange(1000)[u]/100,v[u]-np.median(v)-1.75*i,color='#111111',lw=.7); x.text(j*2.5+.06,-1.75*i+.62,l,fontsize=7.5,fontweight='bold'); (x.plot([j*2.5]*2,[-1.75*i-.25,-1.75*i+.35],color='#111111',lw=.6) if j else None)
    v=X[1]; x.plot(np.arange(1000)/100,v-np.median(v)-5.4,color='#111111',lw=.7); x.text(.06,-5.4+.62,'II',fontsize=7.5,fontweight='bold'); x.plot([9.3,9.5],[-6.35]*2,color=DB,lw=1.6); x.plot([9.3]*2,[-6.35,-5.85],color=DB,lw=1.6); x.text(9.26,-6.12,'0.5 mV',ha='right',va='center',fontsize=6.8,color=DB); x.text(9.54,-6.35,'0.2 s',va='center',fontsize=6.8,color=DB); save(f,'twelve_lead')

def strip():
    X=sig(7028); f,x=plt.subplots(figsize=(1.5,1.25)); [x.plot(np.arange(300)/100,X[l][100:400]-np.median(X[l])-1.15*i,color='#111111',lw=.5) for i,l in enumerate((0,1,6,7,8,10))]; x.axis('off'); f.savefig('figures/input_strip.pdf',bbox_inches='tight',pad_inches=0); plt.close(f)

def training():
    C=[json.load(open(p)) for p in sorted(glob.glob('../curves/1_*.json'))]; g=lambda k:np.array([[e[k] for e in c['log']] for c in C]); ep=np.arange(1,13); f,a=plt.subplots(1,3,figsize=(7.1,2.15),gridspec_kw=dict(wspace=.42))
    def band(x,v,c,l,ls='-',m='o'): x.fill_between(ep,v.min(0),v.max(0),color=c,alpha=.18,lw=0); x.plot(ep,v.mean(0),ls,color=c,lw=1.5,marker=m,ms=3.2,mec='white',mew=.5,label=l)
    x=a[0]; band(x,g('train'),Y,'Training',m='s'); band(x,g('val'),B,'Validation'); x.set(xlabel='Epoch',ylabel='Loss (cross-entropy)',xticks=[1,4,8,12],ylim=(0,.42)); x.legend(frameon=False,fontsize=7,loc='upper right'); title(x,'a','Loss',-.26); clean(x,'y')
    x=a[1]; band(x,g('auc'),B,'Certain ECGs'); band(x,g('doubt'),K,'Doubtful ECGs',m='s'); x.set(xlabel='Epoch',ylabel='AUC',xticks=[1,4,8,12],ylim=(.6,1),yticks=[.6,.7,.8,.9,1]); x.legend(frameon=False,fontsize=7,loc='center right',bbox_to_anchor=(1,.62)); title(x,'b','AUC during training',-.26); clean(x,'y')
    x=a[2]; T={}
    for p in glob.glob('../curves/*.json'): c=json.load(open(p)); T.setdefault(float(os.path.basename(p).split('_')[0]),[]).append(c)
    ks=sorted(T); n=[np.mean([c['n'] for c in T[k]]) for k in ks]
    for key,c,l,m in(('test',B,'Certain ECGs','o'),('doubt',K,'Doubtful ECGs','s')): v=[[c_[key] for c_ in T[k]] for k in ks]; x.plot(n,[np.mean(q) for q in v],'-',color=c,lw=1.5,marker=m,ms=4,mec='white',mew=.5,label=l); [x.plot([u]*len(q),q,'.',color=c,ms=3.2,alpha=.55,zorder=1) for u,q in zip(n,v)]
    x.set_xscale('log'); x.set_xticks(n); x.set_xticklabels([f'{u/1000:.1f}k' for u in n]); x.minorticks_off(); x.set(xlabel='Training ECGs',ylabel='AUC',ylim=(.6,1),yticks=[.6,.7,.8,.9,1]); x.legend(frameon=False,fontsize=7,loc='center right',bbox_to_anchor=(1,.62)); x.set_xlim(1250,17500); title(x,'c','AUC by amount of data',-.26); clean(x,'y'); save(f,'training')

def training_other():
    t=open('../logs/training_log2.txt').read(); m=open('../logs/training_log.txt').read(); D={}
    for k,s,e,v in re.findall(r'(doctor|mimic|multi) seed (\d) epoch (\d+) val ([\d.]+)',t): D.setdefault(k,{}).setdefault(s,[]).append(float(v))
    for s,e,v in re.findall(r'seed (\d) epoch (\d+) loss [\d.]+ val AUC ([\d.]+)',m): D.setdefault('main',{}).setdefault(s,[]).append(float(v))
    f,a=plt.subplots(1,4,figsize=(7.1,1.85),sharey=True,gridspec_kw=dict(wspace=.12))
    for x,(k,n) in zip(a,(('main','Main network'),('doctor','Doctor-label network'),('multi','Three-finding network'),('mimic','MIMIC-IV-ECG network'))):
        for s,v in D[k].items(): x.plot(range(1,13),v,color=B,lw=.9,alpha=.75); i=int(np.argmax(v)); x.plot(i+1,v[i],'o',color=K,ms=4,mec='white',mew=.6,zorder=3)
        x.set(xticks=[1,4,8,12],ylim=(.86,1),xlabel='Epoch'); x.set_title(n,loc='left',fontsize=8,fontweight='bold'); clean(x,'y')
    a[0].set_ylabel('Validation AUC'); save(f,'training_other')

def main_results():
    R=J('results_2.json'); C=J('results_corrected_score.json'); F=J('results_full_report.json'); n=R['A2']; D=R['D']
    rows=[('Infarct, PTB-XL\n414 patients',C['all']['record, forest'],C['all']['network']),('Infarct, PTB-XL, doctor-read\n212 patients',F['doctor']['record, forest'],R['C']['network, doctor labels only']),('Hypertrophy, PTB-XL\n197 patients',D['hypertrophy']['wording'],D['hypertrophy']['network']),('ST-T change, PTB-XL\n121 patients',D['ST-T change']['wording + age + sex'],D['ST-T change']['network']),('Infarct, MIMIC, nearest ECG\n3,994 patients',n['nearest']['machine record, logistic'],n['nearest']['US-trained network']),('Infarct, MIMIC, consensus\n2,182 patients',n['consensus']['machine record, logistic'],n['consensus']['US-trained network'])]
    f,a=plt.subplots(1,2,figsize=(7.1,3.35),gridspec_kw=dict(width_ratios=[1.45,1],wspace=.24)); x=a[0]
    for i,(t,r,w) in enumerate(rows):
        for v,c,d in((r,Y,.19),(w,B,-.19)): x.plot(v[1:],[i+d]*2,color=c,lw=1.6,solid_capstyle='round'); x.plot(v[0],i+d,'o' if c==B else 's',ms=6 if c==B else 5.2,color=c,mec='white',mew=1); x.text(v[2]+.008,i+d,f'{v[0]:.3f}',va='center',fontsize=7.4)
    x.axvline(.5,color='#b0b0b0',lw=.8,ls=(0,(4,3))); x.set(ylim=(5.6,-.6),xlim=(.39,.98),yticks=range(6),xticks=[.4,.5,.6,.7,.8,.9]); x.set_yticklabels([r[0] for r in rows]); x.set_xlabel('AUC (95% interval)')
    x.plot([],[],'o-',color=B,ms=5,label='Network'); x.plot([],[],'s-',color=Y,ms=4.5,label='Best report or machine baseline'); x.legend(frameon=False,loc='upper center',bbox_to_anchor=(.3,-.15),ncol=2,fontsize=7.6); title(x,'a','Predicting how the doubt was settled',-.52)
    x=a[1]; T=[('PTB-XL (414)',[[24,138],[42,138],[101,138]],DB),('MIMIC (3,994)',n['nearest']['confirmed by third'],'#84b9f3')]
    for j,(t,q,c) in enumerate(T):
        for i,(p,m) in enumerate(q): x.bar(i+(j-.5)*.38,100*p/m,width=.35,color=c,label=t if i==0 else None); x.text(i+(j-.5)*.38,100*p/m+1.6,f'{100*p/m:.0f}%',ha='center',fontsize=7.4)
    x.set_xticks(range(3)); x.set_xticklabels(['Lowest','Middle','Highest']); x.set_xlabel('Third of the network score'); x.set(ylim=(0,97),yticks=[0,20,40,60,80]); x.set_ylabel('Settled as infarct (%)'); x.legend(frameon=False,loc='upper left',fontsize=7.6); title(x,'b','Outcome by score',-.16); clean(a[0],'x'); clean(a[1],'y'); save(f,'main_results')

def roc():
    Z=J('results_roc.json'); V=json.load(open('numbers.json')); p=lambda k:V[k+'.p']
    G=[('Infarct, PTB-XL, all',[('certain','Certain ECGs',V['ord.auc.p'],N,'-'),('doubt','Main network',p('all.net'),B,'-'),('founder','ECGFounder, fitted',p('ef.all.fit'),K,'--'),('wording','Report wording',p('all.word'),Y,':')]),('Infarct, PTB-XL, doctor-read',[('doc net','Doctor-label network',p('doc.net'),B,'-'),('doc founder','ECGFounder, fitted',p('ef.doc.fit'),K,'--'),('doc wording','Report wording',p('doctor.word'),Y,':')]),('Other findings, PTB-XL',[('HYP','Hypertrophy',p('d.hyp.net'),B,'-'),('STTC','ST-T change',p('d.stt.net'),K,'--')]),('Infarct, MIMIC, nearest',[('us near net','MIMIC-IV-ECG network',p('us.near.net'),B,'-'),('us near old','PTB-XL network',p('us.near.old'),K,'--'),('us near record','Machine record',p('us.near.log'),Y,':')]),('Infarct, MIMIC, consensus',[('us con net','MIMIC-IV-ECG network',p('us.con.net'),B,'-'),('us con old','PTB-XL network',p('us.con.old'),K,'--'),('us con record','Machine record',p('us.con.log'),Y,':')]),('Hospital diagnosis, PTB',[('ptb hc','Infarct or healthy',p('ptb.hc'),B,'-'),('ptb ot','Infarct or other disease',p('ptb.ot'),K,'--')])]
    f,a=plt.subplots(2,3,figsize=(7.1,4.75),gridspec_kw=dict(wspace=.22,hspace=.34))
    for k,(x,(t,q)) in enumerate(zip(a.flat,G)):
        x.plot([0,1],[0,1],color='#b8b8b8',lw=.7,ls=(0,(4,3)))
        for n,l,v,c,s in q: x.plot(Z[n][0],Z[n][1],color=c,lw=1.4 if s!=':' else 1.7,ls=s,label=f'{l}  {v}')
        x.set(xlim=(-.01,1.01),ylim=(-.01,1.02),xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1]); x.set_xticklabels(['0','','0.5','','1']); x.set_yticklabels(['0','','0.5','','1']); x.legend(frameon=True,framealpha=.85,edgecolor='none',fancybox=False,fontsize=6.3,loc='lower right',handlelength=1.7,borderaxespad=.15,labelspacing=.28,handletextpad=.5); title(x,'abcdef'[k],t,-.09,6); clean(x,'both')
        if k>2: x.set_xlabel('1 − specificity')
        if k%3==0: x.set_ylabel('Sensitivity')
    save(f,'roc')

def cutoffs():
    O=J('results_scores.json'); lo,hi=O['cut']; f=plt.figure(figsize=(7.1,4.3)); gs=f.add_gridspec(2,3,height_ratios=[1.12,1],hspace=.56,wspace=.42); x=f.add_subplot(gs[0,:])
    R=[('certain no','Certain: no infarct',Y),('doubt no','Doubtful: settled as no infarct','#84b9f3'),('doubt yes','Doubtful: settled as infarct',B),('certain yes','Certain: infarct',DB)]; b=np.arange(-23.2,9.7,.8)
    for i,(k,l,c) in enumerate(R): v=np.array(O['scores'][k]); h,_=np.histogram(v,b); h=h/h.max()*.86; x.bar(b[:-1],h,width=.74,bottom=3-i,align='edge',color=c); x.text(-23.6,3-i+.3,f'{l}\n{len(v):,} ECGs',ha='right',va='center',fontsize=7.6,color='#191919',linespacing=1.25); x.plot([np.median(v)]*2,[3-i,3-i+.95],color='#111111',lw=1.1)
    for v,t,ha,dx in((lo,'low cut-off','right',-.12),(hi,'high cut-off','left',.12)): x.axvline(v,color=K,lw=1.1,ls=(0,(4,2))); x.text(v+dx,4.12,t,ha=ha,va='bottom',fontsize=7.4,color='#a8431a')
    x.set(xlim=(-23.3,9.6),ylim=(0,4.1),yticks=[],xticks=[-20,-16,-12,-8,-4,0,4,8]); x.set_xticklabels([str(v).replace('-','−') for v in(-20,-16,-12,-8,-4,0,4,8)]); x.set_xlabel('Network score (log-odds of infarct)'); clean(x,'x'); title(x,'a','Scores of certain and doubtful ECGs',-.33,14)
    cm=LinearSegmentedColormap.from_list('b',['#f3f8fe',B])
    for j,(k,t) in enumerate((('certain','Certain ECGs'),('doubtful','Doubtful ECGs'))):
        x=f.add_subplot(gs[1,j]); m=np.array(O['confusion'][k]); q=m/m.sum(1,keepdims=True); x.imshow(q,cmap=cm,vmin=0,vmax=1,aspect='auto')
        for a_ in(0,1):
            for b_ in(0,1): x.text(b_,a_-.1,f'{m[a_,b_]:,}',ha='center',va='center',fontsize=10,fontweight='bold',color='white' if q[a_,b_]>.8 else '#191919'); x.text(b_,a_+.17,f'{100*q[a_,b_]:.0f}%',ha='center',va='center',fontsize=7.6,color='white' if q[a_,b_]>.8 else '#191919')
        x.set_xticks([0,1]); x.set_xticklabels(['below','above']); x.set_yticks([0,1]); x.set_yticklabels(['No infarct','Infarct']); x.set_xlabel('High cut-off'); clean(x,None); x.axhline(.5,color='white',lw=2); x.axvline(.5,color='white',lw=2); title(x,'bc'[j],t,-.42)
    x=f.add_subplot(gs[1,2]); x.plot([0,1],[0,1],color='#b8b8b8',lw=.8,ls=(0,(4,3)))
    for k,c,m,l in(('certain',Y,'s','Certain'),('doubtful',B,'o','Doubtful')): q=np.array(O['calibration'][k]['bins']); x.vlines(q[:,0],q[:,3],q[:,4],color=c,lw=1.1); x.plot(q[:,0],q[:,1]/q[:,2],'-',color=c,lw=.9,marker=m,ms=4.4,mec='white',mew=.6,label=l)
    x.set(xlim=(-.03,1.03),ylim=(-.03,1.03),xticks=[0,.5,1],yticks=[0,.5,1]); x.set_xticklabels(['0','0.5','1']); x.set_yticklabels(['0','0.5','1']); x.set_xlabel('Predicted chance of infarct'); x.set_ylabel('Observed share'); x.legend(frameon=False,fontsize=7,loc='upper left',borderaxespad=.1); clean(x,'both'); title(x,'d','Calibration',-.28); save(f,'cutoffs')

def beats():
    O=J('results_beats.json'); f=plt.figure(figsize=(7.1,3.65)); gs=f.add_gridspec(2,4,hspace=.72,wspace=.3); t=np.arange(-30,50)*10; H=[]
    for i,(g,ld,n) in enumerate((('inferior',['II','III','aVF'],'Doubt about the inferior wall'),('anterior',['V1','V2','V3','V4'],'Doubt about the anterior or lateral wall'))):
        for j,l in enumerate(ld):
            x=f.add_subplot(gs[i,j]); k=LEADS.index(l)
            for q,c,w,s,lb in((O['certain no'],Y,1.1,(0,(1.5,1.5)),'Certain: no infarct'),(O[g]['no'],B,1.4,'-','Doubtful: settled as no infarct'),(O[g]['yes'],K,1.4,'-','Doubtful: settled as infarct'),(O['certain '+g],'#5b2a12',1.1,(0,(4,2)),'Certain: infarct of this wall')):
                if c in(B,K): x.fill_between(t,q['lo'][k],q['hi'][k],color=c,alpha=.2,lw=0)
                h,=x.plot(t,q['mean'][k],color=c,lw=w,ls=s,label=lb); H.append(h)
            x.set(xlim=(-250,450),xticks=[-200,0,200,400]); x.set_xticklabels(['−200','0','200','400']); x.set_title(l,loc='left',fontsize=8.4,fontweight='bold',pad=4); clean(x,'both'); x.locator_params(axis='y',nbins=4); x.yaxis.set_major_formatter(lambda v,p:f'{v:g}'.replace('-','−'))
            if j==0: x.set_ylabel('mV'); x.text(-.32,1.24,f"{'ab'[i]}   {n}",transform=x.transAxes,fontsize=8.6,fontweight='bold')
            if i==1: x.set_xlabel('ms from the R peak')
    x=f.add_subplot(gs[0,3]); x.axis('off'); x.legend(handles=H[:4],frameon=False,fontsize=7,loc='center left',bbox_to_anchor=(-.18,.5),handlelength=1.9,labelspacing=.9); save(f,'beats')

def attention():
    O=J('results_heat.json'); T=J('results_beats.json'); G=J('results_G.json'); f=plt.figure(figsize=(7.1,2.95)); gs=f.add_gridspec(1,3,width_ratios=[1,1,.8],wspace=.42); e=np.array(O['edges ms']); w=O['width ms']; M={}
    for g,v in O['groups'].items(): M[g]=sum(np.array(q['map'])*q['n'] for q in v.values())/sum(q['n'] for q in v.values())
    vm=max(abs(m).max() for m in M.values()); cm=LinearSegmentedColormap.from_list('q',['#8f3410',K,'#f6d3c0','#ffffff','#cbe0fb',B,'#123f82'])
    for i,(g,n) in enumerate((('inferior','Inferior doubt'),('anterior','Anterior or lateral doubt'))):
        x=f.add_subplot(gs[i]); im=x.imshow(M[g],aspect='auto',cmap=cm,vmin=-vm,vmax=vm,extent=(e[0],e[-1]+w,11.5,-.5),interpolation='nearest'); x.set_yticks(range(12)); x.set_yticklabels(LEADS); x.set_xticks([-200,0,200,400]); x.set_xticklabels(['−200','0','200','400']); x.set_xlabel('ms from the R peak'); clean(x,None); x.tick_params(axis='y',labelsize=7)
        for h in np.arange(.5,11): x.axhline(h,color='white',lw=.8)
        t=np.arange(-30,50)*10; k=(t>=e[0])&(t<=e[-1]+w); a_,b_=T[g]['no'],T[g]['yes']; mean=(np.array(a_['mean'])*a_['n']+np.array(b_['mean'])*b_['n'])/(a_['n']+b_['n'])
        for l in range(12): v=mean[l]; x.plot(t[k],l+.12-v[k]*.42/max(.6,abs(v).max()),color='#333333',lw=.6)
        x.set(xlim=(e[0],e[-1]+w),ylim=(11.5,-.5)); title(x,'ab'[i],n,-.17)
    c=f.add_axes([.15,-.09,.36,.025]); b=f.colorbar(im,cax=c,orientation='horizontal'); b.outline.set_visible(False); b.set_ticks([-3,-2,-1,0,1,2,3]); c.set_xticklabels(['−3','−2','−1','0','1','2','3']); c.tick_params(length=0,labelsize=7,colors=S); c.text(0,-2.6,'speaks against infarct',transform=c.transAxes,fontsize=7.4,ha='left',va='top',color='#a8431a'); c.text(1,-2.6,'speaks for infarct',transform=c.transAxes,fontsize=7.4,ha='right',va='top',color=DB)
    x=f.add_subplot(gs[2]); g=[('all leads','None'),('without II, III, aVF','II, III,\naVF'),('without V1 to V4','V1 to V4'),('without I, aVL, V5, V6','I, aVL,\nV5, V6')]
    for k,cc,t,mk,d in(('doubt about inferior wall only',B,'Inferior doubt','o',-.13),('doubt about anterior or lateral wall only',K,'Anterior or lateral doubt','s',.13)):
        for i,(h,_) in enumerate(g): v=G[h][k][0]; x.plot([.5,v],[i+d]*2,color=cc,lw=1.1,alpha=.55); x.plot(v,i+d,mk,color=cc,ms=5.2,mec='white',mew=.8,label=t if i==0 else None); x.text(v+.015,i+d,f'{v:.2f}',va='center',fontsize=7.2)
    x.set(ylim=(3.6,-.9),xlim=(.5,.9),yticks=range(4),xticks=[.5,.6,.7,.8]); x.set_yticklabels([t for _,t in g]); x.set_xlabel('AUC'); x.legend(frameon=False,fontsize=6.8,loc='upper left',borderaxespad=0,labelspacing=.2,handlelength=1); title(x,'c','Whole leads hidden',-.36); clean(x,'x'); save(f,'attention')

def subgroups():
    U=J('results_subgroups.json'); X=J('results_paper_extra.json')['sub']; C=J('results_corrected_score.json')['machine']['network']; m=J('results_machine_n.json')
    R=[('All patients',J('results_corrected_score.json')['all']['network']+[167,414],1),None,('Likelihood 15',U['wording 15'],1),('Likelihood 35',U['wording 35'],1),('Likelihood 50',U['wording 50'],1),('Likelihood 80',U['wording 80'],1),None,('Device AT-6 family',U['device AT-6 family'],1),('Device CS-12 family',U['device CS-12 family'],1),('Device CS100 3',U['device CS100 3'],1),('Settled on another device',U['settled on another device type'],1),None,('Settled within 7 days',U['settled within 7 days'],1),('Settled after 7 days',U['settled after 7 days'],1),('Settling ECG later',U['settling ECG later'],1),('Settling ECG earlier',U['settling ECG earlier'],1),('Only one kind of certain ECG',U['no patients with both kinds'],1),None,('Neither ECG validated*',C+[m['y'],m['n']],0),('Men*',X['men'],0),('Women*',X['women'],0),('Under 65 years*',X['under 65'],0),('65 years and over*',X['65 and over'],0)]
    f,x=plt.subplots(figsize=(2.2,4.0)); i=0; yt=[];yl=[]; x.axvline(R[0][1][0],color='#9fc4f1',lw=1); x.axvline(.5,color='#b0b0b0',lw=.8,ls=(0,(4,3)))
    for r in R:
        if r is None: i+=.5; continue
        l,v,p=r; c=B if p else K; x.plot(v[1:3],[i]*2,color=c,lw=1.4,solid_capstyle='round'); x.plot(v[0],i,'o' if p else 's',color=c,ms=4.8 if p else 4.4,mec='white',mew=.7); yt.append(i); yl.append(f'{l} ({v[4]})'); x.text(1.02,i,f'{v[0]:.2f}',va='center',fontsize=7.2); i+=1
    x.set(xlim=(.44,1.0),ylim=(i-.4,-.6),yticks=yt,xticks=[.5,.6,.7,.8,.9,1]); x.set_yticklabels(yl,fontsize=7.2); x.set_xticklabels(['0.5','','0.7','','0.9','']); x.set_xlabel('AUC of the main network'); clean(x,'x'); save(f,'subgroups')

if __name__=='__main__':
    ALL=['strip','examples','twelve','training','training_other','main_results','roc','cutoffs','beats','attention','subgroups']
    for n in sys.argv[1:] or ALL: globals()[n](); print(n)
