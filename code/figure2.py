import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=json.load(open('results/results_2.json')); C=json.load(open('results/results_corrected_score.json')); F=json.load(open('results/results_full_report.json')); plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#191919'}); S='#666666'; G='#e4e4e4'; B='#257de0'; Y='#8a8a8a'
rows=[('PTB-XL, all\n414 patients',F['all']['record, forest'],C['all']['network']),('PTB-XL, both ECGs read\nby a doctor, 212',F['doctor']['record, forest'],R['C']['network, doctor labels only']),('US, nearest certain ECG\n3,994 patients',R['A2']['nearest']['machine record, logistic'],R['A2']['nearest']['US-trained network']),('US, several ECGs agree\n2,182 patients',R['A2']['consensus']['machine record, logistic'],R['A2']['consensus']['US-trained network'])]
f,a=plt.subplots(1,2,figsize=(11.5,4.6),gridspec_kw=dict(width_ratios=[1.5,1],wspace=.28)); x=a[0]
for i,(n,r,w) in enumerate(rows):
    for v,c,d in((r,Y,.17),(w,B,-.17)): x.plot(v[1:],[i+d]*2,color=c,lw=2,solid_capstyle='round'); x.plot(v[0],i+d,'o',ms=9,color=c,mec='white',mew=2); x.text(v[2]+.008,i+d,f'{v[0]:.2f}',va='center',fontweight='bold' if c==B else None)
x.set(ylim=(3.6,-.6),xlim=(.5,.97),yticks=range(4)); x.set_yticklabels([r[0] for r in rows]); x.set_xticks([.5,.6,.7,.8,.9]); x.set_xticklabels(['0.5\nguessing','0.6','0.7','0.8','0.9']); x.set_xlabel('AUC with 95 % interval',color=S)
x.plot([],[],'o-',color=B,label='Network on the ECG'); x.plot([],[],'o-',color=Y,label='Report or machine record'); x.legend(frameon=False,loc='upper center',bbox_to_anchor=(.45,-.2),ncol=2,labelcolor='#191919'); x.set_title('The ECG holds more than the report says',loc='left',fontsize=11.5,fontweight='bold',pad=10)
x=a[1]; g=[('PTB-XL',[[24,138],[42,138],[101,138]],'#1757ac'),('US',R['A2']['nearest']['confirmed by third'],'#84b9f3')]
for j,(n,t,c) in enumerate(g):
    for i,(p,q) in enumerate(t): x.bar(i+(j-.5)*.36,100*p/q,width=.33,color=c,label=n if i==0 else None); x.text(i+(j-.5)*.36,100*p/q+1.8,f'{100*p/q:.0f}',ha='center')
x.set_xticks(range(3)); x.set_xticklabels(['Lowest third','Middle third','Highest third']); x.set(ylim=(0,100),yticks=[0,25,50,75,100],ylabel='Settled as infarct (%)'); x.yaxis.label.set_color(S); x.legend(frameon=False,loc='upper left'); x.set_title('Doubtful ECGs by network score',loc='left',fontsize=11.5,fontweight='bold',pad=10)
for x,ax in((a[0],'x'),(a[1],'y')): x.grid(axis=ax,color=G,lw=.8); x.set_axisbelow(True); x.tick_params(length=0,colors=S); [s.set_visible(False) for s in x.spines.values()]
f.savefig('paper/figures/figure_main.png',dpi=170,bbox_inches='tight',facecolor='white')
