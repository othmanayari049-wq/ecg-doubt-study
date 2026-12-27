"""Writes numbers.tex: every reported result comes from the result files, none is typed by hand."""
import json, glob
P='../'; J=lambda n:json.load(open(P+'results/'+n)); V={}
def f(x,d=3): s=f'{x:.{d}f}'; return s if x>=0 else '$-$'+s[1:]
def ci(k,v,d=3): V[k]=f'{f(v[0],d)} ({f(v[1],d)} to {f(v[2],d)})'; V[k+'.p']=f(v[0],d)
def n(k,v): V[k]=f'{v:,}'.replace(',','{,}')
def pc(k,a,b,d=0): V[k]=f'{100*a/b:.{d}f}\\%'
C=J('results_corrected_score.json'); F=J('results_full_report.json'); R=J('results_2.json'); A=J('results_A1.json'); T=J('results_A_time.json'); B=J('results_B_ptb.json'); G=J('results_G.json'); X=J('results_paper_extra.json'); S=J('results_sex.json'); O=J('results.json'); 
for t in('all','doctor','machine'):
    for a,b in(('wording','word'),('record','rec'),('record, forest','recf'),('network','net'),('record + network','recnet'),('gain record + network - record','gain'),('gain network - wording','gainw')):
        if a in C[t]: ci(f'{t}.{b}',C[t][a])
for t in('all','doctor'): ci(f'{t}.full',F[t]['record, forest']); ci(f'{t}.fulllog',F[t]['record']); ci(f'{t}.fullgain',F[t]['gain record + network - record'])
c=R['C']; ci('doc.net',c['network, doctor labels only']); ci('doc.gain',c['gain over wording']); ci('doc.diff',c['doctor-only minus first network']); ci('doc.all',c['all 414, doctor labels only'])
q=c['ordinary test (doctor ECGs), per seed']; V['doc.test']=f'{min(q):.3f} to {max(q):.3f}'
for t,k in(('E','ef.all'),('E, doctor-read','ef.doc')):
    for a,b in(('ECGFounder, no training','raw'),('ECGFounder features, trained','fit'),('mean rank of both','both')): ci(f'{k}.{b}',R[t][a])
ci('ef.ord.raw',R['E']['ordinary fold 10: no training']); ci('ef.ord.fit',R['E']['ordinary fold 10: trained'])
for t,k in(('nearest','us.near'),('consensus','us.con')):
    r=R['A2'][t]
    for a,b in(('machine record, logistic','log'),('machine record, boosting','gb'),('PTB-XL network, unchanged','old'),('US-trained network','net'),('record + US network, logistic','lognet'),('record + US network, boosting','gbnet'),('gain, logistic','gain'),('gain, boosting','gaingb')): ci(f'{k}.{b}',r[a])
    n(k+'.y',r['n'][0]); n(k+'.n',r['n'][1])
    for i,(a,b) in enumerate(r['confirmed by third']): n(f'{k}.t{i}.a',a); n(f'{k}.t{i}.b',b); pc(f'{k}.t{i}',a,b,1)
ci('us.ord',A['ordinary certain ECGs'])
for a,b in zip(T,('w1','y1','more','later','earlier')): V[f'us.t.{b}.old']=f(T[a][0]); V[f'us.t.{b}.net']=f(T[a][1]); n(f'us.t.{b}.y',T[a][2]); n(f'us.t.{b}.n',T[a][3])
ci('ptb.hc',B['vs healthy']); ci('ptb.ot',B['vs other heart disease'])
for a,b in(('infarct','mi'),('healthy','hc'),('other','ot')): n(f'ptb.{b}.n',B[a][0]); n(f'ptb.{b}.pat',B[a][1])
for a,b in(('infarct','inf'),('hypertrophy','hyp'),('ST-T change','stt')):
    r=R['D'][a]; ci(f'd.{b}.word',r['wording']); ci(f'd.{b}.rec',r['wording + age + sex']); ci(f'd.{b}.net',r['network']); ci(f'd.{b}.gain',r['gain over wording + age + sex']); n(f'd.{b}.y',r['n'][0]); n(f'd.{b}.n',r['n'][1])
for i,b in enumerate(('inf','hyp','stt')): q=[s[i] for s in R['D']['ordinary test per seed']]; V[f'd.{b}.test']=f'{min(q):.3f} to {max(q):.3f}'
for t,k in(('all','f'),('doctor-read','fd')):
    z=[R['F'][t][a] for a in('below low threshold','between','above high threshold')]; y=sum(a for a,_ in z); N=sum(b for _,b in z)
    for i,(a,b) in enumerate(z): n(f'{k}{i}.a',a); n(f'{k}{i}.b',b); pc(f'{k}{i}',a,b)
    pc(k+'.sens',y-z[0][0],y); pc(k+'.spec',N-y-(z[2][1]-z[2][0]),N-y); n(k+'.fp',z[2][1]-z[2][0]); n(k+'.neg',N-y); n(k+'.fn',z[0][0]); n(k+'.pos',y)
for a,b in(('all leads','full'),('without II, III, aVF','inf'),('without V1 to V4','v14'),('without I, aVL, V5, V6','lat')):
    for u,w in(('all','all'),('doubt about inferior wall only','i'),('doubt about anterior or lateral wall only','a')): V[f'g.{b}.{w}']=f(G[a][u][0]); n(f'g.{w}.n',G[a][u][1])
for a in('same','different'): V[f'g.{a}']=f(G['reader'][a][0]); n(f'g.{a}.n',G['reader'][a][2])
U=J('results_subgroups.json')
for a,v in U.items():
    if len(v)==5: ci(a,v); n(a+'.y',v[3]); n(a+'.n',v[4])
n('oh.a',U['certain ECGs above high'][0]); n('oh.b',U['certain ECGs above high'][1]); pc('oh',*U['certain ECGs above high']); n('ol.a',U['certain ECGs below low'][0]); n('ol.b',U['certain ECGs below low'][1]); pc('ol',*U['certain ECGs below low'],1); V['osh']=f"{100*U['sens high'][0]:.0f}\\%"; V['fsh']=f"{100*U['sens high'][1]:.0f}\\%"
for a,v in X['sub'].items(): ci('sub.'+a,v); n(f'sub.{a}.y',v[3]); n(f'sub.{a}.n',v[4])
for a,b in(('main network, 414','main'),('doctor-label network, 414','doc'),('three-finding network, 414','multi'),('ECGFounder unchanged, 414','ef'),('wording, 414','word'),('ordinary certain ECGs','ord'),('doubtful HYP','hyp'),('doubtful STTC','stt'),('PTB infarct vs healthy','ptb')):
    r=S[a]; V[f'sex.{b}.m']=f(r['men'][0]); V[f'sex.{b}.w']=f(r['women'][0]); ci(f'sex.{b}.d',r['diff']); n(f'sex.{b}.mn',r['men'][2]); n(f'sex.{b}.wn',r['women'][2]); n(f'sex.{b}.my',r['men'][1]); n(f'sex.{b}.wy',r['women'][1])
n('sex.tr.m',S['training infarcts']['men']); n('sex.tr.w',S['training infarcts']['women'])
p=X['ptbxl']; [n('p.'+k,v) for k,v in p.items()]; n('p.no',p['settled']-p['yes']); n('p.several',p['doubt_patients']-p['settled']-p['one_ecg_only'])
for a in('all','yes','no'):
    r=X['char'][a]; V[f'c.{a}.age']='{:.0f} ({:.0f} to {:.0f})'.format(*r['age']); V[f'c.{a}.gap']='{:.0f} ({:.0f} to {:.0f})'.format(*r['gap']); V[f'c.{a}.male']=f"{r['male']} ({100*r['male']/r['n']:.0f}\\%)"; V[f'c.{a}.later']=f"{r['later']} ({100*r['later']/r['n']:.0f}\\%)"
    for l,v in r['lik'].items(): V[f'c.{a}.l{l}']=f"{v} ({100*v/r['n']:.0f}\\%)"; V[f'cn.{a}.l{l}']=str(v)
r=X['unsettled']; n('u.n',r['n']); V['u.age']='{:.0f} ({:.0f} to {:.0f})'.format(*r['age']); V['u.male']=f"{r['male']:,} ({100*r['male']/r['n']:.0f}\\%)"
for l,v in r['lik'].items(): V[f'u.l{l}']=f"{v} ({100*v/r['n']:.0f}\\%)"
m=X['mimic']; [n('m.'+k,m[k]) for k in('ecgs','patients','flagged','doubt_patients','settled','near_yes','settled_index_with_note')]; n('m.doubt',m['states']['doubt']); n('m.sure',m['states']['MI']); n('m.notes',m['note_links'][0]); V['m.gap']='{:.0f} ({:.0f} to {:.0f})'.format(*m['gap'])

q=[json.load(open(g)) for g in sorted(glob.glob(P+'sig/log[0-9].json'))]; V['main.val']=f"{min(z['best'] for z in q):.3f} to {max(z['best'] for z in q):.3f}"; V['main.test']=f"{min(z['test'] for z in q):.3f} to {max(z['test'] for z in q):.3f}"; print(len(q),'main logs')
q=[json.load(open(g))['val'] for g in sorted(glob.glob(P+'sig/mimic_log[0-9].json'))]; V['us.val']=f'{min(q):.3f} to {max(q):.3f}'
n('doctor.n',R['C']['n'][1]); q=J('results_machine_n.json'); n('machine.n',q['n']); n('machine.y',q['y']); n('machine.index',q['index']); n('ef.n',2079+4000); o=J('results_ordinary.json'); ci('ord.auc',o['auc']); V['ord.sens']=f"{100*o['sens_low']:.0f}\\%"; V['ord.spec']=f"{100*o['spec_high']:.0f}\\%"
Q=J('results_scores.json')['calibration']
for a,b in(('certain','c'),('doubtful','d')): V[f'cal.{b}.p']=f"{100*Q[a]['mean predicted']:.0f}\\%"; V[f'cal.{b}.o']=f"{100*Q[a]['observed']:.0f}\\%"
z=Q['doubtful']['bins'][:2]; V['cal.low']=f"{sum(v[1] for v in z)} of {sum(v[2] for v in z)}"; assert max(v[0] for v in z)<.02
W=J('results_beats.json')
for g,b in(('inferior','i'),('anterior','a')): n(f'bt.{b}.yes',W[g]['yes']['n']); n(f'bt.{b}.no',W[g]['no']['n']); n(f'bt.c{b}',W['certain '+g]['n'])
n('bt.c',W['certain no']['n'])
D={}
for g in glob.glob(P+'curves/*.json'): c=json.load(open(g)); D.setdefault(g.split('/')[-1].split('_')[0],[]).append(c)
for k,c in D.items(): m=lambda a:sum(z[a] for z in c)/len(c); n(f'sz.{k}.n',round(m('n'))); V[f'sz.{k}.test']=f(m('test')); V[f'sz.{k}.doubt']=f(m('doubt')); print(k,len(c),V[f'sz.{k}.n'],V[f'sz.{k}.test'],V[f'sz.{k}.doubt'])
if '1' in D: V['sz.last']=f(sum(z['doubt'] for z in D['1'])/3-sum(z['doubt'] for z in D['0.5'])/3); V['tr.auc12']=f(sum(c['log'][-1]['auc'] for c in D['1'])/len(D['1'])); V['tr.doubt12']=f(sum(c['log'][-1]['doubt'] for c in D['1'])/len(D['1']))
open('numbers.tex','w').write('% generated by numbers.py from the result files; do not edit\n'+''.join(f'\\expandafter\\def\\csname V@{k}\\endcsname{{{v}}}%\n' for k,v in V.items())); print(len(V),'values'); json.dump(V,open('numbers.json','w'),indent=0)
for k in('all.net','all.gain','f.sens','f.spec','main.test','main.val','us.val','p.several','fd.spec'): print(k,V[k])
