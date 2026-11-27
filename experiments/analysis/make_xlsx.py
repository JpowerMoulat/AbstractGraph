import json
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from pathlib import Path
HERE=Path(__file__).resolve().parent
R=str(HERE.parent/'results')+'/'
L={'qwen3.7-flash':'Q','deepseek-v4.1-flash':'D','claude-haiku-5-5':'H','gpt-6.1-sol':'G'}
DI=['data_parsing','prompt_engineering','imputation']; DT=['pattern_summary','task_extraction','pattern_merge','prompt_engineering','transformation']
D=json.load(open(HERE/'data.json'))
refdi=json.load(open(R+'reference/unidm_di_valid_gpt-6.1-sol_e4ff854e60d67fad.json')); refdt=json.load(open(R+'reference/unidm_dt_bing_gpt-6.1-sol_b8c7453d48f10424.json'))

F='Arial'; blue=Font(name=F,size=10,color='0000FF'); black=Font(name=F,size=10); bold=Font(name=F,size=10,bold=True); hdr=Font(name=F,size=10,bold=True,color='FFFFFF')
hfill=PatternFill('solid',fgColor='1F3A5F'); grey=PatternFill('solid',fgColor='F2F2F2'); yellow=PatternFill('solid',fgColor='FFFF00')
thin=Side(style='thin',color='D0D0D0'); box=Border(bottom=thin)
wb=Workbook()

def header(ws,row,cols):
    for i,c in enumerate(cols,1):
        x=ws.cell(row,i,c); x.font=hdr; x.fill=hfill; x.alignment=Alignment(wrap_text=True,vertical='center')
def put(ws,r,c,v,fmt=None,inp=True):
    x=ws.cell(r,c,v); x.font=(blue if inp else black) if not (isinstance(v,str) and v.startswith('=')) else black
    if fmt: x.number_format=fmt
    x.border=box; return x
ACC='0.0%'; COST='$0.000000'; USD='$#,##0.00'; X='0.0"×"'; INT='#,##0'

def runs_sheet(name,title,ref,reflabel,rows,refsearch):
    ws=wb.create_sheet(name)
    ws['A1']=title; ws['A1'].font=Font(name=F,size=13,bold=True)
    ws['A2']='Blue = recorded from the result files and run logs. Black = formula. Configuration: one letter per module in pipeline order (Q Qwen 3.7 Flash, D DeepSeek V4.1 Flash, H Claude Haiku 5.5, G GPT 6.1 Sol). Accuracy is on the queries the search ran on.'
    ws['A2'].font=Font(name=F,size=9,italic=True); 
    header(ws,4,['System','Seed','Choice','Configuration','Accuracy','Cost per query ($)','Meets threshold (≥ 99% of reference)','Cheaper than reference (×)','Search cost ($)','Time (min)','Break-even (queries)','Stopped by','Note'])
    # reference row at 5
    r=5
    for c,v,f in [(1,'Reference',None),(2,None,None),(3,'all GPT 6.1 Sol',None),(4,'G'*len(reflabel),None),(5,ref['accuracy'],ACC),(6,ref['mean_cost'],COST),(9,refsearch,USD)]: put(ws,r,c,v,f)
    put(ws,r,12,'reference'); put(ws,r,13,'Search cost = what the reference run billed; SCOPE does not count it in its own budget, as in the paper.')
    for c in range(1,14): ws.cell(r,c).fill=grey
    for sysn,seed,choice,cfg,acc,cost,sc,tm,stop,note in rows:
        r+=1
        put(ws,r,1,sysn); put(ws,r,2,seed); put(ws,r,3,choice); put(ws,r,4,cfg); put(ws,r,5,acc,ACC); put(ws,r,6,cost,COST)
        put(ws,r,7,f'=IF(E{r}>=0.99*$E$5,"yes","no")',inp=False)
        put(ws,r,8,f'=$F$5/F{r}',X,inp=False)
        put(ws,r,9,sc,USD); put(ws,r,10,tm,'0.0')
        put(ws,r,11,f'=IF($F$5>F{r},I{r}/($F$5-F{r}),"n/a")',INT,inp=False)
        put(ws,r,12,stop); put(ws,r,13,note)
    for i,w in enumerate([14,7,26,14,10,13,16,14,12,10,13,24,70],1): ws.column_dimensions[get_column_letter(i)].width=w
    ws.row_dimensions[4].height=44; ws.freeze_panes='A5'
    return ws,r

# ---- DI rows
meta={'est':([1.12,1.12,0.98],[5.7,5.7,4.8],['every configuration tried from the best one']*3,['','Ebocs seed 43 measured QQH at 75.0%, just under the threshold, so its cheapest passing configuration is HQH.','']),
 'scope':([0.5239819699999997,1.8114899799999973,1.521650110000002],[20.4,43.1,37.7],['iteration limit (100)','early stop (patience 15 × queries)','early stop (patience 15 × queries)'],['Earlier protocol: 100-iteration limit, no early stop.','','']),
 'sel':([2.718483450000005,2.7669587899999954,3.9690203900000047],[11.1,10.1,11.2],['converged']*3,['','',''])}
names={'est':'Ebocs','scope':'SCOPE','sel':'LLMSelector'}
rows=[]
for k in ('est','scope','sel'):
    for i,p in enumerate(D['di'][k]):
        sc,tm,st,nt=meta[k][0][i],meta[k][1][i],meta[k][2][i],meta[k][3][i]
        rows.append((names[k],p['seed'],'cheapest above threshold' if k=='est' else 'returned',p['cfg'],p['acc'],p['cost'],sc,tm,st,nt))
ws1,last1=runs_sheet('Imputation runs','UniDM data imputation: configuration returned by each system',refdi['summary'],'GGG',rows,refdi['billed'])
# ---- DT rows
f=D['dt']['estfront']; thr=0.99*refdt['summary']['accuracy']
best=f[-1]; cheap=[p for p in f if p['acc']>=thr][0]
rows=[('Ebocs',0,'highest accuracy on frontier',best['cfg'],best['acc'],best['cost'],3.075986310000001,97.7,'every configuration tried from the best one','Library default seed (0); run made before the experiment had seeds.'),
('Ebocs',0,'cheapest above threshold',cheap['cfg'],cheap['acc'],cheap['cost'],3.075986310000001,97.7,'every configuration tried from the best one','Same run as the row above.'),
('SCOPE',42,'returned',D['dt']['scope_final']['cfg'],D['dt']['scope_final']['acc'],D['dt']['scope_final']['cost'],5.002336979999993,94.1,'search budget spent','Two attempts (the first was interrupted); time is the final attempt only.'),
('LLMSelector',42,'returned (no diagnoser)',D['dt']['sel']['cfg'],D['dt']['sel']['acc'],D['dt']['sel']['cost'],3.6232287899999944,25.0,'converged','Diagnoser off on transformation; on for imputation. Time is the final attempt.')]
ws2,last2=runs_sheet('Transformation runs','UniDM data transformation: configuration returned by each system',refdt['summary'],'GGGGG',rows,refdt['billed'])

# ---- frontiers
ws=wb.create_sheet('Frontiers'); ws['A1']='Configurations measured by the systems (cost per query, accuracy on the search queries)'; ws['A1'].font=Font(name=F,size=13,bold=True)
header(ws,3,['Pipeline','System','Seed','Configuration','Accuracy','Cost per query ($)','Cheaper than reference (×)'])
r=3
def fr(pipe,sysn,seed,cfg,acc,cost,refcell):
    global r
    r+=1; put(ws,r,1,pipe); put(ws,r,2,sysn); put(ws,r,3,seed); put(ws,r,4,cfg); put(ws,r,5,acc,ACC); put(ws,r,6,cost,COST); put(ws,r,7,f'={refcell}/F{r}',X,inp=False)
for p in D['di']['estfront']: fr('Imputation','Ebocs frontier',p['seed'],p['cfg'],p['acc'],p['cost'],"'Imputation runs'!$F$5")
for p in D['dt']['estfront']: fr('Transformation','Ebocs frontier',0,p['cfg'],p['acc'],p['cost'],"'Transformation runs'!$F$5")
for p in D['dt']['scope_meas']: fr('Transformation','SCOPE measured (passed threshold)',42,p['cfg'],p['acc'],p['cost'],"'Transformation runs'!$F$5")
for i,w in enumerate([15,32,7,14,10,16,16],1): ws.column_dimensions[get_column_letter(i)].width=w
ws.row_dimensions[3].height=30; ws.freeze_panes='A4'

# ---- noise raw + summary
raw=[]
for s in (42,43,44):
    d=json.load(open(R+f'scope/unidm_di_seed{s}_result.json'))
    for p in d['frontier']['measured']: raw.append((''.join(L[p['config'][k]] for k in DI),'SCOPE',s,p['accuracy']))
    d=json.load(open(R+f'ebocs/unidm_di_seed{s}_result.json'))
    for p in d['measured']: raw.append((''.join(L[x] for x in p['config']),'Ebocs',s,p['accuracy']))
    d=json.load(open(R+f'llmselector/unidm_di_seed{s}_result.json')); c=d['final']['config']
    raw.append((''.join(L[c[k]] for k in DI),'LLMSelector',s,d['final']['observed_accuracy']))
wr=wb.create_sheet('Noise raw'); wr['A1']='Every accuracy measurement of a configuration on the 156 imputation queries, seeds 42–44'; wr['A1'].font=Font(name=F,size=13,bold=True)
header(wr,3,['Configuration','System','Seed','Accuracy'])
for i,(c,sy,sd,a) in enumerate(raw,4):
    put(wr,i,1,c); put(wr,i,2,sy); put(wr,i,3,sd); put(wr,i,4,a,ACC)
last=3+len(raw)
for i,w in enumerate([16,16,7,10],1): wr.column_dimensions[get_column_letter(i)].width=w
wr.freeze_panes='A4'
wn=wb.create_sheet('Noise',1); wn['A1']='Measurement noise: the same configuration measured in different runs (imputation, 156 queries)'; wn['A1'].font=Font(name=F,size=13,bold=True)
wn['A2']='One query is 1/156 = 0.64 points. Differences between measurements of one configuration most likely come from the models\' own sampling randomness.'; wn['A2'].font=Font(name=F,size=9,italic=True)
wn['G3']='Queries in search set'; wn['G3'].font=bold; put(wn,3,8,156,INT)
header(wn,5,['Configuration','Times measured','Lowest accuracy','Highest accuracy','Spread (points)','Spread (queries)'])
import collections
cnt=collections.Counter(c for c,*_ in raw)
cfgs=[c for c,n in cnt.most_common() if n>=2]
rg=lambda col:f"'Noise raw'!${col}$4:${col}${last}"
for i,c in enumerate(cfgs,6):
    put(wn,i,1,c)
    put(wn,i,2,f'=COUNTIF({rg("A")},A{i})',INT,inp=False)
    put(wn,i,3,f'=_xlfn.MINIFS({rg("D")},{rg("A")},A{i})',ACC,inp=False)
    put(wn,i,4,f'=_xlfn.MAXIFS({rg("D")},{rg("A")},A{i})',ACC,inp=False)
    put(wn,i,5,f'=(D{i}-C{i})*100','0.0',inp=False)
    put(wn,i,6,f'=ROUND((D{i}-C{i})*$H$3,0)',INT,inp=False)
nl=5+len(cfgs)
wn.cell(nl+2,1,'Configurations measured at least twice are listed; the full list is on "Noise raw". SCOPE entries are the configurations on its measured frontier.').font=Font(name=F,size=9,italic=True)
for i,w in enumerate([16,14,16,16,16,16,22,8],1): wn.column_dimensions[get_column_letter(i)].width=w
wn.row_dimensions[5].height=30

# ---- notes
wo=wb.create_sheet('Notes',0)
wo['A1']='Optimizer comparison on UniDM: Ebocs, SCOPE, LLMSelector'; wo['A1'].font=Font(name=F,size=14,bold=True)
lines=[('Sheets',''),('Imputation runs','One row per system and seed (42, 43, 44): the configuration returned, accuracy, cost, search cost, time, break-even.'),('Transformation runs','One run per system (Ebocs seed 0, SCOPE and LLMSelector seed 42).'),('Frontiers','The configurations Ebocs measured, and SCOPE\'s passing configurations on transformation.'),('Noise / Noise raw','The same configuration measured in several runs, and the spread.'),('',''),
('Method',''),('Pipelines','UniDM data imputation (3 modules, Restaurant data, 156 queries); UniDM data transformation (5 modules, TDE data, 102 queries). Prompts rebuilt from the UniDM paper and sized to the token counts in SCOPE\'s cache, so absolute numbers do not compare with the SCOPE paper.'),('Model pool','Q Qwen 3.7 Flash (thinking off), D DeepSeek V4.1 Flash, H Claude Haiku 5.5, G GPT 6.1 Sol. A configuration is one letter per module in pipeline order.'),('Reference','Every module on GPT 6.1 Sol. SCOPE\'s threshold is 99% of its accuracy.'),('Budgets','Imputation $2 (LLMSelector cap $4); transformation $5 (cap $10). Costs are billed USD.'),('Final choice','SCOPE and LLMSelector return one configuration. For Ebocs the cheapest frontier configuration at or above 99% of the reference accuracy is used; its whole frontier is on "Frontiers".'),('',''),
('Limits',''),('In-sample','Accuracy is measured on the queries the search ran on, for every system. Held-out splits (imputation test 86, transformation Stack Overflow 710) have not been used yet.'),('Seeds','Imputation has three seeds per system; transformation has one run per system. SCOPE seed 42 on imputation used a 100-iteration limit and no early stop (earlier protocol).'),('Objectives','SCOPE minimises cost above a quality threshold; Ebocs returns a frontier; LLMSelector maximises accuracy and treats price only as a cap.'),('Diagnoser','LLMSelector used its Haiku diagnoser on imputation and none on transformation.'),('Cost scope','SCOPE excludes the reference run; Ebocs includes its load-estimator calls; LLMSelector includes the diagnoser.'),('Source','Result files in experiments/results and run logs in experiments/logs, runs of 19–25 November 2026.')]
for i,(a,b) in enumerate(lines,3):
    wo.cell(i,1,a).font=bold if b=='' or a in('Sheets','Method','Limits') else black
    c=wo.cell(i,2,b); c.font=black; c.alignment=Alignment(wrap_text=True,vertical='top')
wo.column_dimensions['A'].width=22; wo.column_dimensions['B'].width=120
del wb['Sheet']
wb.save(HERE.parent/'exports'/'optimizer_results.xlsx')
print('saved',last1,last2,len(raw),len(cfgs))
