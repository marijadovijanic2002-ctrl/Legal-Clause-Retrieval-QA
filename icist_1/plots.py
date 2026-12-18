import csv
from pathlib import Path
from statistics import mean
base=Path(__file__).parent
rows=list(csv.DictReader((base/'results.csv').open()))
models={'dense_generic':'MPNet','hybrid_generic':'BM25 + MPNet','hybrid_legalbert':'BM25 + LEGAL-BERT','BM25':'BM25','dense_legalbert':'LEGAL-BERT'}
for delta,name in enumerate(['recall','reranking']):
    lines=[r'\begin{picture}(340,124)']
    def put(x,y,body):
        lines.append(r'\put(%.2f,%.2f){%s}'%(x,y,body))
    def label(x,y,s,side='l'):
        put(x,y,r'\makebox(0,0)[%s]{%s}'%(side,s))
    for i,(key,title) in enumerate(models.items()):
        label(0,94-20*i,title)
    for j,(dataset,title) in enumerate([('LegalBenchRAG','LegalBench-RAG'),('CUAD','CUAD')]):
        start=100+124*j
        zero=start+66*delta
        label(start+57,116,r'\textbf{'+title+'}','c')
        put(zero,5,r'\rule{.4pt}{99pt}')
        for i,key in enumerate(models):
            def avg(mode):
                return mean(float(r['recall']) for r in rows if r['dataset']==dataset and r['retriever']==key and (mode is None or r['rerank']==mode))
            v=avg('1')-avg('0') if delta else avg(None)
            w=v*(216 if delta else 306)
            y=94-20*i
            put(min(zero,zero+w),y-3,r'\rule{%.2fpt}{6pt}'%abs(w))
            label(zero+w+(3 if v>=0 else -3),y,'$'+format(v,'+.3f' if delta else '.3f')+'$','l' if v>=0 else 'r')
    (base/(name+'.tex')).write_text('\n'.join(lines+[r'\end{picture}'])+'\n')
