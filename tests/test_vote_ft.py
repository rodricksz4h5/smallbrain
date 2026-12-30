"""Voting flow on CPU with a fake model: the real solve() code, no GPU."""
import json,subprocess,sys,tempfile
s=open('submission/older/solve_ft_vote.py',encoding='utf-8').read();s=s[:s.index('import argparse')];ns={'__name__':'x'};exec(compile(s,'v','exec'),ns)
class M:
    def parameters(self):return []
calls=[]
def gen(tok,m,q,sample=0):
    calls.append(sample)
    A={'A':['5','7','7 .','**7**','5'],'B':['','Leela','','',''],'C':['x','y','x','y','z'],'D':['']*5}
    return [f'w\nANSWER: {A[x][sample]}' for x in q],[10]*len(q)
ns['generate']=gen;ns['finish']=lambda t,m,q,x:(['ANSWER: 9' if y=='D' else 'ANSWER: 0' for y in q],[3]*len(q));ns['load_model']=lambda d:(None,M());ns['torch'].cuda.device_count=lambda:1;ns['torch'].cuda.get_device_name=lambda k:'cpu';ns['weight_hashes']=lambda:{}
d=tempfile.mkdtemp();i=d+'/in.jsonl';open(i,'w').write('\n'.join(json.dumps({'id':x,'question':x}) for x in 'ABCD'))
ns['solve'](i,d+'/predictions.csv');got=dict(l.split(',',1) for l in open(d+'/predictions.csv').read().split('\n')[1:] if l)
assert sorted(set(calls))==[0,1,2,3,4];assert got=={'A':'7','B':'Leela','C':'x','D':'9'},got
v=subprocess.run([sys.executable,'starter_kit/small_brain_big_reasoning_starter_kit/validate.py',d+'/predictions.csv',i,d+'/generations.jsonl'],capture_output=True,text=True);print(v.stdout);assert v.returncode==0
ns['VOTE_LIMIT_S']=-1;calls.clear();ns['solve'](i,d+'/predictions.csv');assert set(calls)=={0};print('ALL OK: majority, empty answers, tie to greedy, validator, time guard')
