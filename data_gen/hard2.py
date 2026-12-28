"""TRAINING data above difficulty 3: blood relations (long chains + distractors) and multi-step arithmetic, with code-written solutions."""
import random,math,json,sys,collections as C
from fractions import Fraction as F
sys.path.insert(0,'data_gen')
from families import L
M="Ajay Amit Anil Arnav Asif Chetan Deepak Gopal Hari Irfan Jatin Lokesh Mahesh Mohit Naveen Neeraj Prakash Rajat Rohit Sachin Sameer Sunil Vijay Vinod".split()
W="Aditi Anita Bela Ekta Esha Geeta Hema Jaya Komal Lata Naina Pallavi Payal Rekha Ritu Sarita Seema Swati Tara Uma Yamini".split()
REL={'S':'husband wife','U':'father mother','D':'son daughter','UD':'brother sister','UU':'grandfather grandmother','DD':'grandson granddaughter','UUD':'uncle aunt','UUDS':'uncle aunt','UDD':'nephew niece','SUDD':'nephew niece','UUDD':'cousin cousin','SU':'father-in-law mother-in-law','DS':'son-in-law daughter-in-law','SUD':'brother-in-law sister-in-law','UDS':'brother-in-law sister-in-law','SUDS':'brother-in-law sister-in-law'}
VOC="father, mother, son, daughter, brother, sister, grandfather, grandmother, grandson, granddaughter, uncle, aunt, nephew, niece, husband, wife, cousin, father-in-law, mother-in-law, son-in-law, daughter-in-law, brother-in-law, sister-in-law"
def blood(r):
    pool={'M':r.sample(M,12),'F':r.sample(W,12)};sex={};par={};sp={}
    def new(s):x=pool[s].pop();sex[x]=s;return x
    def wed(x):y=new('F' if sex[x]=='M' else 'M');sp[x]=y;sp[y]=x
    a=new('M');wed(a);lay=[a]
    for g in range(r.choice([2,3])):
        nx=[]
        for x in lay:
            for _ in range(r.choice([1,2,2])):
                if len(sex)>11:break
                k=new(r.choice('MF'));par[k]={x,sp[x]};nx.append(k)
                if len(sex)<12 and r.random()<.8:wed(k)
        lay=[k for k in nx if k in sp]
    st={'U':lambda x:par.get(x,set()),'D':lambda x:{k for k in par if x in par[k]},'S':lambda x:{sp[x]} if x in sp else set()}
    def rel(a,b):                                            # what a is to b: shortest named path from b to a
        for n in(1,2,3,4):
            for p,w in REL.items():
                if len(p)!=n:continue
                T=[(b,)]
                for m in p:T=[t+(y,) for t in T for y in st[m](t[-1]) if y not in t]
                if any(t[-1]==a for t in T):return w.split()[sex[a]=='F']
        return None
    sib=lambda x:{y for y in par if y!=x and x in par and par[y]==par[x]}
    adj={x:st['U'](x)|st['D'](x)|st['S'](x)|sib(x) for x in sex}
    def path(a,b):
        Q=[[a]];seen={a}
        while Q:
            p=Q.pop(0)
            if p[-1]==b:return p
            for y in sorted(adj[p[-1]],key=lambda _:r.random()):
                if y not in seen:seen.add(y);Q.append(p+[y])
    C_=[]
    for a in sex:
        for b in sex:
            if a!=b:
                p=path(a,b)
                if p and 4<=len(p)<=6 and all(rel(a,x) for x in p[1:]):C_.append(p)
    if not C_:return blood(r)
    p=r.choice(C_);a,b=p[0],p[-1];s=[]
    say=lambda x,y:f"{x} is the {rel(x,y)} of {y}." if r.random()<.6 else f"{x} is {y}'s {rel(x,y)}."
    used=set()
    for x,y in zip(p,p[1:]):s.append(say(x,y) if r.random()<.5 else say(y,x));used|={frozenset((x,y))}
    ch=[(x,y) for x in sex for y in adj[x] if frozenset((x,y)) not in used and ({x,y}-set(p))];r.shuffle(ch);nd=0
    for x,y in ch:
        if frozenset((x,y)) in used or nd>=r.randint(1,4):continue
        used.add(frozenset((x,y)));s.append(say(x,y));nd+=1
    txt=" ".join(s)
    for x in p:                                              # gender must be stated by the text
        if not any(f"{x} is " in t for t in s):s.append(f"{x} is {'male' if sex[x]=='M' else 'female'}.")
    r.shuffle(s);ans=rel(a,b);sol=[f"Chain of links: {' - '.join(p)}. Other statements can be ignored."]
    cur=rel(a,p[1])
    for x,y in zip(p[1:],p[2:]):n=rel(a,y);sol.append(f"{a} is {x}'s {cur} and {x} is {y}'s {rel(x,y)}, so {a} is {y}'s {n}.");cur=n
    return f"Read these facts about a family. {' '.join(s)} Assume every marriage is between a man and a woman, nobody has married more than once, there are no step- or half-relations, and there are no family links other than those implied by the statements. What is {a} to {b}? Complete the sentence \"{a} is {b}'s ____.\" Choose one word from: {VOC}. Answer with just the word.",ans,"word","\n".join(sol)
def N(v):
    v=F(v);q=math.floor(abs(v)*100+F(1,2));s=f"{q//100}.{q%100:02d}".rstrip('0').rstrip('.');return('-' if v<0 and q else '')+s
def arith(r):
    k=r.randrange(7);T="Answer with just the number, rounded to 2 decimal places if needed."
    if k==0:
        a,b,t=r.randint(8,20),r.randint(10,30),r.randint(2,4);w=t*(F(1,a)+F(1,b));x=(1-w)*b
        if w>=1:return arith(r)
        p,q=r.sample(M,2);return f"{p} can finish a job in {a} days and {q} in {b} days. They work together for {t} days, then {p} leaves. How many more days does {q} need to finish the job? {T}",N(x),"decimal",f"Together in one day: 1/{a} + 1/{b} = {F(1,a)+F(1,b)}.\nIn {t} days: {w}. Work left: 1 - {w} = {1-w}.\n{q} alone: {1-w} x {b} = {N(x)} days."
    if k==1:
        m,d,e,c=r.choice([25,40,50,60,80]),r.choice([5,10,15,20]),r.choice([5,10]),r.randint(3,40)*50;mp=F(c*(100+m),100);s1=mp*F(100-d,100);s2=s1*F(100-e,100);g=s2-c
        if g<=0:return arith(r)
        return f"A shopkeeper marks an item that cost him ₹{c} at {m}% above cost, then gives a discount of {d}% followed by a further {e}% on the reduced price. What is his profit in rupees? {T}",N(g),"decimal",f"Marked price = {c} x {N(F(100+m,100))} = {N(mp)}.\nAfter {d}% off: {N(mp)} x {N(F(100-d,100))} = {N(s1)}.\nAfter {e}% more off: {N(s1)} x {N(F(100-e,100))} = {N(s2)}.\nProfit = {N(s2)} - {c} = {N(g)}."
    if k==2:
        d,u,v=r.randint(4,30)*10,r.randint(4,12)*10,r.randint(3,9)*10
        if u==v:return arith(r)
        t=F(d,u)+F(d,v);a=2*d/t;return f"A car goes from P to Q, {d} km away, at {u} km/h and returns at {v} km/h. What is its average speed for the whole trip in km/h? {T}",N(a),"decimal",f"Time out = {d}/{u} h, time back = {d}/{v} h. Total = {t} h.\nTotal distance = {2*d} km.\nAverage speed = {2*d} / ({t}) = {N(a)} km/h."
    if k==3:
        n,a,b,m=r.randint(8,30),r.randint(20,60),r.randint(20,60),r.randint(5,20);x,y=r.randint(30,90),r.randint(10,29);t=n*a+m*b;z=t-x+y;A=F(z,n+m)
        return f"A class of {n} students has an average mark of {a} and another class of {m} students has an average mark of {b}. When the classes are combined, it is found that one mark was entered as {x} instead of {y}. What is the correct average of all the students? {T}",N(A),"decimal",f"Total before correction = {n} x {a} + {m} x {b} = {n*a} + {m*b} = {t}.\nCorrect total = {t} - {x} + {y} = {z}.\nStudents = {n+m}.\nAverage = {z} / {n+m} = {N(A)}."
    if k==4:
        P,R,n=r.randint(2,40)*500,r.choice([4,5,8,10,12,20]),r.choice([2,3]);A=P*F(100+R,100)**n;S=F(P*R*n,100);d=A-P-S
        if (A*100).denominator!=1:return arith(r)
        return f"What is the difference in rupees between compound interest (compounded yearly) and simple interest on ₹{P} for {n} years at {R}% per year? {T}",N(d),"decimal",f"Simple interest = {P} x {R} x {n} / 100 = {N(S)}.\nCompound amount = {P} x {N(F(100+R,100))}^{n} = {N(A)}; compound interest = {N(A)} - {P} = {N(A-P)}.\nDifference = {N(A-P)} - {N(S)} = {N(d)}."
    if k==5:
        a,b,c=r.randint(2,7),r.randint(2,7),r.randint(2,7);u=r.randint(20,300)*10;s=(a+b+c)*u;d=(a-c)*u
        if d<=0:return arith(r)
        p,q,w=r.sample(W,3);return f"{p}, {q} and {w} share some money in the ratio {a} : {b} : {c}. {p} gets ₹{d} more than {w}. How much money was shared in total, in rupees? Answer with just the integer.",s,"integer",f"{p} has {a} parts and {w} has {c}: the difference is {a-c} part{'s' if a-c>1 else ''} = {d}.\nOne part = {d} / {a-c} = {u}.\nTotal parts = {a+b+c}, so the total = {a+b+c} x {u} = {s}."
    l,s,b=r.randint(8,40)*10,r.randint(8,20)*5,r.randint(10,60)*10;v=F(s*5,18);t=(l+b)/v
    return f"A train {l} m long runs at {s} km/h. How many seconds does it take to cross a bridge {b} m long completely? {T}",N(t),"decimal",f"Distance = {l} + {b} = {l+b} m.\nSpeed = {s} x 5/18 = {v} m/s.\nTime = {l+b} / ({v}) = {N(t)} s."
if __name__=="__main__":
    n=int(sys.argv[1]);out=[]
    for f in(blood,arith):
        r=random.Random("hard2-"+f.__name__);S=set()
        while len(S)<n:
            q,a,t,s=f(r)
            if q not in S:S.add(q);out.append(dict(question=q,solution=f"{s}\nANSWER: {a}",answer=str(a),answer_type=t,family=f.__name__,src="hard"))
    with open('data_gen/hard2.jsonl','w',encoding='utf-8',newline='\n') as h:
        for x in out:h.write(json.dumps(x,ensure_ascii=False)+'\n')
    print(len(out),C.Counter(x['answer'] for x in out if x['family']=='blood').most_common(25))
