"""TRAINING puzzle types written by the team. Answers are computed by code. None of the 12 probe 'unseen' types appear here."""
import itertools, math, random
NAMES="Aarav Aditi Ajay Amit Anil Anita Arnav Asif Bela Chetan Deepak Ekta Esha Geeta Gopal Hari Hema Irfan Jatin Jaya Kiran Komal Lata Lokesh Mahesh Mohit Naina Naveen Neeraj Pallavi Payal Prakash Rajat Rekha Ritu Rohit Sachin Sameer Sarita Seema Sunil Swati Tara Uma Vijay Vinod Yamini".split()
L=lambda x:", ".join(x[:-1])+" and "+x[-1]
o=lambda n:f"{n}{'th' if 10<=n%100<=20 else {1:'st',2:'nd',3:'rd'}.get(n%10,'th')}"
A2Z="ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def queue(r):
    a,b=r.randint(3,30),r.randint(3,30);n=r.choice(NAMES);k=r.randrange(3)
    if k==0:return f"In a queue, {n} is {o(a)} from the front and {o(b)} from the back. How many people are in the queue?",a+b-1,"integer"
    if k==1:
        t=a+b-1;return f"{t} students stand in a row. {n} is {o(a)} from the left end. What is {n}'s position from the right end?",b,"integer"
    m=r.choice([x for x in NAMES if x!=n]);g=r.randint(2,12);return f"In a row of children facing the stage, {n} is {o(a)} from the left and {m} is {o(b)} from the right. {n} stands to the left of {m} and there are exactly {g} children between them. How many children are in the row?",a+b+g,"integer"
def ages(r):
    p,q=r.sample(NAMES,2);x=r.randint(6,20);k=r.randint(2,4);y=x*k;t=r.randint(2,12);w=r.randrange(3)
    if w==0:return f"{p} is {k} times as old as {q}. The sum of their ages is {x+y} years. How old will {p} be after {t} years?",y+t,"integer"
    if w==1:return f"{p} is {y-x} years older than {q}. {t} years from now, the sum of their ages will be {x+y+2*t}. How old is {q} now?",x,"integer"
    s=r.randint(1,x-3);return f"The present ages of {p} and {q} add up to {x+y} years. {s} years ago, {p} was {y-x} years older than {q}. What is {p}'s present age?",y,"integer"
def inequality(r):
    v=r.sample("PQRSTUVW",5);op=[r.choice([">","<"]) for _ in range(4)];s=" ".join(f"{a} {b}" for a,b in zip(v,op))+" "+v[4]
    i,j=sorted(r.sample(range(5),2));seg=set(op[i:j]);a,b=v[i],v[j]
    ans="cannot" if len(seg)>1 else a if seg=={">"} else b
    return f"The letters stand for numbers, and it is given that {s}. Which is definitely greater, {a} or {b}? Answer with the letter, or with the word cannot if it cannot be determined.",ans,"word"
def letterpos(r):
    a,b=r.randint(5,20),r.randint(1,9);d=r.choice(["left","right"]);e=r.choice(["left","right"]);p=a-1 if e=="left" else 26-a;q=p-b if d=="left" else p+b
    if not 0<=q<26:return letterpos(r)
    return f"In the English alphabet written from A to Z in a row, which letter is {o(b)} to the {d} of the letter that is {o(a)} from the {e} end?",A2Z[q],"word"
def customop(r):
    a,b,c=[r.randint(2,9) for _ in range(3)];p,q,s=r.randint(1,4),r.randint(1,4),r.randint(-5,9);f=lambda x,y:p*x+q*y+s if k else x*y+p*x-q*y
    k=r.randrange(2);d=f"a # b = {p}a + {q}b {'+' if s>=0 else '-'} {abs(s)}" if k else f"a # b = ab + {p}a - {q}b"
    return f"A new operation is defined by {d}. Find the value of ({a} # {b}) # {c}.",f(f(a,b),c),"integer"
def bells(r):
    v=r.sample([4,6,8,9,10,12,15,18,20,24],3);l=math.lcm(*v);h,m=r.randint(6,10),r.choice([0,15,30]);
    if l>300:return bells(r)
    t=h*60+m+l;return f"Three bells ring at intervals of {v[0]}, {v[1]} and {v[2]} minutes. They ring together at {h:02d}:{m:02d}. At what time will they next ring together?",f"{t//60:02d}:{t%60:02d}","time"
def digits(r):
    n=r.randint(12,98);a,b=divmod(n,10)
    if a==b or b==0:return digits(r)
    return f"The digits of a two-digit number add up to {a+b}. When the digits are interchanged, the number {'increases' if b>a else 'decreases'} by {abs(9*(b-a))}. What is the original number?",n,"integer"
def notes(r):
    a,b,c=r.randint(2,12),r.randint(2,12),r.randint(1,3);x,y=r.sample([5,10,20,50,100],2)
    return f"A box holds only ₹{x} and ₹{y} notes. There are {a+b} notes in all, worth ₹{a*x+b*y}. How many ₹{x} notes are there?",a,"integer"
def handshake(r):
    n=r.randint(5,14);k=r.randrange(3)
    if k==0:return f"At a meeting of {n} people, everyone shakes hands exactly once with everyone else. How many handshakes take place?",n*(n-1)//2,"integer"
    if k==1:return f"At a party every guest shook hands once with every other guest, and there were {n*(n-1)//2} handshakes. How many guests were there?",n,"integer"
    return f"{n} married couples attend a dinner. Each person shakes hands with everyone except their own spouse. How many handshakes take place?",2*n*(2*n-2)//2,"integer"
def floors(r):
    n=5;p=r.sample(NAMES,n);c=[];P=list(itertools.permutations(range(1,n+1)));pos=r.choice(P)
    for i,j in itertools.permutations(range(n),2):
        d=pos[i]-pos[j]
        if d==1:c.append((f"{p[i]} lives immediately above {p[j]}.",lambda s,i=i,j=j:s[i]-s[j]==1))
        if d>1:c.append((f"{p[i]} lives on a higher floor than {p[j]}.",lambda s,i=i,j=j:s[i]>s[j]))
        if d==2:c.append((f"There is exactly one floor between {p[i]} and {p[j]}.",lambda s,i=i,j=j:abs(s[i]-s[j])==2))
    for i in range(n):
        q=r.randint(1,n)
        c.append((f"{p[i]} lives on an {'even' if pos[i]%2==0 else 'odd'}-numbered floor.",lambda s,i=i:s[i]%2==pos[i]%2))
        if q!=pos[i]:c.append((f"{p[i]} does not live on floor {q}.",lambda s,i=i,q=q:s[i]!=q))
    use=uniq(r,c,P)
    if not use:return floors(r)
    k=r.randint(1,n);return f"Five people, {L(p)}, live on different floors of a five-storey building numbered 1 (lowest) to 5 (highest).\n"+num(use)+f"\nWho lives on floor {k}?",p[pos.index(k)],"name"
def uniq(r,c,P):
    r.shuffle(c);S=P;use=[]
    for t in c:
        T=[s for s in S if t[1](s)]
        if len(T)<len(S):use.append(t);S=T
        if len(S)==1:break
    if len(S)>1:return None
    for t in use[:]:
        u=[x for x in use if x is not t]
        if sum(all(x[1](s) for x in u) for s in P)==1:use=u
    r.shuffle(use);return [t for t,_ in use]
num=lambda u:"\n".join(f"{i}. {t}" for i,t in enumerate(u,1))
def matching(r):
    n=4;p=r.sample(NAMES,n);th=r.choice([("plays","sport","cricket hockey tennis chess football kabaddi"),("owns","pet","dog cat parrot rabbit turtle goldfish"),("drives","vehicle","car scooter tractor bus van truck")])
    x=r.sample(th[2].split(),n);P=list(itertools.product(itertools.permutations(range(n)),itertools.permutations(range(n))));co=r.sample("red blue green white yellow".split(),n);t=r.choice(P);c=[]
    for i,j in itertools.product(range(n),repeat=2):
        if t[0][i]!=j:c.append((f"{p[i]} does not have the {x[j]}." if th[0]=="owns" else f"{p[i]} does not {th[0][:-1]} {'the ' if th[0]=='drives' else ''}{x[j]}.",lambda s,i=i,j=j:s[0][i]!=j))
        if t[1][i]!=j:c.append((f"{p[i]}'s favourite colour is not {co[j]}.",lambda s,i=i,j=j:s[1][i]!=j))
        i2=t[0].index(j)
        if t[1][i2]==i:c.append((f"The person whose {th[1]} is {x[j]} likes {co[i]}.",lambda s,i=i,j=j:s[1][s[0].index(j)]==i))
        elif r.random()<.4:c.append((f"The person whose {th[1]} is {x[j]} does not like {co[i]}.",lambda s,i=i,j=j:s[1][s[0].index(j)]!=i))
    use=uniq(r,c,P)
    if not use:return matching(r)
    h=f"Four friends, {L(p)}, each have a different {th[1]} ({L(x)}) and a different favourite colour ({L(co)}).\n"+num(use)
    i=r.randrange(n);return (h+f"\nWhich colour does {p[i]} like?",co[t[1][i]],"word") if r.random()<.5 else (h+f"\nWho has the {th[1]} {x[t[0][i]]}?",p[i],"name")
def remainder(r):
    a,b=r.sample([3,4,5,6,7,8,9,11],2)
    if math.gcd(a,b)>1:return remainder(r)
    n=r.randint(10,a*b+9);s=next(x for x in range(1,a*b+1) if x%a==n%a and x%b==n%b)
    return f"What is the smallest positive whole number that leaves remainder {n%a} when divided by {a} and remainder {n%b} when divided by {b}?",s,"integer"
def pages(r):
    n=r.randint(20,320);return f"The pages of a book are numbered from 1 to {n}. How many digits are printed in total to number all the pages?",sum(len(str(i)) for i in range(1,n+1)),"integer"
def snail(r):
    u=r.randint(3,8);d=r.randint(1,u-1);h=r.randint(12,40);x=t=0
    while True:
        t+=1;x+=u
        if x>=h:break
        x-=d
    return f"A snail is at the bottom of a {h} m deep well. Each day it climbs {u} m and each night it slips back {d} m. On which day does it first reach the top? Give the day number.",t,"integer"
def swaps(r):
    p=r.sample(NAMES,4);it=r.sample("ball book pen key cup bag".split(),4);h=it[:];s=[]
    for _ in range(r.randint(3,6)):
        i,j=r.sample(range(4),2);h[i],h[j]=h[j],h[i];s.append(f"{p[i]} and {p[j]} swap what they are holding.")
    i=r.randrange(4);b=", ".join(f"{a} holds the {x}" for a,x in zip(p,it));return (f"At the start, {b}. Then, in this order: {' '.join(s)} What is {p[i]} holding at the end?",h[i],"word") if r.random()<.5 else (f"At the start, {b}. Then, in this order: {' '.join(s)} Who is holding the {h[i]} at the end?",p[i],"name")
def oddone(r):
    k=r.randrange(4);f,t=[(lambda x:math.isqrt(x)**2==x,"perfect squares"),(lambda x:x>1 and all(x%d for d in range(2,math.isqrt(x)+1)),"prime numbers"),(lambda x:x%7==0,"multiples of 7"),(lambda x:sum(map(int,str(x)))==9,"numbers whose digits add up to 9")][k]
    P=[x for x in range(10,200) if f(x)];N=[x for x in range(10,200) if not f(x)];v=r.sample(P,4);b=r.choice(N);w=v+[b];r.shuffle(w)
    return f"Four of these five numbers are {t} and one is not: {', '.join(map(str,w))}. Which number does not belong?",b,"integer"
def purchase(r):
    q=[r.randint(2,9) for _ in range(3)];c=[r.randint(3,40) for _ in range(3)];it=r.sample("pens notebooks erasers rulers folders markers".split(),3);t=sum(a*b for a,b in zip(q,c));m=(t//100+1)*100
    return f"{r.choice(NAMES)} buys {q[0]} {it[0]} at ₹{c[0]} each, {q[1]} {it[1]} at ₹{c[1]} each and {q[2]} {it[2]} at ₹{c[2]} each, and pays with ₹{m}. How much change is returned, in rupees?",m-t,"integer"
def wordform(r):
    w=r.choice("TRIANGLE COMPUTER MOUNTAIN ELEPHANT HOSPITAL KEYBOARD NOTEBOOK UMBRELLA DISTANCE BIRTHDAY".split());k=r.randrange(3)
    if k==0:s=sorted(w);i=r.randint(2,7);return f"The letters of the word {w} are arranged in alphabetical order. Which letter is {o(i)} from the left?",s[i-1],"word"
    if k==1:return f"How many letters of the word {w} stay in the same position when its letters are arranged in alphabetical order?",sum(a==b for a,b in zip(w,sorted(w))),"integer"
    s=[w[i+1]+w[i] for i in range(0,8,2)];return f"In the word {w}, the first and second letters are interchanged, then the third and fourth, and so on. What is the resulting arrangement of letters?","".join(s),"sequence"
def cheapest(r):
    p=r.sample(NAMES,4);b=r.randint(20,60);v=[b];s=[f"{p[0]} has ₹{b}."]
    for i in range(1,4):
        j=r.randrange(i);d=r.randint(2,15);k=r.randrange(3)
        if k==0:v.append(v[j]+d);s.append(f"{p[i]} has ₹{d} more than {p[j]}.")
        elif k==1:v.append(v[j]-d);s.append(f"{p[i]} has ₹{d} less than {p[j]}.")
        else:v.append(v[j]*2);s.append(f"{p[i]} has twice as much as {p[j]}.")
    if len(set(v))<4 or min(v)<1:return cheapest(r)
    t=s[1:];r.shuffle(t);k=r.randint(1,4);return (" ".join([s[0]]+t)+f" Who has the {['most','second most','third most','least'][k-1]} money?",p[v.index(sorted(v,reverse=True)[k-1])],"name") if r.random()<.6 else (" ".join([s[0]]+t)+" How much money do the four have altogether, in rupees?",sum(v),"integer")
FAMILIES={f.__name__:f for f in (queue,ages,inequality,letterpos,customop,bells,digits,notes,handshake,floors,matching,remainder,pages,snail,swaps,oddone,purchase,wordform,cheapest)}
