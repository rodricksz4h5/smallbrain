"""20 further TRAINING types for round 3. None resembles the probe's unseen types. Answers come from direct simulation or enumeration."""
import itertools as I,math,random
from fractions import Fraction as F
from families import NAMES,L,o
A="ABCDEFGHIJKLMNOPQRSTUVWXYZ"
def clockangle(r):
    h,m=r.randint(1,12),r.randrange(0,60,2);d=abs(F(60*(h%12)+m,2)-6*m);d=min(d,360-d);return f"What is the smaller angle, in degrees, between the hour hand and the minute hand of a clock at {h}:{m:02d}?",int(d),"integer"
def socks(r):
    c=r.sample("red blue black white green grey".split(),r.randint(3,5));v=[r.randint(3,12) for _ in c];k=r.randint(2,3);T=sum(min(x,k-1) for x in v)+1
    if r.random()<.5:return f"A dark drawer holds {L([f'{n} {x} socks' for n,x in zip(v,c)])}. Without looking, how many socks must be taken out to be certain of having at least {k} of the same colour?",T,"integer"
    j=r.randrange(len(c));return f"A bag holds {L([f'{n} {x} balls' for n,x in zip(v,c)])}. Without looking, what is the smallest number of balls that must be drawn to be certain of getting at least {k} {c[j]} balls?",sum(v)-v[j]+k,"integer"
def switches(r):
    n,m=r.randint(12,40),r.randint(3,6);on=[0]*(n+1)
    for p in range(1,m+1):
        for i in range(p,n+1,p):on[i]^=1
    return f"{n} lamps numbered 1 to {n} are all off. Person 1 presses the switch of every lamp, person 2 presses every 2nd lamp (2, 4, 6, ...), person 3 every 3rd lamp, and so on up to person {m}. Each press changes a lamp from off to on or from on to off. How many lamps are on at the end?",sum(on),"integer"
def cups(r):
    c="ABCDE"[:r.randint(3,5)];p=list(c);w=r.choice(c);s=[]
    for _ in range(r.randint(4,7)):a,b=r.sample(range(len(c)),2);p[a],p[b]=p[b],p[a];s.append(f"positions {min(a,b)+1} and {max(a,b)+1}")
    return f"{len(c)} cups labelled {L(list(c))} stand in a row in that order, in positions 1 to {len(c)}. The cups in the following positions are swapped, one swap after another: {'; '.join(s)}. In which position is cup {w} at the end?",p.index(w)+1,"integer"
def rotation(r):
    p=r.sample(NAMES,r.randint(4,6));n=len(p);k=r.randint(15,60);s=r.randrange(n);return f"{L(p)} wash the dishes in turn, one person per day, in that order, and then the order repeats. If {p[s]} washes them today, who washes them {k} days from now?",p[(s+k)%n],"name"
def race(r):
    p=r.sample(NAMES,5);q=p[:];t=[]
    for _ in range(r.randint(3,5)):
        i=r.randrange(1,5);t.append(f"{q[i]} overtakes {q[i-1]}");q[i-1],q[i]=q[i],q[i-1]
    k=r.randint(1,5);return f"Five runners are in this order from first to last: {', '.join(p)}. Then, in this sequence, {'; '.join(t)}. No other change happens. Who is {['first','second','third','fourth','last'][k-1]} at the end?",q[k-1],"name"
def change(r):
    c=sorted(r.sample([1,2,5,10,20],3));t=r.randint(12,40);v=[1]+[0]*t
    for x in c:
        for i in range(x,t+1):v[i]+=v[i-x]
    return (f"In how many different ways can ₹{t} be paid exactly using only coins of ₹{c[0]}, ₹{c[1]} and ₹{c[2]}? Any number of each coin may be used and the order does not matter.",v[t],"integer") if 2<=v[t]<=20 else change(r)
def committee(r):
    a,b,k=r.randint(3,7),r.randint(3,6),r.randint(2,4);w=r.randint(1,k);S=sum(1 for c in I.combinations(range(a+b),k) if sum(i>=a for i in c)>=w);return f"A committee of {k} people is chosen from {a} men and {b} women. In how many ways can this be done if it must include at least {w} {'woman' if w==1 else 'women'}?",S,"integer"
def drawprob(r):
    a,b=r.randint(2,8),r.randint(2,8);n=a+b;s=r.random()<.5;P=F(a*(a-1)+b*(b-1),n*(n-1)) if s else F(2*a*b,n*(n-1));v=round(float(P)+1e-9,2);return f"A box has {a} red and {b} blue balls. Two balls are drawn one after the other without putting the first back. What is the probability, as a decimal, that they have {'the same colour' if s else 'different colours'}?",v,"decimal"
def trains(r):
    u,v=r.randint(4,10)*10,r.randint(4,10)*10;g=r.choice([0,1,2]);t=r.choice([1,2,3,4]);d=u*g+(u+v)*t;h=r.randint(5,11);z=h+g+t
    q=f"Towns P and Q are {d} km apart. A train leaves P for Q at {h:02d}:00 at {u} km/h. "+(f"A second train leaves Q for P {'at the same time' if g==0 else f'{g} hour'+('s' if g>1 else '')+' later'} at {v} km/h. ");return q+"At what time do they meet?",f"{z:02d}:00","time"
def analogy(r):
    w=r.sample(A[4:20],3);d=[r.randint(-4,5) for _ in range(3)];x=r.sample(A[4:20],3);f=lambda t:"".join(A[A.index(c)+k] for c,k in zip(t,d));return f"{''.join(w)} is related to {f(w)} in a certain way. In the same way, {''.join(x)} is related to which group of letters?",f(x),"sequence"
def deduce(r):
    p=r.sample(["the gate is open","the lamp is on","the bell rings","the dog barks","the fan runs","the door is locked"],r.randint(4,5));T=r.random()<.5;s=[f"If {a}, then {b}." for a,b in zip(p,p[1:])];r.shuffle(s);i=r.randrange(len(p));j=r.randrange(len(p))
    if i==j:return deduce(r)
    if T:f=f"It is known that {p[i]}.";a="yes" if j>i else "unknown";q=f"Is it certain that {p[j]}?"
    else:f=f"It is known to be false that {p[i]}.";a="yes" if j<i else "unknown";q=f"Is it certain that it is false that {p[j]}?"
    return " ".join(s+[f,q])+" Answer yes if it must be so, or unknown if it cannot be determined.",a,"word"
def rectangles(r):
    a,b=r.randint(2,6),r.randint(2,6);s=r.random()<.5;c=sum(1 for x in I.combinations(range(a+1),2) for y in I.combinations(range(b+1),2) if not s or x[1]-x[0]==y[1]-y[0]);return f"A rectangle is divided by straight lines into a grid of {a} rows and {b} columns of equal unit squares. How many {'squares' if s else 'rectangles (squares included)'} of all sizes can be seen in the grid?",c,"integer"
def posts(r):
    a,b,g=r.randint(4,15),r.randint(3,12),r.randint(2,5);k=r.randrange(3)
    if k==0:return f"A rectangular field is {a*g} m long and {b*g} m wide. Posts are placed all around its boundary, {g} m apart, with a post at every corner. How many posts are needed?",2*(a+b),"integer"
    if k==1:return f"Trees are planted along one side of a straight road {a*g*3} m long, {g} m apart, with a tree at both ends. How many trees are there?",a*3+1,"integer"
    return f"It takes {b*g} minutes to saw a log into {b+1} pieces, one cut at a time and each cut taking the same time. How many minutes does it take to saw a similar log into {a+1} pieces?",a*g,"integer"
def mixture(r):
    a,b=r.randint(2,20)*5,r.randint(1,8)*5;p=r.randint(1,9)*10;k=r.randrange(2);w=F(a*p,100);v=round(float(100*w/(a+b))+1e-9,2);return (f"{b} litres of water are added to {a} litres of a solution that is {p}% acid. What is the percentage of acid now?" if k==0 else f"{a} litres of milk that is {p}% cream is mixed with {b} litres of milk that has no cream. What percentage of the mixture is cream?"),v,"decimal"
def digitsum(r):
    s=r.randint(5,13);d=r.randint(1,5);V=[n for n in range(10,100) if n//10+n%10==s and n%10-n//10==d];
    if len(V)!=1:return digitsum(r)
    return f"The digits of a two-digit number add up to {s}. When the digits are reversed, the number becomes {9*d} larger. What is the original number?",V[0],"integer"
def tanks(r):
    a,b,c=r.randint(3,12),r.randint(3,12),r.randint(6,24);x=F(1,a)+F(1,b)-F(1,c)
    if x<=0:return tanks(r)
    return f"Pipe A fills a tank in {a} hours and pipe B fills it in {b} hours. Pipe C empties the full tank in {c} hours. If all three are opened together on an empty tank, how many hours does it take to fill?",round(float(1/x)+1e-9,2),"decimal"
def attributes(r):
    p=r.sample(NAMES,4);g=r.sample("chess football tennis hockey cricket carrom".split(),4);S=[];C=[]
    for i in range(4):
        for j in range(4):
            if i!=j:C.append((f"{p[i]} does not play {g[j]}.",i,j))
    C.append((f"{p[0]} plays {g[0]}.",0,None));r.shuffle(C);O=list(I.permutations(range(4)))
    for t,i,j in C:
        N=[q for q in O if (q[i]!=j if j is not None else q[i]==0)]
        if len(N)<len(O):O=N;S.append(t)
        if len(O)==1:break
    if len(O)!=1 or len(S)>7:return attributes(r)
    r.shuffle(S);k=r.randrange(4);return f"{L(p)} each play a different one of these games: {L(sorted(g))}. {' '.join(S)} Which game does {p[k]} play?",g[k],"word"
def stack(r):
    c=r.sample("red blue green yellow white black pink".split(),r.randint(4,6));s=c[:];t=[]
    for _ in range(r.randint(3,6)):
        k=r.randrange(3)
        if k==0:s=s[1:]+s[:1];t.append("the top book is moved to the bottom")
        elif k==1:s=s[-1:]+s[:-1];t.append("the bottom book is moved to the top")
        else:s[0],s[1]=s[1],s[0];t.append("the top two books are swapped")
    j=r.randint(1,len(c));return f"A pile of books has these colours from top to bottom: {', '.join(c)}. Then, in this order, {'; '.join(t)}. What is the colour of the {o(j)} book from the top?",s[j-1],"word"
def lastdigit(r):
    a,n=r.randint(12,99),r.randint(11,80);b=r.randint(2,30);return f"What is the units (last) digit of {a}^{n} + {b}?",(pow(a,n,10)+b)%10,"integer"
FAMILIES={f.__name__:f for f in (clockangle,socks,switches,cups,rotation,race,change,committee,drawprob,trains,analogy,deduce,rectangles,posts,mixture,digitsum,tanks,attributes,stack,lastdigit)}
