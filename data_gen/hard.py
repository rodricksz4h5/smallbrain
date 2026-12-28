"""TRAINING data above difficulty 3 for the public families, with code-written solutions in the kit's style.
Seating / scheduling use one constraint tracer: propagate clues, and split into cases only when stuck.
Separate code from bench/harder.py, with different sizes, clue mixes and wording."""
import random,math,json,sys,itertools,datetime as dt
from families import NAMES,L,o,A2Z
DAYS="Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
OR=["","first","second","third","fourth","fifth","sixth","seventh","eighth"]
class Dead(Exception):pass
def solve_trace(V,D0,cons,groups,show,name,maxsplit=3):
    """V vars; D0 var->set; cons [(label,vars,fn)]; all-different inside groups. -> (assignment, lines) or None. Every step is a sound deduction."""
    G={v:g for g in groups for v in g}
    def fix(D,log,v,why):
        x=next(iter(D[v]));log.append(f"{why}{name(v)} is {show(x)}.")
    def prop(D,log):
        ch=True;done={v for v in V if len(D[v])==1}
        while ch:
            ch=False
            for v in V:                                      # all-different
                if len(D[v])==1:
                    x=next(iter(D[v]))
                    for u in G[v]:
                        if u!=v and x in D[u]:
                            D[u]=D[u]-{x}
                            if not D[u]:raise Dead(f"{name(u)} has no place left")
            for v in V:
                if len(D[v])==1 and v not in done:done.add(v);ch=True;fix(D,log,v,"Only one place is left: ")
            for g in groups:
                for x in set().union(*(D[v] for v in g)):
                    w=[v for v in g if x in D[v]]
                    if len(w)==1 and len(D[w[0]])>1 and len(g)==len(D0[g[0]]|set().union(*(D0[v] for v in g))):
                        D[w[0]]={x};done.add(w[0]);ch=True;log.append(f"Only {name(w[0])} can be {show(x)}.")
            if ch:continue
            best=None
            for lab,vs,f in cons:
                if len(vs)==1:N=[{x for x in D[vs[0]] if f(x)}]
                else:
                    a,b=vs;N=[{x for x in D[a] if any(f(x,y) for y in D[b] if a==b or not(G[a] is G[b] and x==y))},{y for y in D[b] if any(f(x,y) for x in D[a] if not(G[a] is G[b] and x==y))}]
                for v,n in zip(vs,N):
                    if not n:raise Dead(f"{lab} cannot hold for {name(v)}")
                    cut=len(D[v])-len(n)
                    if cut:
                        s=(len(n)==1,cut/len(D[v]))
                        if best is None or s>best[0]:best=(s,lab,v,n,vs)
            if best:
                _,lab,v,n,vs=best;D[v]=n;ch=True;ot=[u for u in vs if u!=v]
                g=f" (with {name(ot[0])} {show(next(iter(D[ot[0]])))})" if ot and len(D[ot[0]])==1 else ""
                if len(n)==1:done.add(v);log.append(f"{lab}{g}: {name(v)} is {show(next(iter(n)))}.")
                elif len(n)<=3:log.append(f"{lab}{g}: {name(v)} is {' or '.join(show(x) for x in sorted(n))}.")
    def go(D,log,k):
        prop(D,log)
        if all(len(D[v])==1 for v in V):return D
        if k==0:return None
        v=min((v for v in V if len(D[v])>1),key=lambda v:(len(D[v]),-sum(v in c[1] for c in cons)))
        xs=sorted(D[v]);live=[]
        for x in xs:
            E=dict(D);E[v]={x};l=[]
            try:prop(E,l);live.append((x,l,E))
            except Dead as e:log.append(f"Suppose {name(v)} is {show(x)}. "+" ".join(l[-3:])+f" Then {e}, so this fails.")
        if len(live)!=1:return None
        x,l,E=live[0];log.append(f"So {name(v)} is {show(x)}.");D=dict(D);D[v]={x};return go(D,log,k-1)
    log=[];D={v:set(D0[v]) for v in V}
    try:D=go(D,log,maxsplit)
    except Dead:return None
    return ({v:next(iter(D[v])) for v in V},log) if D else None
def pick(r,cand,run):
    """add clues until the tracer solves it, then drop clues that are not needed"""
    r.shuffle(cand);use=[];s=None
    for c in cand[:22]:
        use.append(c)
        if len(use)>=4:
            s=run(use)
            if s:break
    if not s:return None
    for c in use[:]:
        t=[x for x in use if x is not c]
        if len(t)>=3 and run(t):use=t
    r.shuffle(use);return use
def seating(r):
    n=r.choice([7,8,8,9]);circ=r.random()<.45;p=r.sample(NAMES,n);pos=list(range(1,n+1));r.shuffle(pos);pos=dict(zip(p,pos));
    if circ:s=pos[p[0]]-1;pos={k:(v-1-s)%n+1 for k,v in pos.items()}
    face="north" if r.random()<.5 else "south";c=[]
    for a,b in itertools.permutations(p,2):
        d=pos[a]-pos[b]
        if circ:
            d%=n
            for k in(1,2,3):
                w="immediately" if k==1 else OR[k]
                if d==k:c.append((f"{a} sits {w} to the left of {b}.",(a,b),lambda x,y,k=k:(x-y)%n==k))
                if d==n-k:c.append((f"{a} is seated {w} to the right of {b}.",(a,b),lambda x,y,k=k:(y-x)%n==k))
            if d in(1,n-1) and a<b:c.append((f"{a} and {b} sit next to each other.",(a,b),lambda x,y:(x-y)%n in(1,n-1)))
            elif a<b:c.append((f"{a} and {b} do not sit next to each other.",(a,b),lambda x,y:(x-y)%n not in(1,n-1)))
        else:
            for k in(1,2,3):
                w="immediately" if k==1 else OR[k]
                if d==-k:c.append((f"{a} sits {w} to the left of {b}.",(a,b),lambda x,y,k=k:y-x==k))
                if d==k:c.append((f"{a} is seated {w} to the right of {b}.",(a,b),lambda x,y,k=k:x-y==k))
            if a<b:
                if abs(d)>1:k=abs(d)-1;c.append((f"There {'is exactly one person' if k==1 else f'are exactly {k} people'} between {a} and {b}.",(a,b),lambda x,y,k=k:abs(x-y)==k+1))
                else:c.append((f"{a} and {b} are immediate neighbours.",(a,b),lambda x,y:abs(x-y)==1))
            if d<0:c.append((f"{a} sits somewhere to the left of {b}.",(a,b),lambda x,y:x<y))
    if not circ:
        for a in p:
            if pos[a] in(1,n):c.append((f"{a} sits at one of the ends of the row.",(a,),lambda x:x in(1,n)))
            if r.random()<.3:q=pos[a];c.append((f"{a} sits {OR[q] if q<9 else 'ninth'} from the left end.",(a,),lambda x,q=q:x==q))
    D={v:set(range(1,n+1)) for v in p}
    if circ:D[p[0]]={1}
    run=lambda u:solve_trace(p,D,[(f"Clue {i}",v,f) for i,(t,v,f) in enumerate(u,1)],[p],lambda x:f"in seat {x}",lambda v:v)
    u=pick(r,c,run)
    if not u:return seating(r)
    z=run(u)
    if not z:return seating(r)                      # reshuffled clues can need one more case split
    A,log=z;assert A==pos;at={v:k for k,v in pos.items()}
    if circ:
        q=r.choice(p);k=r.randint(1,3);s=r.choice(["left","right"]);y=(pos[q]-1+(k if s=="left" else -k))%n+1;ans=at[y]
        ask=f"Who sits {'immediately' if k==1 else OR[k]} to the {s} of {q}?";end=f"{q} is in seat {pos[q]}; {k} to the {s} ({'clockwise' if s=='left' else 'anticlockwise'}) is seat {y}: {ans}."
        head=f"{n} friends, {L(p)}, sit around a circular table, equally spaced, all facing the centre. Left and right are from each person's own point of view."
        pre=f"Put {p[0]} in seat 1 and number the seats 1 to {n} clockwise. Facing the centre, a person's left is the next seat clockwise."
    else:
        e=r.choice(["left","right"]);k=r.randint(2,n-1);y=k if e=="left" else n+1-k;ans=at[y]
        ask=f"Who sits {OR[k]} from the {e} end?";end=f"{OR[k].capitalize()} from the {e} end is seat {y}: {ans}."
        head=f"{n} people, {L(p)}, sit in a row of {n} seats, all facing {face}. Left and right are from the point of view of the people seated."
        pre=f"Number the seats 1 to {n} from the left end; one place to the left is one seat number lower."
    return head+"\n\n"+"\n".join(f"{i}. {t}" for i,(t,_,_) in enumerate(u,1))+f"\n\n{ask} Answer with just the name.",ans,"name","\n".join([pre]+log+["Arrangement: "+", ".join(f"{i} {at[i]}" for i in range(1,n+1))+".",end])
def scheduling(r):
    n=r.choice([5,6,6,7]);p=r.sample(NAMES,n);S=[r.sample("Biology Chemistry History Physics Economics Geography English Sanskrit Music Civics".split(),n)]
    if r.random()<.6 and n<7:S.append(r.sample("Bhopal Jaipur Mumbai Pune Delhi Indore Nagpur Lucknow Kochi Surat".split(),n))
    gr=[[(i,x) for x in g] for i,g in enumerate([p]+S)];nm=lambda v:[f"{v[1]}'s talk",f"the {v[1]} talk",f"the talk in {v[1]}"][v[0]];cap=lambda s:s[0].upper()+s[1:]
    pos={}
    for g in gr:
        q=list(range(n));r.shuffle(q);pos.update(zip(g,q))
    V=[v for g in gr for v in g];c=[]
    for a,b in itertools.permutations(V,2):
        d=pos[a]-pos[b]
        if a[0]<b[0] and d==0:c+= [(f"{cap(nm(a))} and {nm(b)} are on the same day.",(a,b),lambda x,y:x==y)]*2
        if d==-1:c.append((f"{cap(nm(a))} is on the day immediately before {nm(b)}.",(a,b),lambda x,y:y-x==1))
        if d==1:c.append((f"{cap(nm(a))} is on the day immediately after {nm(b)}.",(a,b),lambda x,y:x-y==1))
        if d<0 and r.random()<.35:c.append((f"{cap(nm(a))} is on an earlier day than {nm(b)}.",(a,b),lambda x,y:x<y))
        if a<b and abs(d) in(2,3) and r.random()<.4:k=abs(d)-1;c.append((f"There {'is exactly one day' if k==1 else 'are exactly two days'} between {nm(a)} and {nm(b)}.",(a,b),lambda x,y,k=k:abs(x-y)==k+1))
    for v in V:
        if r.random()<.35:c.append((f"{cap(nm(v))} is on {DAYS[pos[v]]}.",(v,),lambda x,q=pos[v]:x==q))
        q=r.randrange(n)
        if q!=pos[v] and r.random()<.3:c.append((f"{cap(nm(v))} is not on {DAYS[q]}.",(v,),lambda x,q=q:x!=q))
    D={v:set(range(n)) for v in V};run=lambda u:solve_trace(V,D,[(f"Clue {i}",v,f) for i,(t,v,f) in enumerate(u,1)],gr,lambda x:f"on {DAYS[x][:3]}",nm,2)
    u=pick(r,c,run)
    if not u:return scheduling(r)
    z=run(u)
    if not z:return scheduling(r)                      # reshuffled clues can need one more case split
    A,log=z;assert A==pos;a=r.choice(V);h=r.choice([g for g in range(len(gr)) if g!=a[0]]+[9])
    if h==9:ask=f"On which day is {nm(a)}? Answer with just the day of the week.";ans=DAYS[pos[a]];t="day";e=f"So {nm(a)} is on {ans}."
    else:
        b=next(v for v in gr[h] if pos[v]==pos[a]);ans=b[1];t="name" if h==0 else "word";e=f"{cap(nm(a))} is on {DAYS[pos[a]]}, the same day as {nm(b)}."
        ask=["Whose talk is","Which subject's talk is","In which city is the talk that is"][h]+f" on the same day as {nm(a)}? Answer with just the {'name' if h==0 else 'word'}."
    q=f"{n} speakers, {L(p)}, each give one talk on {n} different days from Monday to {DAYS[n-1]}, one talk per day. Each talk is on a different subject: {L(S[0])}."+(f" Each is held in a different city: {L(S[1])}." if len(S)>1 else "")+"\nClues:\n"+"\n".join(f"{i}. {t_}" for i,(t_,_,_) in enumerate(u,1))+"\n"+ask
    return q,ans,t,"\n".join(["Track the possible days of each item."]+log+[e])
V4={"North":(0,1),"East":(1,0),"South":(0,-1),"West":(-1,0)};D4=list(V4)
def direction(r):
    def walk(w,m):
        d=r.randrange(4);x=y=0;t=[];s=[]
        for i in range(m):
            k=r.randint(2,20)
            if i:
                a=r.choice(["left","right","left","right","around"]) ;d=(d+{"left":-1,"right":1,"around":2}[a])%4
                t.append(f"Then {w} turns {a} and walks {k} km.");h=f"Turn {a}, facing {D4[d]}; "
            else:t.append(f"{w} walks {k} km towards the {D4[d]}.");h=f"{D4[d]}; "
            x+=V4[D4[d]][0]*k;y+=V4[D4[d]][1]*k;s.append(f"{h}walk {k} km: ({x}, {y}).")
        return x,y," ".join(t),s
    a,b=r.sample(NAMES,2);two=r.random()<.6;x,y,t,s=walk(a,r.randint(5,8));pre="Place the start at (0, 0), North +y, East +x."
    if two:
        u,v,t2,s2=walk(b,r.randint(4,7));dx,dy=x-u,y-v;q=f"{a} and {b} start from the same point. {t} {t2} At the end, ";lines=[pre,a+":"]+s+[b+":"]+s2+[f"{a} relative to {b}: ({x} - ({u}), {y} - ({v})) = ({dx}, {dy})."];A,B=a,b
    else:dx,dy=x,y;q=f"{a} starts from home. {t} At the end, ";lines=[pre]+s;A,B=a,"home"
    if dx==dy==0:return direction(r)
    h=math.isqrt(dx*dx+dy*dy)
    if h*h==dx*dx+dy*dy:return q+f"what is the straight-line distance in km between {A} and {B}? Answer with just the integer.",h,"integer","\n".join(lines+[f"Distance = sqrt({dx*dx} + {dy*dy}) = sqrt({dx*dx+dy*dy}) = {h}."])
    w="-".join(z for z in("North" if dy>0 else "South" if dy<0 else "","East" if dx>0 else "West" if dx<0 else "") if z)
    return q+f"in which direction is {A} from {B}? Answer with just the direction (e.g. North, South-West).",w,"direction","\n".join(lines+[f"The offset ({dx}, {dy}) points {w}."])
W="ANCHOR BASKET CANDLE DRAGON ENGINE FOREST GINGER HAMMER ISLAND JACKET LADDER MIRROR NEEDLE OYSTER PARROT RABBIT SADDLE TICKET VALLEY WALNUT BALLOON CAPTAIN DIAMOND FACTORY LIBRARY".split()
def coding(r):
    a,b=r.choice([-4,-3,-2,-1,1,2,3,4,5]),r.choice([0,1,1,2,-1,-2]);rev,opp=r.random()<.5,r.random()<.5
    if not(b or(rev and opp)) and r.random()<.7:return coding(r)
    P=lambda w:[A2Z.index(c)+1 for c in w];m=lambda x:(x-1)%26+1;ch=lambda v:"".join(A2Z[x-1] for x in v)
    def steps(w):
        v=P(w)
        if opp:v=[27-x for x in v]
        if rev:v=v[::-1]
        return v,[m(x+a+b*i) for i,x in enumerate(v)]
    w=r.sample(W,3);C=[ch(steps(x)[1]) for x in w];sg=lambda k:f"{'+' if k>=0 else '-'}{abs(k)}"
    sg_=lambda k:f"{'+' if k>=0 else '-'} {abs(k)}";num=lambda w:" ".join(f"{c}={A2Z.index(c)+1}" for c in w)
    def prep(w):                                             # write every small step with letter numbers
        o=[f"{w}: {num(w)}."];v=w
        if opp:v="".join(A2Z[25-A2Z.index(c)] for c in v);o.append("Opposite letters (27 - number): "+" ".join(f"27-{A2Z.index(c)+1}={27-A2Z.index(c)-1}" for c in w)+f", so {num(v)}.")
        if rev:v=v[::-1];o.append(f"Reversed: {num(v)}.")
        return v,o
    sh=lambda n:[a+b*i for i in range(n)];wr=lambda d:(d+13)%26-13
    v,o0=prep(w[0]);d=[A2Z.index(c)-A2Z.index(x) for x,c in zip(v,C[0])]
    sol=o0+[f"Code {C[0]}: {num(C[0])}.","Code number minus letter number: "+", ".join(f"{A2Z.index(c)+1}-{A2Z.index(x)+1}={k}"+(f" (same as {q})" if q!=k else "") for x,c,k,q in zip(v,C[0],d,sh(len(v))))+".",
         "Shifts: "+", ".join(sg(k) for k in sh(len(v)))+(f". Every shift is {sg(a)}." if b==0 else f". They start at {sg(a)} and change by {sg(b)} each time.")]
    v,o1=prep(w[2]);z=[(A2Z.index(x)+1,k) for x,k in zip(v,sh(len(v)))]
    def one(x,k):
        t=x+k;q=(t-1)%26+1;return f"{x} {sg_(k)} = {t}"+(f" -> {q}" if q!=t else "")+f" = {A2Z[q-1]}"
    sol+=["Now "+o1[0]]+o1[1:]+["Add the shifts: "+"; ".join(one(x,k) for x,k in z)+".",f"Code: {C[2]}."]
    return f"In a secret code every word is changed by one fixed rule. Letters are counted in alphabetical order with wrap-around (after Z comes A). {w[0]} is written as {C[0]} and {w[1]} is written as {C[1]}. Using the same rule, what is the code for {w[2]}? Answer with just the term, no spaces.",C[2],"sequence","\n".join(sol)
def series(r):
    k=r.randrange(5);j=lambda v:", ".join(map(str,v));df=lambda v:[y-x for x,y in zip(v,v[1:])];sg=lambda v:", ".join(f"{x:+d}" for x in v)
    if k==0:
        a,b,c,d=r.randint(-5,30),r.randint(-4,12),r.randint(1,7),r.randint(1,5);s=[a]
        for _ in range(7):s.append(s[-1]+b);b+=c;c+=d
        x=s[:-1];D=df(x);E=df(D);sol=[f"Differences: {sg(D)}.",f"Differences of those: {sg(E)}, which rise by {d} each time.",f"Next second difference: {E[-1]+d}; next difference: {D[-1]} + {E[-1]+d} = {D[-1]+E[-1]+d}.",f"Next term: {x[-1]} + {D[-1]+E[-1]+d} = {s[-1]}."]
    elif k==1:
        a,m,c=r.randint(1,7),r.choice([2,3]),r.randint(-3,6);s=[a]
        for i in range(6):s.append(s[-1]*m+c+i)
        x=s[:-1];sol=[f"The terms grow about {m} times, so compare each term with {m} times the one before.","; ".join(f"{q} - {m} x {p} = {q-m*p}" for p,q in zip(x,x[1:]))+".",f"The added number rises by 1 each time, so next it is {c+5}.",f"Next term: {m} x {x[-1]} + {c+5} = {s[-1]}."]
    elif k==2:
        a,b=r.randint(1,9),r.randint(30,80);m,p=r.choice([2,3]),r.randint(3,11);A=[a*m**i for i in range(5)];B=[b-p*i for i in range(4)];s=[]
        for i in range(4):s+=[A[i],B[i]]
        s.append(A[4]);x=s[:-1];sol=[f"Split into alternate terms. Odd places: {j(A[:4])}. Even places: {j(B)}.",f"Odd places: each is {m} times the one before. Even places: each is {p} less.",f"The next term is in an odd place: {A[3]} x {m} = {A[4]}."]
    elif k==3:
        a,b,c=r.randint(1,9),r.randint(1,12),r.randint(-2,5);s=[a,b]
        for _ in range(6):s.append(s[-1]+s[-2]+c)
        x=s[:-1];sol=["Compare each term with the sum of the two before it.","; ".join(f"{x[i]} - ({x[i-2]} + {x[i-1]}) = {c}" for i in range(2,5))+".",f"Next term: {x[-2]} + {x[-1]} {'+' if c>=0 else '-'} {abs(c)} = {s[-1]}."]
    else:
        a,m,p=r.randint(2,8),r.choice([2,3]),r.randint(2,9);s=[a]
        for i in range(7):s.append(s[-1]+p if i%2==0 else s[-1]*m)
        x=s[:-1];sol=[f"Two steps alternate: "+", ".join(f"{q}->{w} ({'+'+str(p) if i%2==0 else 'x'+str(m)})" for i,(q,w) in enumerate(zip(x,x[1:])))+".",f"The next step is +{p}: {x[-1]} + {p} = {s[-1]}."]
    if abs(s[-1])>20000:return series(r)
    return f"What comes next in the series {j(x)}, ...? Answer with just the integer.",s[-1],"integer","\n".join(sol)
def calendar(r):
    if r.random()<.5:
        a=dt.date(r.randint(1985,2035),r.randint(1,12),r.randint(1,28));n=r.randint(1,6);b=dt.date(a.year+n,r.randint(1,12),r.randint(1,28));f=lambda d:f"{d.day} {d.strftime('%B')} {d.year}"
        lp=[y for y in range(a.year,b.year) if y%4==0 and(y%100 or y%400==0)];ML=lambda y:[31,29 if y%4==0 and(y%100 or y%400==0) else 28,31,30,31,30,31,31,30,31,30,31]
        def doy(d):
            t=0;o=[]
            for m in ML(d.year)[:d.month-1]:t+=m;o.append(str(t))
            return t+d.day,f"Day number of {f(d)} in its year: "+(f"adding month lengths {'+'.join(map(str,ML(d.year)[:d.month-1]))} gives {', '.join(o)}; " if o else "")+f"{t} + {d.day} = {t+d.day}."
        (na,ta),(nb,tb)=doy(a),doy(b);od=n+len(lp);tot=od+nb-na;t=tot%7;wk=[DAYS[(a.weekday()+i)%7] for i in range(1,t+1)]
        sol=[f"From 1 January {a.year} to 1 January {b.year}: {n} year{'s' if n>1 else ''} give {n} odd days"+(f", plus {len(lp)} for leap year{'s' if len(lp)>1 else ''} {', '.join(map(str,lp))}" if lp else ", and no leap year is passed")+f": {od}.",ta,tb,f"Total shift: {od} + {nb} - {na} = {tot}.",f"{tot} = 7 x {tot//7} + {t}, so move {t} day{'s' if t!=1 else ''} forward from {DAYS[a.weekday()]}: "+(", ".join(wk) if wk else "same day")+"."]
        return f"{f(a)} is a {DAYS[a.weekday()]}. What day of the week is {f(b)}? Use the Gregorian calendar. Answer with just the day of the week.",DAYS[b.weekday()],"day","\n".join(sol)
    g=r.randint(2,12);u=r.choice(["gains","loses"]);h=r.randint(4,11);el=r.randint(20,90);s=g*el*(1 if u=="gains" else -1);T=h*60+el*60+s;z=T%1440
    return f"A 24-hour clock {u} {g} minutes every hour. It is set right at {h:02d}:00. What time does it show after {el} true hours? Answer in 24-hour HH:MM format.",f"{z//60:02d}:{z%60:02d}","time","\n".join([f"True time passed: {el} h. The clock {u} {g} x {el} = {abs(s)} minutes = {abs(s)//60} h {abs(s)%60} min.",f"In minutes from midnight: {h} x 60 + {el} x 60 {'+' if s>0 else '-'} {abs(s)} = {T}.",f"{T} mod 1440 = {z}, which is {z//60} h {z%60} min.",])
FAMILIES=dict(seating=seating,scheduling=scheduling,direction=direction,coding=coding,series=series,calendar=calendar)
def job(a):
    f,n,seed=a;r=random.Random(f"hard-{f}-{seed}");S=set();out=[]
    while len(out)<n:
        q,x,t,s=FAMILIES[f](r)
        if q in S or len(s)>1900:continue
        S.add(q);out.append(dict(question=q,solution=f"{s}\nANSWER: {x}",answer=str(x),answer_type=t,family=f,src="hard"))
    return out
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    n=int(sys.argv[1]);J=[(f,n//(12 if f=="scheduling" else 6),k) for f in ("scheduling","seating","direction","coding","series","calendar") for k in range(6)]
    with ProcessPoolExecutor(6) as ex,open("data_gen/hard.jsonl","w",encoding="utf-8",newline="\n") as h:
        for o_ in ex.map(job,J):
            for x in o_:h.write(json.dumps(x,ensure_ascii=False)+"\n")
