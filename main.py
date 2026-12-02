import math,json,os

P={"kf":2.5,"gg":1.9,"bn":300,"mw":0.5,"lm":3.5,"mg":2.0,
     "ef":0.12,"ek":3.0,"sr":0.5}

def md(a):
    s=sorted(a)
    n=len(s)
    if not n:
        return 0.0
    h=n//2
    return s[h]if n%2 else 0.5*(s[h-1]+s[h])

def ms(a):
    if len(a)<2:
        return 0.0
    c=md(a)
    return 1.4826*md([abs(x-c)for x in a])

def fl(t,v):
    n=len(v)
    if not n:
        return[]
    y=[math.log(x)if x>0 else math.log(1e-12)for x in v]
    s=sorted(y)
    gt=None
    bg=0.0
    for i in range(n-1):
        g=s[i+1]-s[i]
        if g>bg and i+1>=3 and n-(i+1)>=3:
            bg=g
            gt=0.5*(s[i]+s[i+1])
    if bg<0.41:
        gt=None
    k=min(8,max(3,n//20))
    f=md(s[:k])
    q=s[int(0.9*(n-1))]
    ct=None
    if f<=q-0.69 and sum(1 for x in s if x<=f+0.69)>=3:
        cand=f+math.log(P["kf"])
        j=next((m for m,x in enumerate(s)if x>cand),None)
        if j is not None and j>0 and s[j]-s[j-1]>=0.3:
            ct=cand
    cd=[x for x in(gt,ct)if x is not None]
    if not cd:
        return list(range(n))
    th=max(cd)
    lo=[i for i in range(n)if y[i]<=th]
    ac=[i for i in range(n)if y[i]>th]
    if len(ac)<15 and ac and t[ac[-1]]-t[ac[0]]<14.0 and t[ac[0]]>=t[-1]-14.0:
        if bg>=1.4:
            lr=max(y[i]for i in lo)-min(y[i]for i in lo)if lo else 99.0
            if lr<=1.2:
                return ac
    if len(ac)<5 or len(ac)<0.05*n:
        return list(range(n))
    if lo and ac and len(lo)>=15:
        _mx=max(t[i]for i in lo)
        if sum(1 for i in ac if t[i]<_mx)<=2:
            _wn=[i for i in range(n)if t[i]<=_mx]
            _ls=set(lo)
            _lf=sum(1 for i in _wn if i in _ls)/len(_wn)if _wn else 0.0
            if _lf>=0.9:
                cv=(_mx-t[0])/(t[-1]-t[0])if t[-1]>t[0]else 0.0
                if 0.15<=cv<=0.65:
                    return list(range(n))
                if cv>0.65:
                    return ac
    if len(lo)>=0.5*n:
        if len(ac)<15 and ac and t[ac[-1]]-t[ac[0]]>=45.0:
            return ac
        lt=[t[i]for i in lo]
        ls=max(lt)-min(lt)
        ld=len(lo)/ls if ls>0 else 99.0
        ad=n/(t[-1]-t[0])if t[-1]>t[0]else 99.0
        if ld>=0.5*ad:
            return list(range(n))
    return ac

def gl(at,av,g):
    n=len(av)
    o=[False]*n
    if n<3:
        return o
    for j in range(n):
        nb=[av[j+d]for d in(-2,-1,1,2)if 0<=j+d<n]
        if len(nb)<2:
            continue
        c=md(nb)
        if av[j]>g*c:
            if(j==0 or av[j-1]<av[j]/g)and(j==n-1 or av[j+1]<av[j]/g):
                o[j]=True
    return o

def bn(at,ay,ag,sp):
    pt=[(at[i],ay[i])for i in range(len(at))if not ag[i]]
    if not pt:
        return[],[],[]
    t0,t1=pt[0][0],pt[-1][0]
    w=max(P["mw"],sp/float(P["bn"]))
    nb=int((t1-t0)/w)+1
    if nb<1:
        nb=1
    sm=[[]for _ in range(nb)]
    for a,b in pt:
        sm[min(int((a-t0)/w),nb-1)].append(b)
    c,m,wt=[],[],[]
    for j in range(nb):
        if sm[j]:
            c.append(t0+(j+0.5)*w)
            m.append(md(sm[j]))
            wt.append(len(sm[j]))
    return c,m,wt

def px(w,mm):
    n=len(w)
    A=[0.0]*(n+1)
    B=[0.0]*(n+1)
    C=[0.0]*(n+1)
    for i in range(n):
        A[i+1]=A[i]+w[i]
        B[i+1]=B[i]+w[i]*mm[i]
        C[i+1]=C[i]+w[i]*mm[i]*mm[i]
    return A,B,C

def se(A,B,C,a,b):
    W=A[b]-A[a]
    if W<=0:
        return 0.0
    s=C[b]-C[a]-(B[b]-B[a])**2/W
    return s if s>0.0 else 0.0

def bc(s,k,n):
    if s<=0.0 or n<=0:
        return float("inf")
    return n*math.log(s/n)+P["lm"]*k*math.log(n)

def fm(tc,mm,w):
    B=len(mm)
    A,Y,Y2=px(w,mm)
    o={"s0":se(A,Y,Y2,0,B),"B":B}
    if B<6:
        return o
    bt=(float("inf"),None,0.0,0.0)
    for s in range(3,B-2):
        e=se(A,Y,Y2,0,s)+se(A,Y,Y2,s,B)
        if e<bt[0]:
            bt=(e,s,Y[s]/A[s],(Y[B]-Y[s])/(A[B]-A[s]))
    o["st"]={"se":bt[0],"sp":bt[1],"pr":bt[2],"po":bt[3],"dl":bt[3]-bt[2]}
    T=[0.0]*(B+1)
    T2=[0.0]*(B+1)
    TY=[0.0]*(B+1)
    T3=[0.0]*(B+1)
    T4=[0.0]*(B+1)
    T2Y=[0.0]*(B+1)
    for i in range(B):
        T[i+1]=T[i]+w[i]*tc[i]
        T2[i+1]=T2[i]+w[i]*tc[i]*tc[i]
        T3[i+1]=T3[i]+w[i]*tc[i]**3
        T4[i+1]=T4[i]+w[i]*tc[i]**4
        TY[i+1]=TY[i]+w[i]*tc[i]*mm[i]
        T2Y[i+1]=T2Y[i]+w[i]*tc[i]*tc[i]*mm[i]
    br=(float("inf"),None,0.0,0.0,0.0,"linear")
    for s in range(3,B-2):
        ta=tc[s]
        sp_=se(A,Y,Y2,0,s)
        L0=Y[s]/A[s]if A[s]>0 else 0.0
        W=A[B]-A[s]
        Sy=Y[B]-Y[s]
        Su=(T[B]-T[s])-ta*W
        Su2=(T2[B]-T2[s])-2.0*ta*(T[B]-T[s])+ta*ta*W
        Suy=(TY[B]-TY[s])-ta*Sy
        S2=Y2[B]-Y2[s]
        S20=S2-2.0*L0*Sy+L0*L0*W
        if Su2>1e-12:
            b=(Suy-L0*Su)/Su2
            e=S20-b*(Suy-L0*Su)
            if b>0 and sp_+max(e,0.0)<br[0]:
                br=(sp_+max(e,0.0),s,L0,b,L0+b*(tc[-1]-ta),"linear")
        Su4=((T4[B]-T4[s])-4.0*ta*(T3[B]-T3[s])
               +6.0*ta*ta*(T2[B]-T2[s])
               -4.0*ta**3*(T[B]-T[s])+ta**4*W)
        Suy2=((T2Y[B]-T2Y[s])-2.0*ta*(TY[B]-TY[s])+ta*ta*Sy)
        if Su4>1e-12:
            a=(Suy2-L0*Su2)/Su4
            e=S20-a*(Suy2-L0*Su2)
            if a>0 and sp_+max(e,0.0)<br[0]:
                br=(sp_+max(e,0.0),s,L0,a,L0+a*(tc[-1]-ta)**2,"quadratic")
    for s in range(3,B-2):
        ta=tc[s]
        sp_=se(A,Y,Y2,0,s)
        L0=Y[s]/A[s]if A[s]>0 else 0.0
        uu=uy=yy=0.0
        for j in range(s,B):
            u=tc[j]-ta
            r=math.sqrt(u)if u>0 else 0.0
            uu+=w[j]*u
            uy+=w[j]*r*(mm[j]-L0)
            yy+=w[j]*(mm[j]-L0)**2
        if uu<=1e-12:
            continue
        a=uy/uu
        if a<=0:
            continue
        e=yy-a*uy
        if sp_+max(e,0.0)<br[0]:
            br=(sp_+max(e,0.0),s,L0,a,L0+a*math.sqrt(max(tc[-1]-ta,0.0)),"sqrt")
    o["ri"]={"se":br[0],"sp":br[1],"ic":br[2],"sl":br[3],"en":br[4],"sh":br[5]}
    bk=(float("inf"),None,None,0.0,0.0)
    for s1 in range(2,B-3):
        for s2 in range(s1+2,B-1):
            e=se(A,Y,Y2,0,s1)+se(A,Y,Y2,s1,s2)+se(A,Y,Y2,s2,B)
            if e<bk[0]:
                l0=(Y[s1]+(Y[B]-Y[s2]))/(A[s1]+(A[B]-A[s2]))
                l1=(Y[s2]-Y[s1])/(A[s2]-A[s1])
                bk=(e,s1,s2,l0,l1)
    o["sk"]={"se":bk[0],"s1":bk[1],"s2":bk[2],"l0":bk[3],"l1":bk[4],"dl":bk[4]-bk[3]}
    return o

def rc(at,ay,ag,el):
    ix=[i for i in range(len(at))if not ag[i]]
    if len(ix)<4:
        return False
    tl=at[ix[-1]]
    th=max(0.6*el,0.25)
    for K in(5,4,3,2):
        if len(ix)<=K:
            continue
        tl_=ix[-K:]
        pr=ix[:-K]
        bs=md([ay[i]for i in pr[-12:]])
        tv=[ay[i]for i in tl_]
        if md(tv)-bs<el:
            continue
        if sum(1 for x in tv if x>bs+0.5*el)<K-1:
            continue
        if ay[tl_[-1]]-bs<=0.35:
            continue
        if md([ay[i]for i in pr[-3:]])-bs>th:
            continue
        if tl-0.5*(at[pr[-1]]+at[tl_[0]])>=7.0:
            continue
        if at[tl_[0]]-at[pr[-1]]>5.0 and ay[tl_[-1]]<ay[tl_[0]]-0.25:
            continue
        er=[ay[i]for i in pr if at[i]<at[pr[-1]]-14.0]
        if len(er)>=5 and md(er)>bs+th:
            continue
        return True
    return False

def fb(at,ay,ag,lo,hi,bw=0.5):
    pt=[(at[i],ay[i])for i in range(len(at))if not ag[i]and lo<=at[i]<=hi]
    if len(pt)<6:
        return[],[],[]
    t0=pt[0][0]
    nb=max(2,int((pt[-1][0]-t0)/bw)+1)
    bs=[[]for _ in range(nb)]
    for a,b in pt:
        bs[min(int((a-t0)/bw),nb-1)].append(b)
    c,m,w=[],[],[]
    for j in range(nb):
        if bs[j]:
            c.append(t0+(j+0.5)*bw)
            m.append(md(bs[j]))
            w.append(len(bs[j]))
    return c,m,w

def rr(at,ay,ag,ta):
    tc,mm,w=fb(at,ay,ag,ta-40.0,ta+60.0)
    B=len(mm)
    if B<8:
        return ta
    tend=at[-1]
    sc=[]
    for ci in range(B):
        t2=tc[ci]
        if abs(t2-ta)>30.0:
            continue
        pr=[(mm[j],w[j])for j in range(B)if tc[j]<t2]
        po=[(tc[j],mm[j],w[j])for j in range(B)if tc[j]>=t2]
        if len(pr)<3 or len(po)<3:
            continue
        Wp=sum(x[1]for x in pr)
        L0=sum(x[0]*x[1]for x in pr)/Wp
        sp_=sum(x[1]*(x[0]-L0)**2 for x in pr)
        D=max(tend-t2,1.0)
        s=float("inf")
        for kind in("lin","quad","sqrt","mixn"):
            dn=su=sy=0.0
            for c,m,ww in po:
                u=c-t2
                if kind=="lin":
                    z=u
                elif kind=="quad":
                    z=u*u
                elif kind=="sqrt":
                    z=math.sqrt(max(u,0.0))
                else:
                    q=u/D
                    z=0.5*q+0.5*q*q
                dn+=ww*z*z
                su+=ww*z*(m-L0)
                sy+=ww*(m-L0)**2
            if dn<=1e-12:
                continue
            a=su/dn
            if a<=0:
                continue
            s=min(s,sy-a*su)
        if s<float("inf"):
            sc.append((sp_+s,t2))
    if not sc:
        return ta
    return min(sc)[1]

def rs(at,ay,ag,ta,pr_,po_,el):
    pt=sorted((at[i],ay[i])for i in range(len(at))if not ag[i])
    if len(pt)>=8:
        win=[(a,y)for a,y in pt if ta-20.0<=a<=ta+15.0]
        dl=po_-pr_
        if len(win)>=8 and dl>0:
            nw=len(win)
            sy=[0.0]*(nw+1)
            s2=[0.0]*(nw+1)
            for i in range(nw):
                sy[i+1]=sy[i]+win[i][1]
                s2[i+1]=s2[i]+win[i][1]*win[i][1]
            best=(float("inf"),None)
            for k in range(3,nw-2):
                mp=sy[k]/k
                mq=(sy[nw]-sy[k])/(nw-k)
                if mq-mp<0.5*dl:
                    continue
                e=(s2[k]-sy[k]*sy[k]/k)+((s2[nw]-s2[k])-(sy[nw]-sy[k])**2/(nw-k))
                if e<best[0]:
                    best=(e,k)
            if best[1]is not None:
                k=best[1]
                est=0.5*(win[k-1][0]+win[k][0])
                vals=[ay[i]for i in range(len(at))if not ag[i]]
                df=[vals[i+1]-vals[i]for i in range(len(vals)-1)]
                sg=min(max(ms(df)/math.sqrt(2.0),0.02),0.6)
                th=pr_+max(1.5*sg,0.25*dl)
                j=k-1
                while j>=0 and win[j][1]>th:
                    j-=1
                if j+1<k:
                    return 0.5*(win[j][0]+win[j+1][0])if j>=0 else win[0][0]
                return est
    if len(pt)<8:
        return ta
    nw=sum(1 for i in range(len(at))if not ag[i]and ta-15.0<=at[i]<=ta+15.0)
    c,m,w=fb(at,ay,ag,ta-15.0,ta+15.0)
    if nw<8:
        c,m,w=fb(at,ay,ag,at[0],at[-1])
    if len(m)<4:
        return ta
    A,Y,Y2=px(w,m)
    B=len(m)
    bt=(float("inf"),None)
    for s in range(2,B-1):
        e=se(A,Y,Y2,0,s)+se(A,Y,Y2,s,B)
        if e<bt[0]:
            bt=(e,s)
    s=bt[1]
    if s is None:
        return ta
    st=s
    if pr_ is not None and po_ is not None:
        th=pr_+max(0.25*(po_-pr_),0.5*el)
        j=s-1
        while j>=0 and m[j]>th:
            st=j
            j-=1
    eg=c[st]-0.25 if st<s else c[s]
    pv=nx=None
    for a,_ in pt:
        if a<eg:
            pv=a
        elif nx is None:
            nx=a
            break
    if pv is not None and nx is not None:
        return 0.5*(pv+nx)
    return eg

def wt(at,ay,ag,lo,hi,bs,el):
    ix=[i for i in range(len(at))if not ag[i]and lo<=at[i]<=hi]
    if len(ix)<2:
        return False
    pk=max(ay[i]for i in ix)
    dl=pk-bs
    if dl<el:
        return False
    st=None
    for i in ix:
        if ay[i]>bs+0.5*dl:
            st=i
            break
    if st is None:
        return False
    pv=[at[i]for i in range(len(at))if not ag[i]and at[i]<at[st]-1e-9]
    gp=at[st]-pv[-1]if pv else 99.0
    if gp<=2.5:
        return False
    rn=[]
    on=False
    for i in ix:
        if at[i]<at[st]-1e-9:
            continue
        if ay[i]>bs+0.25*dl:
            on=True
            rn.append((at[i],ay[i]))
        elif on:
            break
    if not rn or len(rn)>5:
        return False
    if len(rn)>1 and rn[-1][0]-rn[0][0]>6.0:
        return False
    vl=[v for _,v in rn]
    if vl[0]<max(vl)-0.1:
        return False
    if len(vl)>=2 and vl[-1]>vl[0]-0.15:
        return False
    af=[ay[i]for i in ix if at[i]>rn[-1][0]][:3]
    if af and md(af)-bs>0.75*el:
        return False
    return True

def _flat(tc,mm,on,end):
    post=[(c,v) for c,v in zip(tc,mm) if c>=on]
    if len(post)<6:
        return False
    er=[v for c,v in post if on+12<=c<=on+25]
    lt=[v for c,v in post if c>=end-15]
    if not er or not lt:
        return False
    f1=md(lt)-md(er)
    p0=on+12.0
    th=(end-p0)/3.0
    e2=[v for c,v in post if p0<=c<p0+th]
    l2=[v for c,v in post if c>=p0+2*th]
    if not e2 or not l2:
        return False
    f2=md(l2)-md(e2)
    return f1<0.20 and f2<0.18

def classify(t,v):
    n=len(t)
    if n==0:
        return("insufficient_data",None)
    od=sorted(range(n),key=lambda i:t[i])
    t=[t[i]for i in od]
    v=[v[i]for i in od]
    y=[math.log(x)if x>0 else math.log(1e-12)for x in v]
    ac=fl(t,v)
    at=[t[i]for i in ac]
    av=[v[i]for i in ac]
    ay=[y[i]for i in ac]
    na=len(ac)
    sp=(at[-1]-at[0])if na else 0.0
    if na<15 or sp<14.0:
        return("insufficient_data",None)
    ag=gl(at,av,P["gg"])
    cy=[ay[i]for i in range(na)if not ag[i]]
    if len(cy)<8:
        return("no_change",None)
    df=[cy[i+1]-cy[i]for i in range(len(cy)-1)]
    sr_=min(max(ms(df)/math.sqrt(2.0),0.02),0.6)
    el=max(P["ef"],P["ek"]*sr_)
    tc,mm,w=bn(at,ay,ag,sp)
    B=len(mm)
    if B<6:
        return("no_change",None)
    ft=fm(tc,mm,w)
    b0=bc(ft["s0"],1,float(B))
    cd=[]
    st=ft.get("st")
    if st and st["sp"]is not None and st["dl"]>=el:
        cd.append(("step",bc(st["se"],3,float(B)),st))
    ri=ft.get("ri")
    if ri and ri["sp"]is not None and ri["sl"]>0 and ri["en"]-ri["ic"]>=el:
        cd.append(("rise",bc(ri["se"],3,float(B)),ri))
    sk=ft.get("sk")
    if sk and sk["s1"]is not None and sk["dl"]>=el:
        cd.append(("spike",bc(sk["se"],4,float(B)),sk))
    cd.sort(key=lambda c:c[1])

    if len(cd)>=2 and cd[0][0]=="rise":
        for j in range(1,len(cd)):
            if cd[j][0]=="step" and cd[j][1]-cd[0][1]<5.0:
                cd[0],cd[j]=cd[j],cd[0]
                break

    def ps(sb):
        ix=[i for i in range(len(at))if not ag[i]and at[i]>=tc[sb]-1e-9]
        pr=[i for i in range(len(at))if not ag[i]and at[i]<tc[sb]-1e-9]
        if not ix or not pr:
            return(0,0.0,0,0.0)
        return(len(ix),at[ix[-1]]-at[ix[0]],len(pr),at[pr[-1]]-at[pr[0]])

    def cf(sb):
        pn,ps_,qn,qs=ps(sb)
        return pn>=7 and ps_>=14.0 and qn>=6 and qs>=10.0

    def cn(sb):
        if cf(sb):
            return sb
        t0=tc[sb]
        bt=None
        for s in range(len(tc)):
            if abs(tc[s]-t0)<=10.0 and cf(s):
                if bt is None or abs(tc[s]-t0)<abs(tc[bt]-t0):
                    bt=s
        return bt

    def post_ok(on):
        po=[i for i in range(len(at))if not ag[i]and at[i]>=on-1e-9]
        if len(po)<7:
            return False
        return at[po[-1]]-at[po[0]]>=14.0

    rc_flag=rc(at,ay,ag,el)
    for kd,bic,f in cd:
        if f is None:
            continue

        if bic>=b0-P["mg"]:
            break
        if kd=="step":
            s=cn(f["sp"])
            if s is None:

                if rc_flag:
                    return("insufficient_data",None)
                continue
            pm=mm[s:]
            if len(pm)>=4:
                lt=md(pm[-max(2,len(pm)//3):])
                er=md(pm[:max(2,len(pm)//3)])
                if(lt-er>max(0.15,0.5*f["dl"])and ri is not None
                        and ri["sl"]>0 and ri["se"]<st["se"]*1.15):
                    on=rr(at,ay,ag,tc[ri["sp"]])
                    if post_ok(on):
                        return("sustained_rise",float(on))
                    continue
            on=rs(at,ay,ag,tc[s],f["pr"],f["po"],el)
            if not post_ok(on):
                if rc_flag:
                    return("insufficient_data",None)
                continue
            if wt(at,ay,ag,tc[s]-10.0,tc[s]+15.0,f["pr"],el):
                return("no_change",None)
            return("step_stable",float(on))
        elif kd=="rise":
            s=cn(f["sp"])
            if s is None:
                if rc_flag:
                    return("insufficient_data",None)
                continue
            on=rr(at,ay,ag,tc[s])
            if not post_ok(on):
                if rc_flag:
                    return("insufficient_data",None)
                continue
            if _flat(tc,mm,on,at[-1]) and any(k=="step" for k,_,_ in cd):
                continue
            return("sustained_rise",float(on))
        elif kd=="spike":
            s1=cn(f["s1"])
            if s1 is None:
                if rc_flag:
                    return("insufficient_data",None)
                continue
            _thr=f["l0"]+0.5*(f["l1"]-f["l0"])
            _inw=[i for i in range(len(at)) if not ag[i] and tc[f["s1"]]<=at[i]<=tc[f["s2"]]]
            _cnt=sum(1 for i in _inw if ay[i]>_thr)
            if _cnt<=2 and (_cnt<len(_inw) or tc[f["s2"]]-tc[f["s1"]]<5.0):
                continue
            lb=mm[max(f["s2"],B-max(3,B//5)):]
            ll=md(lb)if lb else f["l0"]
            if ll-f["l0"]>P["sr"]*(f["l1"]-f["l0"]):
                continue
            on=rs(at,ay,ag,tc[s1],f["l0"],f["l1"],el)
            if not post_ok(on):
                if rc_flag:
                    return("insufficient_data",None)
                continue
            if wt(at,ay,ag,tc[s1]-10.0,tc[f["s2"]]+15.0,f["l0"],el):
                return("no_change",None)
            return("spike_recovery",float(on))
    if rc_flag:
        return("insufficient_data",None)
    return("no_change",None)

S=classify

if __name__=="__main__":
    i=os.environ["MAKEFUN_INPUT_DIR"]+"/"
    o=os.environ["MAKEFUN_OUTPUT_DIR"]+"/"
    for n in os.listdir(i):
        if ".in" in n:
            d=json.load(open(i+n))
            a,b=S(d["timestamps"],d["values"])
            json.dump({"label":a,"onset_time":b},open(o+n[:-3]+".out","w"))
