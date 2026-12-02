# exact MVA, closed network: queueing stations + delay Z; per-record demands in cyc
def mva(D, Z, K):
    Q=[0.0]*len(D); out=[]
    for k in range(1,K+1):
        R=[d*(1+q) for d,q in zip(D,Q)]; Rt=sum(R)+Z; X=k/Rt
        Q=[X*r for r in R]; out.append((k,1/X,[X*d for d in D]))
    return out
meas={1:9144,2:5503,3:4289,4:3682,5:3318}  # gat1c corrected fit C=1862+7282/k (SA SRQH 8K H32)
for name,D in [("issue+smem separate",[2119,2260]),("one MIO-like station",[2260]),("issue only",[2119])]:
    Z=9144-sum(D)
    print(name,"Z=",Z)
    for k,C,U in mva(D,Z,8): print("  k",k,"C",round(C),"meas",meas.get(k),"util",[round(u,2) for u in U])
print("---- what reaches 2389 (with measured/MVA factor 1.13 and without)")
def C5(D,Z,k=5): return mva(D,Z,k)[-1][1]
D=[2119,2260]; Z=4765
for f in (1.0,1.13):
    # Z cut needed
    import math
    zc=None
    for z in range(4765,-1,-5):
        if f*C5(D,z)<=2389: zc=z;break
    dc=None
    for s in [x/100 for x in range(100,40,-1)]:
        if f*C5([d*s for d in D],Z)<=2389: dc=s;break
    kc=None
    for k in range(5,40):
        if f*C5(D,Z,k)<=2389: kc=k;break
    print(f"factor {f}: Z needed {zc} (now 4765), or D scale {dc}, or k {kc}")
print("k=5 C with D cut 10% and Z cut 30%:", round(1.13*C5([d*0.9 for d in D],4765*0.7)))
