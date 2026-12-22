import numpy as np
class Net:  # 드롭아웃까지 적용하는 작은 신경망(Adam)
    def __init__(s,hidden,lr,batch,drop,cls,seed):
        s.h=hidden;s.lr=lr;s.b=batch;s.d=drop;s.cls=cls;s.r=np.random.default_rng(seed);s.W=None;s.t=0
    def init(s,n,o):
        z=[n,*s.h,o];s.W=[s.r.normal(0,np.sqrt(2/(a+b)),(a,b)) for a,b in zip(z,z[1:])];s.B=[np.zeros(b) for b in z[1:]]
        s.m=[np.zeros_like(p) for p in s.W+s.B];s.v=[np.zeros_like(p) for p in s.W+s.B]
    def fwd(s,X,tr=False):
        A=[X];M=[]
        for i,(w,b) in enumerate(zip(s.W,s.B)):
            q=A[-1]@w+b
            if i<len(s.W)-1:
                k=(q>0).astype(float)
                if tr and s.d: k*=(s.r.random(q.shape)>=s.d)/(1-s.d)
                M.append(k);q=q*k
            A.append(q)
        if s.cls: e=np.exp(A[-1]-A[-1].max(1,keepdims=True));A[-1]=e/e.sum(1,keepdims=True)
        return A,M
    def partial_fit(s,X,y,classes=None):
        X=np.asarray(X,float);y=np.asarray(y)
        if s.cls: s.classes_=classes;Y=(y[:,None]==classes[None]).astype(float)
        else: s.mu,s.sd=(s.mu,s.sd) if s.W else (y.mean(),y.std());Y=((y-s.mu)/s.sd)[:,None]
        if s.W is None:s.init(X.shape[1],Y.shape[1])
        for ix in np.array_split(s.r.permutation(len(X)),int(np.ceil(len(X)/s.b))):
            A,M=s.fwd(X[ix],True);d=(A[-1]-Y[ix])/len(ix)*(1 if s.cls else 2);gw=[];gb=[]
            for i in range(len(s.W)-1,-1,-1):
                gw.insert(0,A[i].T@d);gb.insert(0,d.sum(0))
                if i:d=(d@s.W[i].T)*M[i-1]
            s.t+=1;P=s.W+s.B
            for j,g in enumerate(gw+gb):
                s.m[j]=.9*s.m[j]+.1*g;s.v[j]=.999*s.v[j]+.001*g*g;P[j]-=s.lr*(s.m[j]/(1-.9**s.t))/(np.sqrt(s.v[j]/(1-.999**s.t))+1e-8)
    def predict_proba(s,X): return s.fwd(np.asarray(X,float))[0][-1]
    def predict(s,X):
        q=s.fwd(np.asarray(X,float))[0][-1];return s.classes_[q.argmax(1)] if s.cls else q[:,0]*s.sd+s.mu
