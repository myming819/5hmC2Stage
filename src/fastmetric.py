import numpy as np
class FastMetric:
    """Fixed score ranking, exact tie handling, weighted ROC AUC and step AP."""
    def __init__(self,y,p):
        self.order=np.argsort(-np.asarray(p),kind='stable');self.y=np.asarray(y)[self.order]
        s=np.asarray(p)[self.order];self.starts=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1] if len(s) else np.array([],int)
    def calc(self,w):
        if not len(self.starts):return np.array([np.nan,np.nan])
        ww=np.asarray(w)[self.order]; pos=np.add.reduceat(ww*self.y,self.starts); neg=np.add.reduceat(ww*(1-self.y),self.starts)
        P=pos.sum();N=neg.sum()
        if P<=0 or N<=0:return np.array([np.nan,np.nan])
        cp=np.cumsum(pos);cn=np.cumsum(neg);den=cp+cn
        auc=np.sum(pos*(N-cn+.5*neg))/(P*N)
        ap=np.sum(pos*np.divide(cp,den,out=np.zeros_like(cp,dtype=float),where=den>0))/P
        return np.array([auc,ap])
