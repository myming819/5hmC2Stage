"""Small NumPy classifiers with a shared training loop for the matched tabular benchmark."""
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score


def position_indices(columns):
    expected = [f'POS_off{n}_{b}' for n in [*range(-10, 0), *range(1, 11)] for b in 'ACGT']
    found = [c for c in columns if c.startswith('POS_off')]
    if set(found) != set(expected) or len(found) != 80:
        raise ValueError('Expected the 80 positional one-hot columns from the archived Brain input.')
    return [columns.index(c) for c in expected]


def inputs(frame, train_rows, score_rows):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    cols = list(frame.columns)
    pi = position_indices(cols)
    rest = [j for j in range(len(cols)) if j not in pi]
    tab = frame.iloc[:, rest]
    # Explicitly preserve all-missing columns in a fitting partition as zeros.
    keep = tab.iloc[train_rows].notna().any().to_numpy()
    imputer = SimpleImputer(strategy='median')
    sc = StandardScaler()
    def unpack(ids, fit):
        raw = tab.iloc[ids, keep].to_numpy(dtype=np.float32)
        x = imputer.fit_transform(raw) if fit else imputer.transform(raw)
        x = sc.fit_transform(x) if fit else sc.transform(x)
        seq = frame.iloc[ids, pi].to_numpy(dtype=np.float32).copy()
        if not (np.isnan(seq) | (seq==0) | (seq==1)).all():
            raise ValueError('Expected binary base channels and missing values.')
        seq = np.nan_to_num(seq).reshape(-1,2,10,4)
        if (seq.sum(axis=-1)>1).any() or not np.isfinite(x).all():
            raise ValueError('Unexpected sequence or tabular features.')
        return x.astype('float32',copy=False), seq
    return unpack(train_rows,True),unpack(score_rows,False)


def flatten(pair):
    x,seq=pair
    return np.concatenate((x,seq.reshape(len(x),-1)),axis=1)


class Network:
    def __init__(self, dim, cnn, seed, width=64, filters=16, kernel=3, dtype=np.float32):
        self.cnn,self.k=cnn,kernel
        rng=np.random.default_rng(seed)
        def weights(a,b):
            return (rng.standard_normal((a,b))*np.sqrt(2/a)).astype(dtype)
        self.p={}
        if cnn:
            self.p['conv']=weights(4*kernel,filters)
            self.p['bias_conv']=np.zeros(filters,dtype)
        size=dim+(4*filters if cnn else 80)
        self.p.update(hidden=weights(size,width),bias_hidden=np.zeros(width,dtype),
                      head=weights(width,1),bias_head=np.zeros(1,dtype))

    def forward(self,x,s):
        if self.cnn:
            # Each flank is convolved separately. The missing offset zero is never bridged.
            w=np.lib.stride_tricks.sliding_window_view(s,self.k,axis=2).swapaxes(-1,-2)
            w=np.ascontiguousarray(w.reshape(*w.shape[:3],-1))
            z=w@self.p['conv']+self.p['bias_conv'];a=np.maximum(z,0)
            f=np.concatenate((a.mean(axis=2),a.max(axis=2)),axis=-1)
            extra=(w,z,a.argmax(axis=2))
        else:
            f=s
            extra=None
        design=np.concatenate((x,f.reshape(len(x),-1)),axis=1)
        h=np.maximum(design@self.p['hidden']+self.p['bias_hidden'],0)
        logit=(h@self.p['head']+self.p['bias_head']).ravel()
        return logit,(design,h,extra,x.shape[1])

    def gradients(self, pair, y, l2=1e-4):
        x,s=pair
        logit,(design,h,extra,dim)=self.forward(x,s)
        err=((expit(logit)-y)/len(y))[:,None]
        dh=(err@self.p['head'].T)*(h>0)
        g=dict(head=h.T@err,bias_head=err.sum(0),hidden=design.T@dh,bias_hidden=dh.sum(0))
        if self.cnn:
            w,z,ix=extra
            d=(dh@self.p['hidden'][dim:].T).reshape(len(y),2,-1)
            mean_grad,max_grad=np.split(d,2,axis=-1)
            dz=np.broadcast_to(mean_grad[:,:,None,:]/z.shape[2],z.shape).copy()
            dz[np.arange(len(y))[:,None,None],np.arange(2)[None,:,None],ix,np.arange(z.shape[-1])[None,None,:]]+=max_grad
            dz*=z>0
            g['conv']=w.reshape(-1,w.shape[-1]).T@dz.reshape(-1,z.shape[-1])
            g['bias_conv']=dz.sum(axis=(0,1,2))
        for k in g:
            if not k.startswith('bias'):g[k]+=l2*self.p[k]
        return g

    def score(self,pair):
        x,s=pair
        return np.concatenate([self.forward(x[i:i+1024],s[i:i+1024])[0] for i in range(0,len(x),1024)])


def train_net(pair,y,score_pair,cnn,seed,lr,epochs=24,tune_y=None):
    x,s=pair;y=np.asarray(y,dtype=np.float32)
    net=Network(x.shape[1],cnn,seed)
    m={k:np.zeros_like(v) for k,v in net.p.items()}
    v={k:np.zeros_like(w) for k,w in net.p.items()}
    rng=np.random.default_rng(seed+1);step=0;best=None;best_epoch=0
    for epoch in range(1,epochs+1):
        order=rng.permutation(len(y))
        for start in range(0,len(y),512):
            ids=order[start:start+512]
            grad=net.gradients((x[ids],s[ids]),y[ids])
            step+=1
            for k,g in grad.items():
                m[k]=.9*m[k]+.1*g;v[k]=.999*v[k]+.001*g*g
                net.p[k]-=lr*np.sqrt(1-.999**step)/(1-.9**step)*m[k]/(np.sqrt(v[k])+1e-8)
        if tune_y is not None:
            score=net.score(score_pair)
            key=(roc_auc_score(tune_y,score),average_precision_score(tune_y,score))
            if best is None or key>best:
                best,best_epoch=key,epoch
            if epoch-best_epoch>=5:break
    if tune_y is not None:return best,best_epoch
    return net.score(score_pair)
