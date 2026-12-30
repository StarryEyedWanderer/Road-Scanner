"""A separate inverse problem with known propagation and unknown location."""
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from bench import F, PITCH, K, response, matrix
from physics import transmission


def data(rng, n, gap, noise, shift):
    # Signed translation along one axis in a 0.5 m synthetic domain.
    x=rng.uniform(-.25,.25,(n,1,1))
    pattern=response(.0003)*transmission(F,PITCH,.002)*np.exp(-K*gap)
    signal=pattern*np.exp(-1j*K*x)
    ref=rng.normal(size=(n,2))
    u,v=ref.T[:,:,None,None]
    clutter=response(.0002)*np.exp(-.03*K)*(
        u+1j*v+.4*u*v*np.cos(K*(.02+.03*shift)))
    eps=noise*(rng.normal(size=signal.shape)+1j*rng.normal(size=signal.shape))
    raw=matrix(signal+clutter+eps)
    return np.column_stack([raw,ref+.03*rng.normal(size=ref.shape)]),x.ravel(),matrix(signal+eps)


def locate(seed,n,gap,noise):
    rng=np.random.default_rng(100000+seed)
    X,y,_=data(rng,n,gap,noise,0)
    models=[('linear',Ridge(alpha=1.)),('neural',MLPRegressor(
        hidden_layer_sizes=(64,32),learning_rate_init=.003,early_stopping=True,
        max_iter=350,random_state=seed))]
    fitted={name:make_pipeline(StandardScaler(),model).fit(X,y) for name,model in models}
    grid=np.linspace(-.25,.25,501)
    base=response(.0003)*transmission(F,PITCH,.002)*np.exp(-K*gap)
    templates=matrix(base*np.exp(-1j*K*grid[:,None,None]))
    for shift in [0,1]:
        X,y,clean=data(rng,n,gap,noise,shift)
        # All templates have equal norm. Use the true target model and
        # perfect background removal as an optimistic grid search comparator.
        predictions={name:m.predict(X) for name,m in fitted.items()}
        predictions['oracle_grid']=grid[(clean@templates.T).argmax(axis=1)]
        predictions['center']=np.zeros_like(y)
        for name,pred in predictions.items():
            err=1000*abs(pred-y)
            yield dict(seed=seed,gap_m=gap,noise=noise,shift=shift,method=name,
                       mae_mm=float(err.mean()),p95_mm=float(np.percentile(err,95)),
                       within_10mm=float((err<=10).mean()))
