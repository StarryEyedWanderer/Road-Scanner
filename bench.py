"""Synthetic two-class coupon experiment. No hardware performance claims."""
import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from physics import transmission, LOW, HIGH

# Deliberately optimistic access to independent, complex spatial modes.
PITCH = np.array([1.,.6,.3,.15,.075,.04])
K = 2*np.pi/PITCH
F = np.array([LOW,HIGH])[None,:,None]
CHANNELS = {'low':([0],1.), 'high':([1],1.),
            'dual_equal':([0,1],2**-.5),'dual_extra':([0,1],1.)}


def response(tau):
    s = 2j*np.pi*F*tau
    return s/(1+s)


def generate(seed, n, gap, shift, noise, wall_mm=2., null=False):
    """Matched labels and hardware for all frequency comparisons.

    First half of latent variables are independent of class. Two classes
    differ in a response time and fine structure, with overlapping variation.
    shift=1 changes background amplitude, phase pattern and wall spread.
    """
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.arange(n)%2)
    cls = np.zeros(n) if null else y
    def draw():
        return rng.standard_normal((n,1,1))
    c = cls[:,None,None]
    d = np.maximum(0.,gap + .002*draw())
    wall = wall_mm*.001*np.clip(1+(.04+.06*shift)*draw(),.5,1.5)
    tau = np.exp(.23*draw())*np.where(c, .00045, .00009)
    # Two symmetric weak lobes at different offsets plus a broad component.
    shape = .65+.35*np.cos(K*(.012+.024*c))
    target = (np.exp(.32*draw()) * shape * response(tau) *
              np.exp(-K*d) * transmission(F,PITCH,wall))
    # Coherent background seen through a nuisance monitor. The nonlinear
    # part is intentionally learnable. No monitor sees target or class.
    u, v = draw(), draw()
    bg = (1+.4*shift)*response(.00022)*np.exp(-.018*K)*(
        u + 1j*v + .45*(u*v)*np.cos(K*(.025+.02*shift)))
    sensor = noise*(rng.normal(size=target.shape)+1j*rng.normal(size=target.shape))
    monitor = np.column_stack([u.ravel(),v.ravel()]) + .03*rng.normal(size=(n,2))
    return target, bg, sensor, monitor, y


def matrix(z):
    return np.concatenate([z.real,z.imag],axis=-1).reshape(len(z),-1)


def observe(batch, arm):
    target,bg,eps,ref,y = batch
    idx,amp = CHANNELS[arm]
    def view(x):
        return matrix((amp*x+eps)[:,idx])
    return view(target+bg), view(target), ref, y


def denoisers(ref, raw, seed):
    # Regress the observed channel vector on the reference, without clean labels.
    for name, model in [('linear',Ridge(alpha=1.)),
                        ('neural',MLPRegressor(hidden_layer_sizes=(32,32),max_iter=450, learning_rate_init=.003, tol=.0005,
                            early_stopping=True, random_state=seed))]:
        learner = make_pipeline(StandardScaler(),model)
        learner.fit(ref,raw)
        yield name,learner


def trial(seed, n, gap, noise, wall_mm, null=False):
    # Independent training, unshifted test and background-shift test.
    train, normal, shifted = [generate(seed*10+i,n,gap,int(i==2),noise,wall_mm,null)
                              for i in range(3)]
    for arm in CHANNELS:
        raw,clean,ref,y = observe(train,arm)
        tests = [observe(b,arm) for b in (normal, shifted)]
        methods = [('raw',None),('oracle_bg',None)]
        methods.extend(denoisers(ref,raw,seed))
        for method,denoiser in methods:
            def features(a,b,r):
                if denoiser is not None:
                    return a-denoiser.predict(r)
                return b if method=='oracle_bg' else a
            model = make_pipeline(StandardScaler(),LogisticRegression(max_iter=400))
            model.fit(features(raw,clean,ref),y)
            for i,(x,z,r,truth) in enumerate(tests):
                signal = features(x,z,r)
                score = model.decision_function(signal)
                residual = np.sqrt(np.mean((signal-z)**2))
                yield dict(seed=seed,n=n,gap_m=gap,noise=noise,wall_mm=wall_mm,
                           null=null,arm=arm,method=method,shift=i,
                           auc=float(roc_auc_score(truth,score)),
                           accuracy=float(np.mean((score>0)==truth)),
                           bg_rmse=float(residual))
