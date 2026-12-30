"""Analytic checks for an unoccupied test fixture. SI units throughout."""
import numpy as np

MU0 = 4e-7 * np.pi
SPEED = 80 * 0.44704
LENGTH = 0.75
LOW, HIGH = 500., 5000.


def counts(length, area_cm2=300., speed=SPEED):
    """Flat horizontal patch, nominal 1/cm²/min, perfect acceptance."""
    mean = area_cm2 * length / speed / 60
    return mean, -np.expm1(-mean)


def skin(f, sigma=3.5e7, mur=1.):
    return 1 / np.sqrt(np.pi * f * MU0 * mur * sigma)


def transmission(f, pitch, thickness, sigma=3.5e7, mur=1.):
    """One-way magnetoquasistatic Fourier mode across a uniform sheet.

    Harmonic convention exp(i wt). Match A and (1/mu) dA/dz at both
    boundaries. No displacement current, finite edges or source loading.
    Includes propagation across thickness. Mode pitch is NOT object size.
    """
    k = 2 * np.pi / np.asarray(pitch)
    q = np.sqrt(k*k + 2j*np.pi*f*MU0*mur*sigma)
    a = q / (mur*k)
    b = np.exp(-q*thickness)
    return 4*a*b / ((1+a)**2 - (1-a)**2*b*b)


def lockin(length, pitch, fs=50000, speed=SPEED):
    """Recover a changing envelope with an intentionally constant I/Q fit."""
    t = np.arange(int(fs*length/speed))/fs
    t -= t.mean()
    phase = 2*np.pi*t[:, None]*[LOW,HIGH]
    X = np.column_stack([np.cos(phase), np.sin(phase)])
    # Unit-amplitude low tone with a spatial Fourier modulation.
    envelope = np.cos(2*np.pi*speed*t/pitch)
    y = X[:, 0]*envelope
    coeff = np.linalg.lstsq(X, y, rcond=None)[0]
    return np.linalg.cond(X), coeff[0], np.linalg.norm(coeff[[1,3]])


def quick_tables():
    for length in (.5,.75,1.,1.5,1.99):
        mean, prob = counts(length)
        yield dict(kind='pass', length_m=length, ms=1000*length/SPEED,
                   expected=mean, p_ge_one=prob, cycles_low=LOW*length/SPEED,
                   cycles_high=HIGH*length/SPEED)
        for pitch in (1., .3, .1, .03, np.inf):
            cond, retained, leak = lockin(length, pitch)
            yield dict(kind='window', length_m=length,
                       pitch_m=str(pitch), condition=cond,
                       low_recovered=retained, high_leak=leak)
    for f in (50, 330, LOW, 1000, HIGH, 20000):
        for p in (.03,.1,.3,1.):
            for gap in (.005,.05,.25,.5,1.):
                for metal, sig, mu in [('air',0,1),('Al',3.5e7,1),
                                      ('steel_proxy_10',6e6,10),('steel_proxy_100',6e6,100)]:
                    b = transmission(f,p,.002,sig,mu)
                    yield dict(kind='mode', frequency_hz=f, pitch_m=p,
                               gap_m=gap, layer=metal, transfer_db=20*np.log10(abs(b))
                               -20*2*np.pi*gap/p/np.log(10),
                               phase_deg=np.angle(b,deg=True))
    # Ideal white input noise and single-pole sensor envelope response.
    # Parameter sweep only, not a particular magnetometer's specification.
    for length in (.75,1.99):
        for asd in (10,100,1000):
            for bw in (20,200,2000):
                for pitch in (.03,.1,.3,1.):
                    mod = SPEED/pitch
                    yield dict(kind='sensor', length_m=length, pitch_m=pitch,
                               noise_ft_sqrt_hz=asd, envelope_bandwidth_hz=bw,
                               modulation_hz=mod, response=1/np.hypot(1,mod/bw),
                               dc_average_rms_ft=asd/np.sqrt(2*length/SPEED))
