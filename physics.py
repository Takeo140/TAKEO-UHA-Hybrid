import numpy as np

SYSTEMS = ("pendulum", "damped_oscillator", "projectile", "orbit", "lorenz")

def rk4(f, y, dt):
    k1=f(y); k2=f(y+dt*k1/2); k3=f(y+dt*k2/2); k4=f(y+dt*k3)
    return y + dt*(k1+2*k2+2*k3+k4)/6

def simulate(system, steps=160, dt=0.025, rng=None):
    rng = rng or np.random.default_rng()
    if system == "pendulum":
        y=np.array([rng.uniform(-1.2,1.2),rng.uniform(-.8,.8),0.,0.])
        def f(s): return np.array([s[1],-np.sin(s[0])-.035*s[1],0.,0.])
    elif system == "damped_oscillator":
        y=np.array([rng.uniform(-1.5,1.5),rng.uniform(-1,1),0.,0.])
        def f(s): return np.array([s[1],-1.8*s[0]-.22*s[1],0.,0.])
    elif system == "projectile":
        y=np.array([rng.uniform(-1,1),rng.uniform(1.5,3.5),rng.uniform(-.5,.5),rng.uniform(1.5,3.)])
        def f(s): return np.array([s[2],s[3],0.,-1.])
    elif system == "orbit":
        a=rng.uniform(0,2*np.pi); r=rng.uniform(.8,1.4); v=np.sqrt(1/r)*rng.uniform(.92,1.08)
        y=np.array([r*np.cos(a),r*np.sin(a),-v*np.sin(a),v*np.cos(a)])
        def f(s):
            r2=max(s[0]**2+s[1]**2,.12); acc=-s[:2]/r2**1.5
            return np.array([s[2],s[3],acc[0],acc[1]])
    elif system == "lorenz":
        y=np.array([rng.uniform(-1.2,1.2),rng.uniform(-1.2,1.2),rng.uniform(.5,1.5),0.])
        def f(s):
            x,yy,z=s[:3]*8
            return np.array([10*(yy-x)/8,(x*(28-z)-yy)/8,(x*yy-(8/3)*z)/8,0.])
    else:
        raise ValueError(f"unknown system: {system}")
    out=np.empty((steps,4),dtype=np.float32)
    for i in range(steps):
        out[i]=y; y=rk4(f,y,dt)
        if not np.isfinite(y).all() or np.max(np.abs(y))>1e4:
            y=np.clip(np.nan_to_num(y),-1e4,1e4)
    return out

def make_dataset(trajectories=300,steps=160,seed=7):
    rng=np.random.default_rng(seed); data=[]
    for i in range(trajectories):
        data.append(simulate(SYSTEMS[i%len(SYSTEMS)],steps,rng=rng))
    order=rng.permutation(len(data))
    return np.stack(data)[order]
