from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.signal import welch
import numpy as np
def features(x):
 f,d=welch(x,125,nperseg=250)
 return np.log(1e-8+np.hstack([d[..., (f>=a)&(f<b)].sum(-1)*.5 for a,b in [(8,13),(13,30.1)]]))
def model():return make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
