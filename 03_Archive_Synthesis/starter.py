from pathlib import Path
import numpy as np,csv
root=Path(__file__).parent
def rows(name):
 with open(root/(name+'.csv'),encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def load(k):
 assert len(k)==12 and all(i in '0123456789abcdef' for i in k)
 with np.load(root/'data'/(k+'.npz'),allow_pickle=False) as d:
  x=d['x'];assert d['fs']==125 and d['units']=='uV' and x.shape[0]==len(d['channels'])==10 and x.dtype=='float32' and np.isfinite(x).all()
  return x
def show(k):
 import matplotlib.pyplot as plt
 x=load(k);print(x.shape);plt.plot(np.arange(250)/125,x[0,:250]);plt.xlabel('с');plt.ylabel('мкВ');plt.show()
if __name__=='__main__':print(load('aa9b027c3337').shape)
