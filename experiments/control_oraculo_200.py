"""Control diagnóstico de identificabilidad: solución con forma gaussiana VERDADERA.
No es comparación justa ni resultado principal: el oráculo conoce la ecuación usada
para generar el test; el inversor anterior y Extra Trees NO la conocen.
Se evalúan 200 casos muestreados al azar, no los 1500 casos completos.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from benchmark_inversion import SENSOR_XY,MIN_BOUNDS,MAX_BOUNDS
from prueba_gaussiana import gaussian_signal, H_M, SENSOR_HEIGHT_M, INITIAL_SIGMA_Y_M, INITIAL_SIGMA_Z_M

HERE=Path(__file__).resolve().parent
r=pd.read_csv(HERE/'datos_gauss_urbana_D.csv')
base=pd.read_csv(HERE/'predicciones_gauss_urbana_D.csv')
assert (base.scenario_id==r.scenario_id).all()
factor=json.loads((HERE/'informe_prueba.json').read_text())['method']['emission_scale_Q_per_unit_intensity']
inds=np.random.default_rng(20261116).choice(len(r),200,replace=False)

def one_gp(params,u,direction):
 xsrc,ysrc,I=params
 wind=np.deg2rad(direction)
 east,north=-np.sin(wind),-np.cos(wind)
 d=SENSOR_XY-np.array([xsrc,ysrc])
 x=d[:,0]*east+d[:,1]*north
 y=np.abs(d[:,0]*north-d[:,1]*east)
 xe=np.maximum(x,1.)
 sy=np.hypot(.16*xe/np.sqrt(1+.0004*xe),INITIAL_SIGMA_Y_M)
 sz=np.hypot(.14*xe/np.sqrt(1+.0003*xe),INITIAL_SIGMA_Z_M)
 v=np.exp(-.5*((SENSOR_HEIGHT_M-H_M)/sz)**2)+np.exp(-.5*((SENSOR_HEIGHT_M+H_M)/sz)**2)
 sig=factor*I/(2*np.pi*max(u,.5)*sy*sz)*np.exp(-.5*(y/sy)**2)*v
 return np.where(x>0,sig,0.0)

# verify independent numpy implementation matches the source forward model
for ix in inds[:25]:
 row=r.iloc[[ix]]
 vec=one_gp(np.array([row.source_x_m.iloc[0],row.source_y_m.iloc[0],row.source_intensity.iloc[0]]),row.wind_speed_m_s.iloc[0],row.wind_direction_deg.iloc[0])
 expect=gaussian_signal(row,'D',factor=factor)[0]
 assert np.allclose(vec,expect,rtol=1e-12,atol=1e-12)

results=[]
for n,ix in enumerate(inds,1):
 row=r.iloc[ix]; b=8+.03*max(0,row.humidity_pct-50)
 target=np.array([row[f'pm25_S{i:02d}_mean'] for i in range(1,49)])-b
 th=np.deg2rad(row.wind_direction_deg)
 dw=np.array([-np.sin(th),-np.cos(th)])
 peak=SENSOR_XY[np.argmax(target)]
 starts=[peak-dw*450,peak-dw*1200,peak, [4000,3000],peak-dw*2000]
 best_cost=np.inf;best=None
 for xy0 in starts:
  xy0=np.clip(xy0,MIN_BOUNDS[:2]+.01,MAX_BOUNDS[:2]-.01)
  profile=one_gp([*xy0,1.],row.wind_speed_m_s,row.wind_direction_deg)
  i0=np.clip((target@profile)/(profile@profile+1e-8),MIN_BOUNDS[2]+1e-4,MAX_BOUNDS[2]-1e-4)
  def err(params):return one_gp(params,row.wind_speed_m_s,row.wind_direction_deg)-target
  res=least_squares(err,[*xy0,i0],bounds=(MIN_BOUNDS,MAX_BOUNDS),method='trf',max_nfev=150,x_scale='jac')
  if res.cost<best_cost:best_cost=res.cost;best=res.x
 true=np.array([row.source_x_m,row.source_y_m]);oracle_err=float(np.linalg.norm(best[:2]-true))
 results.append({'scenario_id':row.scenario_id,'oracle_error_m':oracle_err,'ET_error_m':float(base.iloc[ix].error_et_m),'LS_wrong_error_m':float(base.iloc[ix].error_ls_m),
                 'signal_peak_ugm3':float(row.source_signal_peak_ugm3),'sensors_gt_1_5':int(row.sensor_count_signal_gt_1_5_ugm3)})
 if n%50==0: print('ORACLE',n,'/',len(inds),flush=True)
res=pd.DataFrame(results);res.to_csv(HERE/'control_oraculo_200.csv',index=False)
s={k:{'mean_m':float(res[k].mean()),'median_m':float(res[k].median()),'p90_m':float(res[k].quantile(.9)), 'within500_pct':float((res[k]<=500).mean()*100)} for k in ('oracle_error_m','ET_error_m','LS_wrong_error_m')}
(HERE/'resumen_oraculo_200.json').write_text(json.dumps({'n':200,'sample_seed':20261116,'method':'5 starts, nonlinear least squares, correct Gaussian D formula (oracle)', 'results':s},indent=2))
print('RESULT',json.dumps(s,indent=2),flush=True)
