"""Comparación reproducible de un inversor físico por mínimos cuadrados y Extra Trees.

Fuentes: simulation.py, dataset_core.py y area.json extraídos literalmente
            del Anexo A de TrabajoFinaldeGrado_bibliografia_corregida_2026.docx.
Los resultados son RECONSTRUIDOS a partir de ese código, no son los artefactos
originales del proyecto local. Las semillas y divisiones coinciden con la tesis.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.ensemble import ExtraTreesRegressor

HERE = Path(__file__).resolve().parent
SRC = HERE / 'from_appendix'
sys.path.insert(0, str(SRC))
from simulation import generate_sensors, load_area
from dataset_core import generate_records, column_roles

AREA = load_area(SRC / 'area.json')
SENSORS = generate_sensors(AREA)
SENSOR_XY = np.array([(s.x_m,s.y_m) for s in SENSORS], dtype=float)
MIN_BOUNDS = np.array([1200,900,60],dtype=float)
MAX_BOUNDS = np.array([6800,5100,220],dtype=float)


def profile(xyi: np.ndarray, wind_speed: float, wind_direction_deg: float) -> np.ndarray:
    # Traducción algebraica exacta de calculate_pm25 sin ruido, fondo ni humedad.
    x,y,intensity = xyi
    diff = SENSOR_XY - np.array([x,y])
    direction = np.radians(wind_direction_deg)
    east = -np.sin(direction)
    north = -np.cos(direction)
    downwind = diff[:,0]*east + diff[:,1]*north
    crosswind = np.abs(diff[:,0]*north - diff[:,1]*east)
    distance = np.hypot(diff[:,0],diff[:,1])
    ret = np.zeros(SENSOR_XY.shape[0])
    upstream = downwind <= 0
    ret[upstream] = intensity * 0.03*np.exp(-distance[upstream]/600.0)
    pos = ~upstream
    longitudinal = downwind[pos]
    width = 250.0 + 0.22*longitudinal
    lateral_factor = np.exp(-(crosswind[pos]**2)/(2.*width**2))
    distance_factor = np.exp(-longitudinal/5500.0)/(1.0+longitudinal/1200.0)
    wind_factor = 1.0/np.sqrt(max(wind_speed,0.5))
    ret[pos] = intensity*lateral_factor*distance_factor*wind_factor
    return ret


def solve_one(record: pd.Series, n_starts: int=5) -> dict:
    observed = np.array([record[f'pm25_{s.sensor_id}_mean'] for s in SENSORS],dtype=float)
    humidity = float(record['humidity_pct'])
    background = 8.0 + max(0.0,humidity-50.0)*0.03
    observed_clean = observed-background
    wind_speed = float(record['wind_speed_m_s'])
    wind_direction_deg = float(record['wind_direction_deg'])
    th = np.radians(wind_direction_deg)
    downwind = np.array([-np.sin(th), -np.cos(th)])
    peak = SENSOR_XY[np.argmax(observed_clean)]
    # Inicializaciones definidas ANTES de evaluar la calidad de las soluciones.
    starts_xy = [
        peak-downwind*450.0,
        peak-downwind*1200.0,
        peak,
        np.array([4000.,3000.]),
        peak-downwind*2000.0,
        np.array([4000.,3000.])+downwind*800.0,
    ][:n_starts]
    lower = MIN_BOUNDS
    upper = MAX_BOUNDS
    def residual(params):
        return profile(params,wind_speed,wind_direction_deg)-observed_clean
    best = None
    best_cost = float('inf')
    evals = 0
    for xy in starts_xy:
        xy = np.maximum(np.minimum(xy,upper[:2]-0.01),lower[:2]+0.01)
        # Intensidad estimada en arranque, no la intensidad real de la fuente.
        k = profile([*xy,1.0],wind_speed,wind_direction_deg)
        i0 = np.clip(np.dot(observed_clean,k)/(np.dot(k,k)+1e-9),lower[2]+1e-4,upper[2]-1e-4)
        z0 = np.array([*xy,i0])
        result = least_squares(residual,z0,bounds=(lower,upper),method='trf',
                               max_nfev=125,xtol=1e-7,ftol=1e-7,gtol=1e-7)
        evals += result.nfev
        if result.cost < best_cost:
            best = result.x
            best_cost = result.cost
    real = np.array([record['source_x_m'],record['source_y_m']])
    return {'scenario_id':record['scenario_id'], 'split':record['split'],
            'true_x_m':real[0],'true_y_m':real[1],
            'estimated_x_m':best[0],'estimated_y_m':best[1],
            'estimated_intensity':best[2],
            'true_intensity':float(record['source_intensity']),
            'distance_m':float(np.linalg.norm(best[:2]-real)),
            'cost':float(best_cost), 'function_evaluations':evals,
            'wind_speed_m_s':wind_speed,'wind_direction_deg':wind_direction_deg,
            'humidity_pct':humidity}


def metrics(err):
    err=np.asarray(err,dtype=float)
    return {'n':int(len(err)), 'mean_distance_m':float(np.mean(err)),
            'median_distance_m':float(np.median(err)),
            'p90_distance_m':float(np.quantile(err,.9)),
            'within_500m_pct':float(np.mean(err<=500)*100),
            'within_1000m_pct':float(np.mean(err<=1000)*100)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--n-scenarios',type=int,default=10000)
    parser.add_argument('--limit',type=int,default=0,help='0 = test completo')
    parser.add_argument('--starts',type=int,default=5)
    parser.add_argument('--no-ml',action='store_true')
    args=parser.parse_args()
    t=time.perf_counter()
    path=HERE/'dataset_reconstruido.csv'
    if path.exists() and len(pd.read_csv(path,usecols=['scenario_id']))==args.n_scenarios:
        df=pd.read_csv(path)
        print('DATASET CARGADO',len(df),flush=True)
    else:
        records, roles=generate_records(AREA,args.n_scenarios,3,20260917,'v001')
        df=pd.DataFrame.from_records(records)
        df.to_csv(path,index=False)
        print('DATASET GENERADO',len(df),f'{time.perf_counter()-t:.2f}s',flush=True)
    features=column_roles(s.sensor_id for s in SENSORS)['features']
    train=df[df.split.isin(['train','validation'])]
    test=df[df.split=='test']
    if args.limit: test=test.head(args.limit)
    print('Particiones',{x:int((df.split==x).sum()) for x in ['train','validation','test']},flush=True)
    print('TEST',len(test),'starts',args.starts,flush=True)

    ml_dists=None
    if not args.no_ml:
        print('ENTRENANDO EXTRA TREES 300 / min_samples_leaf=2 / max_features=1.0',flush=True)
        mt=time.perf_counter()
        model=ExtraTreesRegressor(n_estimators=300,min_samples_leaf=2,max_features=1.0,
                                  random_state=20260917,n_jobs=-1)
        model.fit(train[features].to_numpy(),train[['source_x_m','source_y_m']].to_numpy())
        preds=model.predict(test[features].to_numpy())
        true=test[['source_x_m','source_y_m']].to_numpy()
        ml_dists=np.linalg.norm(preds-true,axis=1)
        print('EXTRA TREES',metrics(ml_dists), 'seg',round(time.perf_counter()-mt,2),flush=True)
    print('MINIMOS CUADRADOS',flush=True)
    sol=[]
    for i,(_,row) in enumerate(test.iterrows(),start=1):
        sol.append(solve_one(row,args.starts))
        if i%250==0 or i==len(test):
            print('SOLVER',i,'/',len(test),f'sec {time.perf_counter()-t:.1f}',flush=True)
    results=pd.DataFrame(sol)
    if ml_dists is not None:
        results['extra_trees_distance_m']=ml_dists
        results['difference_ls_minus_ml_m']=results['distance_m']-ml_dists
    results.to_csv(HERE/'comparacion_por_escenario.csv',index=False)
    summary={'dataset_source':'Anexo A de la tesis (reconstruido, no artefacto original)',
             'area_m':[8000,6000], 'sensors':48,'seed':20260917,
             'train_count':len(train),'test_count':len(test),
             'solver':'scipy.optimize.least_squares; five starts; bounded x/y/intensity',
             'least_squares':metrics(results['distance_m']),
             'extra_trees':metrics(ml_dists) if ml_dists is not None else None,
             'elapsed_seconds':round(time.perf_counter()-t,1)}
    (HERE/'resumen_resultados.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    print('RESULT',json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
