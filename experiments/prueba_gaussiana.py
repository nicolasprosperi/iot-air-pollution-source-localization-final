"""Evaluación OOD: Extra Trees congelado e inversor original vs pluma gaussiana.

La red, datos base y predictores se reconstruyen usando fuentes del Anexo A de la tesis.
No se reentrena ningún modelo con observaciones gaussianas. 
Gaussianos urbanos Pasquill-Gifford: C, D, E (empírico); emisión elevada H=20m,
sensores z=2m, reflexión en suelo. Se suma anchura inicial para fuente
espacialmente extendida, explicitamente elegida como simplificación de modelado.
La intensidad no tiene unidades físicas, así que el factor global Q se ajusta
sobre distribución de entrenamiento (y nunca sobre las etiquetas del test OOD).
"""
from __future__ import annotations
import json
from pathlib import Path
import time
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from joblib import dump

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from benchmark_inversion import SENSORS, SENSOR_XY, solve_one, metrics
from dataset_core import column_roles

# ATENCIÓN: no usar los datos gaussianos en fit; modelo congelado para los tres escenarios.
SEED_TRAIN=20260917
SEED_NOISE=20261112
SEED_MIX=20261113
SEED_BOOT=20261114
H_M=20.0
SENSOR_HEIGHT_M=2.0
INITIAL_SIGMA_Y_M=100.0
INITIAL_SIGMA_Z_M=30.0
CYCLES=3
NOISE_STD_PER_CYCLE=0.8

FEATURES=column_roles(s.sensor_id for s in SENSORS)['features']
PM_COLS=[f'pm25_{s.sensor_id}_mean' for s in SENSORS]


def gaussian_signal(df, classes, factor=1.0):
    """Concentración sin fondo a nivel receptor; devuelve n x 48.

    Fórmula: Q/(2*pi*u*sigma_y*sigma_z) * exp(-y²/(2*sigma_y²))
      * [exp(-(z-H)^2/(2*sigma_z²)) + exp(-(z+H)^2/(2*sigma_z²))].

    sigma_y/z urbanas de Pasquill-Gifford ajustadas por extinción inicial:
      sigma_total = hypot(sigma_PG, sigma_initial).
    Solo concentra a sotavento; a barlovento 0.
    """
    xsource=df[['source_x_m','source_y_m']].to_numpy(dtype=float)
    u=df.wind_speed_m_s.to_numpy(dtype=float)[:,None]
    th=np.deg2rad(df.wind_direction_deg.to_numpy(dtype=float))
    east=(-np.sin(th))[:,None]
    north=(-np.cos(th))[:,None]
    dif=SENSOR_XY[None,:,:]-xsource[:,None,:]
    x=(dif[:,:,0]*east+dif[:,:,1]*north)
    y=np.abs(dif[:,:,0]*north-dif[:,:,1]*east)
    x_eff=np.maximum(x,1.0)
    cl=np.asarray(classes)
    if cl.ndim == 0: cl=np.full(len(df),str(cl))
    if len(cl)!=len(df): raise ValueError('Clase atmosférica por escenario requerida')
    sy_pg=np.empty_like(x_eff)
    sz_pg=np.empty_like(x_eff)
    # Aproximaciones urbanas Pasquill-Gifford, no CFD, no calibradas para CABA.
    for code in ('C','D','E'):
        ix=(cl==code)
        xx=x_eff[ix]
        if code == 'C':
            sy_pg[ix]=.22*xx/np.sqrt(1+.0004*xx)
            sz_pg[ix]=.20*xx
        elif code=='D':
            sy_pg[ix]=.16*xx/np.sqrt(1+.0004*xx)
            sz_pg[ix]=.14*xx/np.sqrt(1+.0003*xx)
        elif code=='E':
            sy_pg[ix]=.11*xx/np.sqrt(1+.0004*xx)
            sz_pg[ix]=.08*xx/np.sqrt(1+.0015*xx)
    if not np.isin(cl,['C','D','E']).all(): raise ValueError('Clase PG desconocida')
    sy=np.hypot(sy_pg,INITIAL_SIGMA_Y_M)
    sz=np.hypot(sz_pg,INITIAL_SIGMA_Z_M)
    q=df.source_intensity.to_numpy(dtype=float)[:,None]*factor
    # numexpr avoided to keep dependencies minimal
    lateral=np.exp(-.5*(y/sy)**2)
    vertical=np.exp(-.5*((SENSOR_HEIGHT_M-H_M)/sz)**2)+np.exp(-.5*((SENSOR_HEIGHT_M+H_M)/sz)**2)
    signal=q/(2*np.pi*np.maximum(u,.5)*sy*sz)*lateral*vertical
    return np.where(x>0,signal,0.0)


def ood_data(base,classes,factor,noise):
    signal=gaussian_signal(base,classes,factor)
    humidity=base.humidity_pct.to_numpy(dtype=float)
    baseline=8.0 + .03*np.maximum(0.,humidity-50)
    # Mismo ruido por sensor y ciclo en D y mixture; escenarios pareados.
    concentration=np.round(np.maximum(0., baseline[:,None,None]+signal[:,:,None]+noise),2).mean(axis=2)
    out=base.copy()
    out.loc[:,PM_COLS]=np.round(concentration,6)
    out['stability_class']=classes
    out['source_signal_peak_ugm3']=signal.max(axis=1)
    out['source_signal_mean_ugm3']=signal.mean(axis=1)
    out['sensor_count_signal_gt_1_5_ugm3']=(signal>1.5).sum(axis=1)
    out['sensor_count_signal_gt_3_ugm3']=(signal>3).sum(axis=1)
    return out


def summarize(name, ids, truth, ml_xy, inversions):
    et=np.linalg.norm(ml_xy-truth,axis=1)
    ls=np.array([r['distance_m'] for r in inversions],dtype=float)
    return {'case':name,'extra_trees':metrics(et),'minimum_squares':metrics(ls),
            'ET_minus_LS_m':float(et.mean()-ls.mean()),
            'minimum_squares_wins_pct':float((ls<et).mean()*100)}


def ci_bootstrap(df,metrics_to_boot=('error_et_m','error_ls_m'),draws=5000):
    rng=np.random.default_rng(SEED_BOOT)
    N=len(df)
    a=df[metrics_to_boot[0]].to_numpy()
    b=df[metrics_to_boot[1]].to_numpy()
    am=np.empty(draws); bm=np.empty(draws); dm=np.empty(draws)
    for i in range(draws):
        indices=rng.integers(0,N,size=N)
        am[i]=a[indices].mean()
        bm[i]=b[indices].mean()
        dm[i]=(a[indices]-b[indices]).mean()
    q=lambda xs: [float(np.quantile(xs,.025)),float(np.quantile(xs,.975))]
    return {'ET_mean_95CI_m':q(am),'LS_mean_95CI_m':q(bm),
            'ET_minus_LS_mean_95CI_m':q(dm),'bootstrap_draws':draws}


def run():
    start=time.perf_counter()
    dataset=pd.read_csv(HERE/'dataset_reconstruido.csv')
    train=dataset[dataset.split.isin(['train','validation'])].copy()
    test=dataset[dataset.split=='test'].copy().reset_index(drop=True)
    print('TRAIN',len(train),'TEST',len(test),flush=True)
    model=ExtraTreesRegressor(n_estimators=300,min_samples_leaf=2,max_features=1.0,
                             random_state=SEED_TRAIN,n_jobs=-1)
    model.fit(train[FEATURES].to_numpy(),train[['source_x_m','source_y_m']].to_numpy())
    dump(model,HERE/'extra_trees_original_reentrenado.joblib',compress=3)
    true=test[['source_x_m','source_y_m']].to_numpy()
    et_original=model.predict(test[FEATURES].to_numpy())
    errs_original=np.linalg.norm(et_original-true,axis=1)
    print('ORIGINAL ET',metrics(errs_original),flush=True)

    baseline=8.0 + .03*np.maximum(0.,train.humidity_pct.to_numpy()-50)
    original_peaks=(train[PM_COLS].to_numpy()-baseline[:,None]).max(axis=1)
    raw_gauss=gaussian_signal(train,'D',factor=1.0)
    calibration=float(np.median(original_peaks)/np.median(raw_gauss.max(axis=1)))
    print('ESCALA Q',calibration,'MED PEAK original',np.median(original_peaks),
          'MED PEAK gauss D',np.median(raw_gauss.max(axis=1))*calibration,flush=True)

    rng_noise=np.random.default_rng(SEED_NOISE)
    noise=rng_noise.normal(0,NOISE_STD_PER_CYCLE,size=(len(test),len(SENSORS),CYCLES))
    classes_rng=np.random.default_rng(SEED_MIX)
    mixture=classes_rng.choice(['C','D','E'],size=len(test),replace=True)
    cases={'gauss_urbana_D':np.full(len(test),'D'),
           'gauss_urbana_CDE':mixture}
    reports={}
    all_preds=[]
    for case,cl in cases.items():
        print('RUNNING',case,'...',flush=True)
        t0=time.perf_counter()
        ood=ood_data(test,cl,calibration,noise)
        pred=model.predict(ood[FEATURES].to_numpy())
        ood['true_x_m']=ood['source_x_m']
        ood['true_y_m']=ood['source_y_m']
        ood['pred_et_x_m']=pred[:,0]
        ood['pred_et_y_m']=pred[:,1]
        ood['error_et_m']=np.linalg.norm(pred-true,axis=1)
        inv=[]
        for i,(_,row) in enumerate(ood.iterrows(),start=1):
            inv.append(solve_one(row,n_starts=5))
            if i%250 == 0:
                print(case,'solver',i,'/',len(ood),'elapsed',round(time.perf_counter()-t0,1),'s',flush=True)
        ood['pred_ls_x_m']=[x['estimated_x_m'] for x in inv]
        ood['pred_ls_y_m']=[x['estimated_y_m'] for x in inv]
        ood['error_ls_m']=[x['distance_m'] for x in inv]
        ood['error_et_baseline_m']=errs_original
        ood['stability_class']=cl
        # Include only essential columns, not full concentrations; full generated data saved separately.
        essential=['scenario_id','true_x_m','true_y_m','source_intensity',
                   'wind_speed_m_s','wind_direction_deg','humidity_pct','stability_class',
                   'source_signal_peak_ugm3','source_signal_mean_ugm3',
                   'sensor_count_signal_gt_1_5_ugm3','sensor_count_signal_gt_3_ugm3',
                   'pred_et_x_m','pred_et_y_m','pred_ls_x_m','pred_ls_y_m',
                   'error_et_baseline_m','error_et_m','error_ls_m']
        result=ood[essential].copy()
        result.to_csv(HERE/f'predicciones_{case}.csv',index=False)
        ood.to_csv(HERE/f'datos_{case}.csv',index=False)
        group=ood.groupby('stability_class').agg(n=('scenario_id','count'),
                 error_et_mean_m=('error_et_m','mean'),error_ls_mean_m=('error_ls_m','mean'),
                 peak_signal_median_ugm3=('source_signal_peak_ugm3','median'),
                 sensors_above_1_5_median=('sensor_count_signal_gt_1_5_ugm3','median'))
        reports[case]={'ET':metrics(ood.error_et_m), 'LS':metrics(ood.error_ls_m),
                        'difference_ET_minus_LS_m':float(ood.error_et_m.mean()-ood.error_ls_m.mean()),
                        'LS_wins_pct':float((ood.error_ls_m<ood.error_et_m).mean()*100),
                        'sensors_gt1_5_median':float(ood.sensor_count_signal_gt_1_5_ugm3.median()),
                        'peak_signal_median':float(ood.source_signal_peak_ugm3.median()),
                        'peak_signal_p99':float(np.quantile(ood.source_signal_peak_ugm3,.99)),
                        'boot':ci_bootstrap(ood),
                        'by_class':group.round(3).to_dict(orient='index'),
                        'informative_at_least_3_sensors':{key:metrics(ood.loc[ood.sensor_count_signal_gt_1_5_ugm3>=3,key]) for key in ['error_et_m','error_ls_m']}}
        all_preds.append(result.assign(case=case))
        print('DONE',case, 'ET',metrics(ood.error_et_m),'LS',metrics(ood.error_ls_m),
              'sec',round(time.perf_counter()-t0,2),flush=True)
    comparison=pd.concat(all_preds,ignore_index=True)
    comparison.to_csv(HERE/'resultados_comparativos.csv',index=False)
    # Add in-domain control from prior saved benchmark identical to original split and tests.
    prev=pd.read_csv(HERE/'comparacion_baseline_original.csv')
    assert prev.scenario_id.tolist()==test.scenario_id.tolist(), 'Test IDs must match'
    assert np.max(abs(prev.extra_trees_distance_m.to_numpy()-errs_original)) < .0001, 'ET consistency failure'
    reports['control_original']={'ET':metrics(errs_original),
         'LS':metrics(prev.distance_m),'reference':'In-domain benchmark previo, misma partición'}
    reports['method']={
      'dataset':'Anexo A de la tesis, reconstruido; no se accedió al joblib original',
      'train_n':len(train), 'test_n':len(test), 'training_seed':SEED_TRAIN,
      'noise_seed':SEED_NOISE, 'mixture_seed':SEED_MIX,
      'gaussian_urban_classes':['C','D','E'], 'height_source_m':H_M,
      'height_sensor_m':SENSOR_HEIGHT_M,
      'initial_spread_y_m':INITIAL_SIGMA_Y_M,
      'initial_spread_z_m':INITIAL_SIGMA_Z_M,
      'emission_scale_Q_per_unit_intensity':calibration,
      'emission_scale_calibration':'ratio of median max source-signal, train+validation only',
      'wind':'constante por escenario, igual que control; direction input remains true wind',
      'humidity':'same baseline and humidity bias as original, not a stressor',
      'noise':'Normal(0,0.8 ug/m3) per cycle, 3 readings per sensor',
      'ET_training':'300 trees / min_samples_leaf=2 / max_features=1.0 / seed=20260917; frozen',
      'LS_training':'none; original inverse model is frozen, uses original function and 5 starts',
      'notes':'Not a real-world validation; urban PG gaussian is simplified and has no canyon/building aerodynamics',
      'elapsed_seconds':round(time.perf_counter()-start,1)
    }
    (HERE/'informe_prueba.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2))
    print('FINAL',json.dumps({k:v for k,v in reports.items() if k!='method'},ensure_ascii=False),flush=True)

if __name__ == '__main__':run()
