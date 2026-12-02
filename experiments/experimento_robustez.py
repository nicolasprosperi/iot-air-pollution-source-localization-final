#!/usr/bin/env python3
"""Segunda iteración de entrenamiento: condiciones equilibradas y TEST independiente nuevo.

Comparaciones exploratorias, con semillas prefijadas. El test externo de este script
no se ha empleado para seleccionar hiperparámetros ni calibrar parámetros de emisión.
Las hipótesis y nuevas familias se eligieron después del experimento multifamilia;
ese primer test ya fue consultado, razón para generar un test externo separado aquí.
"""
from __future__ import annotations
import sys, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
import joblib

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'from_appendix'))
from simulation import new_scenario, calculate_pm25
from dataset_core import column_roles
from experimento_multifamilia import (SENSORS,SENSOR_XY,PM_COLS,FEATURES,
    gaussian_signal,gaussian_rural_signal,ood_data,from_signal,
    metrics,conf_paired,SEED,N_TREES)

TRAIN_SEED=20261125
TEST_SEED=20261126
TEST_NOISE_SEED=20261127
TEST_BIAS_SEED=20261128
TEST_WIND_SEED=20261129
TRAIN_SCALE_SEED=20261130
COUNT=1500
SENSOR_N=len(SENSORS)


def original_plume_vectorized(df,deg):
    """Solo aporte de la fuente de simulation.py, sin fondo ni ruido.
    Deg: array n grados; permite escenario con viento por ciclo.
    """
    pos=df[['source_x_m','source_y_m']].to_numpy(dtype=float)
    dif=SENSOR_XY[None,:,:]-pos[:,None,:]
    wind=np.deg2rad(np.asarray(deg,dtype=float))
    east=-np.sin(wind)[:,None]; north=-np.cos(wind)[:,None]
    down=dif[:,:,0]*east+dif[:,:,1]*north
    across=np.abs(dif[:,:,0]*north-dif[:,:,1]*east)
    distance=np.hypot(dif[:,:,0],dif[:,:,1])
    along=np.maximum(down,0)
    width=250.0+.22*along
    intensity=df.source_intensity.to_numpy(dtype=float)[:,None]
    u=np.maximum(.5,df.wind_speed_m_s.to_numpy(dtype=float))[:,None]
    source_down=(intensity*np.exp(-across*across/(2*width*width))
        *np.exp(-along/5500)/(1+along/1200)/np.sqrt(u))
    source_up=intensity*.03*np.exp(-distance/600)
    return np.where(down<=0,source_up,source_down)


def variable_wind_df(df,seed,angle_low=25,angle_high=25):
    rng=np.random.default_rng(seed)
    n=len(df)
    amplitude=rng.uniform(angle_low,angle_high,size=n)
    offset=[-amplitude,np.zeros(n),amplitude]
    background=8+.03*np.maximum(df.humidity_pct.to_numpy()-50,0)
    allcycle=[]
    for x in offset:
        direction=(df.wind_direction_deg.to_numpy()+x)%360
        signal=original_plume_vectorized(df,direction)
        noise=rng.normal(0,.8,size=signal.shape)
        allcycle.append(np.round(np.maximum(0,background[:,None]+signal+noise),2))
    out=df.copy()
    out.loc[:,PM_COLS]=np.round(np.mean(allcycle,axis=0),6)
    return out


def bias_df(df,seed,sd_offset=2.0,sd_gain=.07,per_scenario=False):
    rng=np.random.default_rng(seed)
    n=len(df)
    num=n if per_scenario else 1
    offsets=rng.normal(0,sd_offset,size=(num,SENSOR_N))
    gains=np.clip(1+rng.normal(0,sd_gain,size=(num,SENSOR_N)),.7,1.3)
    out=df.copy()
    out.loc[:,PM_COLS]=np.round(np.maximum(0,df[PM_COLS].to_numpy()*gains+offsets),6)
    return out


def independent_heldout(n=COUNT,seed=TEST_SEED):
    rng=random.Random(seed)
    records=[]
    for i in range(n):
        scene=new_scenario(__import__('benchmark_inversion').AREA,rng)
        measurement={s.sensor_id:0.0 for s in SENSORS}
        for cyc in range(3):
            for sen in SENSORS:
                measurement[sen.sensor_id]+=calculate_pm25(sen,scene,rng)
        row={'scenario_id':f'confirmacion-externa-{i+1:06d}', 'split':'confirmacion_externa',
             'wind_speed_m_s':scene.wind_speed_m_s,
             'wind_direction_deg':scene.wind_direction_deg,
             'wind_direction_sin':scene.wind_direction_sin,
             'wind_direction_cos':scene.wind_direction_cos,
             'temperature_c':scene.temperature_c,
             'humidity_pct':scene.humidity_pct,
             'source_intensity':scene.source_intensity,
             'source_x_m':scene.source_x_m,
             'source_y_m':scene.source_y_m}
        for s in SENSORS:
            row[f'pm25_{s.sensor_id}_mean']=round(measurement[s.sensor_id]/3,6)
        records.append(row)
    return pd.DataFrame(records)


def main():
    t=time.perf_counter()
    data=pd.read_csv(HERE/'dataset_reconstruido.csv')
    tr=data[data.split.isin(['train','validation'])].reset_index(drop=True)
    assert len(tr)==8500
    original_model=joblib.load(HERE/'extra_trees_original_reentrenado.joblib')
    multi_model=joblib.load(HERE/'extra_trees_multifamilia.joblib')
    original_bg=8+.03*np.maximum(tr.humidity_pct.to_numpy()-50,0)
    orig_peak=(tr[PM_COLS].to_numpy()-original_bg[:,None]).max(axis=1)
    q=float(np.median(orig_peak)/np.median(gaussian_signal(tr,'D',1.0).max(axis=1)))
    train_noise=np.random.default_rng(TRAIN_SCALE_SEED).normal(0,.8,size=(len(tr),SENSOR_N,3))
    train_classes=np.random.default_rng(TRAIN_SEED).choice(['C','D','E'],size=len(tr))
    train_g=ood_data(tr,train_classes,q,train_noise)
    train_w=variable_wind_df(tr,TRAIN_SEED+1,angle_low=10,angle_high=30)
    train_b=bias_df(tr,TRAIN_SEED+2,per_scenario=True)
    train_parts=[tr,train_g,train_w,train_b]
    X=np.concatenate([d[FEATURES].to_numpy(dtype=np.float32) for d in train_parts],axis=0)
    y=np.tile(tr[['source_x_m','source_y_m']].to_numpy(dtype=np.float32),(4,1))
    rng=np.random.default_rng(TRAIN_SEED+3)
    idx=rng.permutation(len(X));X=X[idx];y=y[idx]
    assert X.shape==(34000,53)
    print('Entrenamiento robusto',X.shape,'parámetros 300 trees/leaf=2/maxfeat=1.0',flush=True)
    model=ExtraTreesRegressor(n_estimators=N_TREES,min_samples_leaf=2,max_features=1.0,
                              random_state=SEED,n_jobs=4)
    start_train=time.perf_counter()
    model.fit(X,y)
    print('FIT done sec',round(time.perf_counter()-start_train,2),flush=True)
    joblib.dump(model,HERE/'extra_trees_robusto.joblib',compress=3)
    del X,y,train_parts,train_b,train_w,train_g

    test=independent_heldout()
    assert not set(test.scenario_id)&set(tr.scenario_id)
    test.to_csv(HERE/'datos_nueva_confirmacion.csv',index=False)
    rng_test=np.random.default_rng(TEST_NOISE_SEED)
    nnoise=rng_test.normal(0,.8,size=(len(test),SENSOR_N,3))
    classes=np.random.default_rng(TEST_NOISE_SEED+1).choice(['C','D','E'],size=len(test))
    cases={'original_interno':test,
           'gauss_urbana_CDE_entrenada':ood_data(test,classes,q,nnoise),
           'gauss_rural_D_parametros_nuevos':from_signal(test,gaussian_rural_signal(test,q),nnoise,'rural_D'),
           'viento_variable_25grados_entrenado':variable_wind_df(test,TEST_WIND_SEED,25,25),
           'viento_variable_40grados_no_visto':variable_wind_df(test,TEST_WIND_SEED+1,40,40),
           'sesgos_sensores_fijos_2_7':bias_df(test,TEST_BIAS_SEED,2,.07,False),
           'sesgos_sensores_fijos_3_10_no_visto':bias_df(test,TEST_BIAS_SEED+1,3,.10,False)}
    results=[];preds=[]
    models=[('original',original_model),('gaussianas',multi_model),('robusto',model)]
    for name,dt in cases.items():
        X=dt[FEATURES].to_numpy(dtype=np.float32)
        y=dt[['source_x_m','source_y_m']].to_numpy(dtype=float)
        out={'test_regime':name,'n':len(dt)}
        frame=pd.DataFrame({'scenario_id':dt.scenario_id,'regimen':name,
            'true_x_m':dt.source_x_m,'true_y_m':dt.source_y_m,
            'wind_speed':dt.wind_speed_m_s,'intensity':dt.source_intensity})
        losses={}
        for lab,mod in models:
            predict=mod.predict(X)
            err=np.linalg.norm(predict-y,axis=1)
            losses[lab]=err
            out[lab]=metrics(err)
            frame[f'error_{lab}_m']=err
            frame[f'pred_{lab}_x_m']=predict[:,0]
            frame[f'pred_{lab}_y_m']=predict[:,1]
        out['mejora_robusto_vs_original_m']=float(losses['original'].mean()-losses['robusto'].mean())
        out['ic95_mejora_robusto_vs_original_m']=conf_paired(losses['original'],losses['robusto'])
        out['mejora_robusto_vs_gaussianas_m']=float(losses['gaussianas'].mean()-losses['robusto'].mean())
        out['ic95_mejora_robusto_vs_gaussianas_m']=conf_paired(losses['gaussianas'],losses['robusto'])
        results.append(out);preds.append(frame)
        print(name, ' ORIGINAL',round(losses['original'].mean(),1),
              ' GAUSSIAN',round(losses['gaussianas'].mean(),1),
              ' ROBUST',round(losses['robusto'].mean(),1),flush=True)
    pd.concat(preds).to_csv(HERE/'predicciones_confirmacion_10500.csv',index=False)
    table=pd.DataFrame([{'Condicion':x['test_regime'],'Escenarios':x['n'],
        **{f'{z}_medio_m':x[z]['mean_distance_m'] for z in ['original','gaussianas','robusto']},
        **{f'{z}_dentro_500_pct':x[z]['within_500m_pct'] for z in ['original','gaussianas','robusto']},
        'Diferencia_robusto_original_m':x['mejora_robusto_vs_original_m'],
        'IC95_robusto_original_inf':x['ic95_mejora_robusto_vs_original_m'][0],
        'IC95_robusto_original_sup':x['ic95_mejora_robusto_vs_original_m'][1],
        'Diferencia_robusto_gaussianas_m':x['mejora_robusto_vs_gaussianas_m']} for x in results])
    table.to_csv(HERE/'resumen_confirmacion.csv',index=False)
    report={'design':{'seed_test':TEST_SEED,'n_test_scenarios':COUNT,
      'decision':'Test fresco tras inspección del experimento mixto previo; no usar test previo para confirmar ajustes',
      'training_unique_scenarios':len(tr),'training_examples':len(tr)*4,
      'training_conditions':['original','gauss urbano C/D/E aleatoria','viento variable: amplitud 10 a 30 grados por escenario','sesgo por sensor y escenario random N(0,2) ug/m3 mas ganancia sd=7%'],
      'comparable_model_params':'Todos 300 trees, min_samples_leaf=2, max_features=1.0',
      'important_note':'La plantilla de escenarios y dispersión sigue siendo sintética; test externo significa independiente de datos de entrenamiento, NO datos reales',
      'test_regimes':list(cases),'Q_from_training_only':q},'results':results,
      'elapsed_seconds':round(time.perf_counter()-t,1)}
    (HERE/'informe_robustez.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print('FIN robustez s',round(time.perf_counter()-t,1),flush=True)

if __name__=='__main__':main()
