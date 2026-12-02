#!/usr/bin/env python3
"""Entrenamiento con varios generadores; evaluación independiente e inédita.

No utiliza datos de prueba, ni su intensidad o coordenadas, en las entradas de inferencia.
Train: 8.500 escenarios originales distintos; cuatro versiones por escenario:
  función original + gaussianas urbanas C, D, E. 4*8500=34000 filas.
Test: 1.500 escenarios nuevos creados con otra semilla; seis regímenes:
  1 original, 2 gaussianos urbanos D y CDE, 3 gauss rural D (variante de parámetros
  NO vista, no otro algoritmo físico), 4 viento cambiante en tres ciclos original,
  5 sesgos de sensor sistemáticos fijos (otra fuente de cambio NO vista).

El modelo antiguo permanece intacto, reconstruido a partir del anexo de la tesis.
Las etiquetas de test sólo se consultan tras las predicciones, para evaluación.
"""
from __future__ import annotations
import sys, json, random, time
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesRegressor
from sklearn import __version__ as skl_version

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'from_appendix'))
from simulation import new_scenario, calculate_pm25
from dataset_core import column_roles
from prueba_gaussiana import gaussian_signal, ood_data, SENSORS, SENSOR_XY, PM_COLS
from benchmark_inversion import AREA, metrics

SEED=20260917
SEED_AUG=20261118
SEED_NEW=20261119
SEED_G_NOISE=20261120
SEED_CLASS=20261121
SEED_VARY_WIND=20261122
SEED_BIAS=20261123
SEED_BOOT=20261124
N_NEW=1500
N_TREES=300
FEATURES=column_roles(s.sensor_id for s in SENSORS)['features']
MODEL_ORIGINAL=HERE/'extra_trees_original_reentrenado.joblib'


def gaussian_rural_signal(df,factor):
    """Pluma gaussiana rural D (misma ecuación general, otros coeficientes).
    Coeficientes deliberados de dispersión lateral/vertical más estrecha para campo abierto:
      sy=0.08*x/(1+0.0001*x)^0.5; sz=0.06*x/(1+0.0015*x)^0.5.
    Misma inicialización de anchura para facilitar comparación con gaussianas urbanas.
    No calibrada a CABA; NO es una prueba física de despliegue urbano.
    """
    xy=df[['source_x_m','source_y_m']].to_numpy(dtype=float)
    u=np.maximum(.5,df.wind_speed_m_s.to_numpy(dtype=float))[:,None]
    deg=np.deg2rad(df.wind_direction_deg.to_numpy(dtype=float))
    east=-np.sin(deg)[:,None]
    north=-np.cos(deg)[:,None]
    vec=SENSOR_XY[None,:,:]-xy[:,None,:]
    downwind=vec[:,:,0]*east+vec[:,:,1]*north
    crosswind=np.abs(vec[:,:,0]*north-vec[:,:,1]*east)
    x=np.maximum(downwind,1.0)
    sy=np.hypot(.08*x/np.sqrt(1+.0001*x),100.0)
    sz=np.hypot(.06*x/np.sqrt(1+.0015*x),30.0)
    lateral=np.exp(-.5*(crosswind/sy)**2)
    vertical=np.exp(-.5*((2-20)/sz)**2)+np.exp(-.5*((2+20)/sz)**2)
    q=df.source_intensity.to_numpy(dtype=float)[:,None]*factor
    source=q/(2*np.pi*u*sy*sz)*lateral*vertical
    return np.where(downwind>0,source,0.0)


def from_signal(base,signal,noise,regime):
    output=base.copy()
    baselines=8.0+.03*np.maximum(0,base.humidity_pct.to_numpy()-50.0)
    conc=np.round(np.maximum(0,baselines[:,None,None]+signal[:,:,None]+noise),2).mean(axis=2)
    output.loc[:,PM_COLS]=np.round(conc,6)
    output['regime']=regime
    return output


def generate_heldout(n=N_NEW):
    """Escenarios físicamente independientes de los 10.000 originales."""
    rng=random.Random(SEED_NEW)
    data=[]
    for j in range(n):
        sc=new_scenario(AREA,rng)
        row={'scenario_id':f'externo-202611-{j+1:06d}',
             'split':'external_holdout',
             'wind_speed_m_s':sc.wind_speed_m_s,
             'wind_direction_sin':sc.wind_direction_sin,
             'wind_direction_cos':sc.wind_direction_cos,
             'wind_direction_deg':sc.wind_direction_deg,
             'temperature_c':sc.temperature_c,
             'humidity_pct':sc.humidity_pct,
             'source_intensity':sc.source_intensity,
             'source_x_m':sc.source_x_m,
             'source_y_m':sc.source_y_m}
        readings={s.sensor_id:[] for s in SENSORS}
        for cycle in range(3):
            for sensor in SENSORS:
                readings[sensor.sensor_id].append(calculate_pm25(sensor,sc,rng))
        for s in SENSORS:
            row[f'pm25_{s.sensor_id}_mean']=round(float(np.mean(readings[s.sensor_id])),6)
        data.append(row)
    return pd.DataFrame(data)


def variable_wind_test(base):
    """En cada escenario, el viento oscila -25°, 0°, +25° entre ciclos.

    Los inputs informan dirección central (media circular en este diseño simétrico).
    Cada sensor integra las tres condiciones con ruido de lectura independiente.
    Modelo original no se altera; se modifica sólo el proceso generador de test.
    """
    rng=random.Random(SEED_VARY_WIND)
    rows=[]
    for _,r in base.iterrows():
        from simulation import Scenario
        # Las propiedades ajenas a la función no intervienen.
        sc=Scenario(scenario_id=r.scenario_id,started_at='heldout',
            source_x_m=r.source_x_m,source_y_m=r.source_y_m,
            source_latitude=0,source_longitude=0,
            source_intensity=r.source_intensity,
            wind_speed_m_s=r.wind_speed_m_s,wind_direction_deg=r.wind_direction_deg,
            wind_direction_sin=r.wind_direction_sin,wind_direction_cos=r.wind_direction_cos,
            temperature_c=r.temperature_c,humidity_pct=r.humidity_pct)
        reads={s.sensor_id:[] for s in SENSORS}
        for offset in [-25.0,0.0,+25.0]:
            direction=(sc.wind_direction_deg+offset)%360
            ang=np.deg2rad(direction)
            sc_cycle=replace(sc,wind_direction_deg=direction,
                             wind_direction_sin=np.sin(ang),wind_direction_cos=np.cos(ang))
            for sensor in SENSORS:
                reads[sensor.sensor_id].append(calculate_pm25(sensor,sc_cycle,rng))
        row=r.copy()
        for sensor in SENSORS:
            row[f'pm25_{sensor.sensor_id}_mean']=round(float(np.mean(reads[sensor.sensor_id])),6)
        rows.append(row)
    df=pd.DataFrame(rows).reset_index(drop=True)
    df['regime']='viento_variable_25grados'
    return df


def sensor_bias_test(base):
    """Sesgo fijo por sensor, tanto aditivo (sigma=2) como de ganancia (sigma=7%).

    Se toma una sola vez y persiste a través de todos los escenarios, simulando
    calibraciones heterogéneas. No se usa verdad de prueba para corregir.
    """
    rng=np.random.default_rng(SEED_BIAS)
    additive=rng.normal(0,2.0,len(SENSORS))
    gains=np.clip(1+rng.normal(0,.07,len(SENSORS)),.8,1.2)
    df=base.copy()
    df.loc[:,PM_COLS]=np.round(np.maximum(0,df[PM_COLS].to_numpy()*gains[None,:]+additive[None,:]),6)
    df['regime']='sesgos_sensores_fijos'
    bias={'additive_ug_m3':dict(zip([s.sensor_id for s in SENSORS],additive.tolist())),
          'gain':dict(zip([s.sensor_id for s in SENSORS],gains.tolist()))}
    return df,bias


def conf_paired(old,new,n_boot=3000):
    old=np.asarray(old);new=np.asarray(new)
    rng=np.random.default_rng(SEED_BOOT)
    n=len(old)
    dif=old-new
    ci=[]
    for _ in range(n_boot):
        idx=rng.integers(0,n,n)
        ci.append(dif[idx].mean())
    return [float(np.quantile(ci,.025)),float(np.quantile(ci,.975))]


def main():
    start=time.perf_counter()
    df=pd.read_csv(HERE/'dataset_reconstruido.csv')
    train=df[df.split.isin(['train','validation'])].copy().reset_index(drop=True)
    assert len(train)==8500 and len(df)==10000
    assert len(set(train.scenario_id))==len(train)
    X0=train[FEATURES].to_numpy(dtype=np.float32)
    y0=train[['source_x_m','source_y_m']].to_numpy(dtype=np.float32)
    if not MODEL_ORIGINAL.exists():
        print('Reconstruyendo Extra Trees original desde el anexo',flush=True)
        original=ExtraTreesRegressor(n_estimators=N_TREES,min_samples_leaf=2,max_features=1.0,
                   random_state=SEED,n_jobs=4)
        original.fit(train[FEATURES].to_numpy(dtype=np.float32),train[['source_x_m','source_y_m']].to_numpy())
        joblib.dump(original,MODEL_ORIGINAL,compress=3)
        del original
    model_old=joblib.load(MODEL_ORIGINAL)
    # Check recovered original reference not divergent
    oldref=df[df.split=='test']
    old_err=np.linalg.norm(model_old.predict(oldref[FEATURES].to_numpy())-oldref[['source_x_m','source_y_m']].to_numpy(),axis=1)
    assert 277.0<old_err.mean()<277.5, f'Baseline original incorrecta: {old_err.mean()}'
    print('CHECK original control',round(float(old_err.mean()),3),flush=True)

    original_bg=8.0+.03*np.maximum(0.,train.humidity_pct.to_numpy()-50)
    peak_orig=(train[PM_COLS].to_numpy()-original_bg[:,None]).max(axis=1)
    med_raw=np.median(gaussian_signal(train,'D',1.0).max(axis=1))
    fac=float(np.median(peak_orig)/med_raw)
    print('Calibración Q sólo con train+val',round(fac,3),flush=True)
    rng=np.random.default_rng(SEED_AUG)
    gauss_augment=[]
    for cl in ['C','D','E']:
        noise=rng.normal(0,.8,size=(len(train),len(SENSORS),3))
        gauss=ood_data(train,np.full(len(train),cl),fac,noise)
        gauss_augment.append(gauss[FEATURES].to_numpy(dtype=np.float32))
    XA=np.vstack([X0,*gauss_augment])
    ya=np.tile(y0,(4,1))
    assert XA.shape==(34000,53) and ya.shape==(34000,2)
    perm=np.random.default_rng(SEED_AUG+1).permutation(len(XA))
    XA=XA[perm];ya=ya[perm]
    print('Entrenamiento mixto:',XA.shape,'árboles:',N_TREES,flush=True)
    mtime=time.perf_counter()
    model_new=ExtraTreesRegressor(n_estimators=N_TREES,min_samples_leaf=2,max_features=1.0,
                                  random_state=SEED,n_jobs=4)
    model_new.fit(XA,ya)
    print('Entrenamiento terminado seg',round(time.perf_counter()-mtime,2),flush=True)
    joblib.dump(model_new,HERE/'extra_trees_multifamilia.joblib',compress=3)
    del XA,ya,gauss_augment

    print('Generando 1.500 escenarios externos independientes ...',flush=True)
    base=generate_heldout()
    assert not set(base.scenario_id)&set(df.scenario_id)
    base.to_csv(HERE/'datos_heldout_original.csv',index=False)
    rngnoise=np.random.default_rng(SEED_G_NOISE)
    noise=rngnoise.normal(0,.8,size=(len(base),len(SENSORS),3))
    cl=np.random.default_rng(SEED_CLASS).choice(['C','D','E'],size=len(base))
    tests={'original_nuevo':base,
           'gauss_urbana_D':ood_data(base,np.full(len(base),'D'),fac,noise),
           'gauss_urbana_CDE':ood_data(base,cl,fac,noise),
           'gauss_rural_D_no_vista':from_signal(base,gaussian_rural_signal(base,fac),noise,'rural_D'),
           'viento_variable_25grados':variable_wind_test(base)}
    biasdf,bias=sensor_bias_test(base)
    tests['sesgos_sensores_fijos']=biasdf
    (HERE/'sesgos_por_sensor.json').write_text(json.dumps(bias,indent=2,ensure_ascii=False))
    results=[];predictions=[]
    for case,frame in tests.items():
        truth=frame[['source_x_m','source_y_m']].to_numpy(dtype=float)
        xx=frame[FEATURES].to_numpy(dtype=np.float32)
        pred_old=model_old.predict(xx)
        pred_new=model_new.predict(xx)
        old=np.linalg.norm(pred_old-truth,axis=1)
        new=np.linalg.norm(pred_new-truth,axis=1)
        report={'test_regime':case,'n':len(frame),
            'antiguo':metrics(old),'multifamilia':metrics(new),
            'mejora_media_antiguo_menos_nuevo':float(old.mean()-new.mean()),
            'ic95_mejora_media_bootstrap_pareado':conf_paired(old,new),
            'fraccion_mejorado_por_nuevo_pct':float(100*np.mean(new<old))}
        results.append(report)
        pred=pd.DataFrame({
            'scenario_id':frame.scenario_id,'test_regime':case,
            'true_x_m':frame.source_x_m,'true_y_m':frame.source_y_m,
            'wind_speed_m_s':frame.wind_speed_m_s,'wind_direction_deg_reportada':frame.wind_direction_deg,
            'intensidad_simulada_excluida_del_modelo':frame.source_intensity,
            'error_extra_trees_original_m':old,'error_extra_trees_multifamilia_m':new,
            'old_pred_x':pred_old[:,0],'old_pred_y':pred_old[:,1],
            'new_pred_x':pred_new[:,0],'new_pred_y':pred_new[:,1]
        })
        predictions.append(pred)
        print(case,'old',round(old.mean(),2),'mixed',round(new.mean(),2),
              'within500 old/new',round(np.mean(old<=500)*100,1),round(np.mean(new<=500)*100,1),flush=True)
    pred_all=pd.concat(predictions,ignore_index=True)
    pred_all.to_csv(HERE/'predicciones_9000_escenarios_evaluados.csv',index=False)
    summary=pd.DataFrame([{'Condicion':x['test_regime'],'n':x['n'],
        'Error_antiguo_m':x['antiguo']['mean_distance_m'],
        'Error_multifamilia_m':x['multifamilia']['mean_distance_m'],
        'P90_antiguo_m':x['antiguo']['p90_distance_m'],
        'P90_multifamilia_m':x['multifamilia']['p90_distance_m'],
        'Dentro_500_antiguo_pct':x['antiguo']['within_500m_pct'],
        'Dentro_500_multifamilia_pct':x['multifamilia']['within_500m_pct'],
        'Mejora_media_m':x['mejora_media_antiguo_menos_nuevo'],
        'IC95_mejora_inf':x['ic95_mejora_media_bootstrap_pareado'][0],
        'IC95_mejora_sup':x['ic95_mejora_media_bootstrap_pareado'][1]} for x in results])
    summary.to_csv(HERE/'resumen_comparativo.csv',index=False)
    report={'design':{'title':'Extra Trees original vs entrenamiento ampliado y pruebas OOD',
       'source':'Código transcrito del anexo de tesis y dataset original reconstruido, NO los artefactos originales',
       'independent_test':'Escenarios externos generados con seed nueva, no seleccionados tras ver resultados',
       'training_scenarios_unique':len(train),'training_samples_mixed':34000,
       'training_families':['funcion_original','gauss_urbana_C','gauss_urbana_D','gauss_urbana_E'],
       'strict_heldout_mechanisms':['gauss_rural_D (mismo tipo gaussiano, parametrización nunca vista)',
          'viento variable +/-25 grados por ciclo', 'sesgo de calibracion fijo por sensor'],
       'q_scale_from_train_only':fac,'source_height_m_gaussian':20,'sensor_height_m_gaussian':2,
       'additive_sensor_bias_sd':2.0,'gain_sensor_sd':.07,
       'seeds':{'training':SEED,'augmentation':SEED_AUG,'new_test':SEED_NEW,
          'gauss_noise':SEED_G_NOISE,'bias':SEED_BIAS,'bootstrap':SEED_BOOT},
       'features':FEATURES,'target':['source_x_m','source_y_m'],'sklearn_version':skl_version,
       'no_test_leakage':'Cada escenario nuevo es externo; la escala gaussiana proviene sólo de entrenamiento'},
       'original_reference_mean_m':float(old_err.mean()),
       'results':results,'elapsed_seconds':round(time.perf_counter()-start,2)}
    (HERE/'informe_experimento.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print('TERMINADO tiempo',round(time.perf_counter()-start,2),'s',flush=True)

if __name__=='__main__':main()
