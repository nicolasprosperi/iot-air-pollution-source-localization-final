#!/usr/bin/env python3
"""Calcula predicciones de un único modelo para la confirmación externa."""
import sys,argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from experimento_robustez import (SENSOR_N,COUNT,TEST_NOISE_SEED,TEST_WIND_SEED,
 TEST_BIAS_SEED,FEATURES,gaussian_signal,gaussian_rural_signal,ood_data,
 from_signal,variable_wind_df,bias_df)
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'from_appendix'))

def make_tests():
    train=pd.read_csv(HERE/'dataset_reconstruido.csv')
    train=train[train.split.isin(['train','validation'])]
    cols=[c for c in train.columns if c.startswith('pm25_')]
    b=8+.03*np.maximum(train.humidity_pct.to_numpy()-50,0)
    ratio=float(np.median((train[cols].to_numpy()-b[:,None]).max(axis=1))/np.median(gaussian_signal(train,'D',1).max(axis=1)))
    test=pd.read_csv(HERE/'datos_nueva_confirmacion.csv')
    assert len(test)==COUNT
    from experimento_robustez import SENSORS
    nn=np.random.default_rng(TEST_NOISE_SEED).normal(0,.8,size=(len(test),SENSOR_N,3))
    classes=np.random.default_rng(TEST_NOISE_SEED+1).choice(['C','D','E'],size=len(test))
    return {'original_interno':test,
        'gauss_urbana_CDE_entrenada':ood_data(test,classes,ratio,nn),
        'gauss_rural_D_parametros_nuevos':from_signal(test,gaussian_rural_signal(test,ratio),nn,'rural_D'),
        'viento_variable_25grados_entrenado':variable_wind_df(test,TEST_WIND_SEED,25,25),
        'viento_variable_40grados_no_visto':variable_wind_df(test,TEST_WIND_SEED+1,40,40),
        'sesgos_sensores_fijos_2_7':bias_df(test,TEST_BIAS_SEED,2,.07,False),
        'sesgos_sensores_fijos_3_10_no_visto':bias_df(test,TEST_BIAS_SEED+1,3,.10,False)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=['original','gaussianas','robusto'],required=True)
    arg=p.parse_args()
    names={
        'original':HERE/'extra_trees_original_reentrenado.joblib',
        'gaussianas':HERE/'extra_trees_multifamilia.joblib',
        'robusto':HERE/'extra_trees_robusto.joblib'}
    model=joblib.load(names[arg.model])
    print('Modelo cargado',arg.model,flush=True)
    groups=make_tests()
    results=[]
    for name,df in groups.items():
        X=df[FEATURES].to_numpy(dtype=np.float32)
        preds=model.predict(X)
        truth=df[['source_x_m','source_y_m']].to_numpy()
        errors=np.linalg.norm(preds-truth,axis=1)
        result=pd.DataFrame({'scenario_id':df.scenario_id,'regimen':name,
             'true_x_m':df.source_x_m,'true_y_m':df.source_y_m,
             'wind_speed':df.wind_speed_m_s,'intensity':df.source_intensity,
             f'error_{arg.model}_m':errors,
             f'pred_{arg.model}_x_m':preds[:,0],f'pred_{arg.model}_y_m':preds[:,1]})
        results.append(result)
        print(name,round(errors.mean(),2),'m',flush=True)
    pd.concat(results,ignore_index=True).to_csv(HERE/f'prediccion_{arg.model}_confirmacion.csv',index=False)
    print('GUARDADO',arg.model,flush=True)

if __name__=='__main__':main()
