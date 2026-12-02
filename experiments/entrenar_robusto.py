#!/usr/bin/env python3
"""Entrena Extra Trees robusto con 34.000 filas; genera test confirmatorio nuevo.
Para evaluar los tres modelos sin sobrepasar RAM, ejecutar después
`evaluar_robustez_por_modelo.py` para cada modelo por separado.
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesRegressor
from experimento_robustez import (
    HERE, TRAIN_SCALE_SEED,TRAIN_SEED,TEST_SEED,
    SENSORS,FEATURES,PM_COLS,SENSOR_N,SEED,N_TREES,
    gaussian_signal,ood_data,variable_wind_df,bias_df,independent_heldout)

def main():
    t=time.perf_counter()
    df=pd.read_csv(HERE/'dataset_reconstruido.csv')
    tr=df[df.split.isin(['train','validation'])].reset_index(drop=True)
    assert len(tr)==8500
    bg=8+.03*np.maximum(tr.humidity_pct.to_numpy()-50,0)
    fac=float(np.median((tr[PM_COLS].to_numpy()-bg[:,None]).max(axis=1)) /
              np.median(gaussian_signal(tr,'D',1.0).max(axis=1)))
    classes=np.random.default_rng(TRAIN_SEED).choice(['C','D','E'],size=len(tr))
    noise=np.random.default_rng(TRAIN_SCALE_SEED).normal(0,.8,size=(len(tr),SENSOR_N,3))
    train_gauss=ood_data(tr,classes,fac,noise)
    train_wind=variable_wind_df(tr,TRAIN_SEED+1,10,30)
    train_bias=bias_df(tr,TRAIN_SEED+2,2,.07,True)
    X=np.vstack([a[FEATURES].to_numpy(dtype=np.float32) for a in [tr,train_gauss,train_wind,train_bias]])
    y=np.tile(tr[['source_x_m','source_y_m']].to_numpy(dtype=np.float32),(4,1))
    ix=np.random.default_rng(TRAIN_SEED+3).permutation(len(X))
    X=X[ix]; y=y[ix]
    assert X.shape==(34000,53)
    model=ExtraTreesRegressor(n_estimators=N_TREES,min_samples_leaf=2,max_features=1.0,random_state=SEED,n_jobs=4)
    model.fit(X,y)
    joblib.dump(model,HERE/'extra_trees_robusto.joblib',compress=3)
    print('Entrenado',len(X),'registros; tiempo',round(time.perf_counter()-t,1),'s',flush=True)
    test=independent_heldout(seed=TEST_SEED)
    test.to_csv(HERE/'datos_nueva_confirmacion.csv',index=False)
    print('Test confirmatorio creado',len(test),'escenarios, no utilizado en entrenamiento')
if __name__=='__main__': main()
