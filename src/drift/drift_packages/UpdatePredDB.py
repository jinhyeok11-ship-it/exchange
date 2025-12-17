# -*- coding: utf-8 -*-
import sys
sys.path.insert(0,'./src/common')
sys.path.insert(0,'./src/drift/drift_packages')


import pandas as pd
import dlp
from datetime import datetime
import os

import DBHelper_AC as dbh

'''
DLN,DPRO,DENS,DCMB에서 예측 결과를 종합해 DRIFT_PRED_APPLY에 저장하는 코드 (대시보드용)
'''


target_db = 1 #운영계
save_target_db = 1 #운영계
fs_dt = str(datetime.now().date()) # 모델 실행일자    


df_meta = dbh.select_data('VAR_META', target_db)
dln = dbh.select_data('DLN_PRED_RSLT', target_db) 
pro = dbh.select_data('DPRO_PRED_RSLT', target_db)
ens = dbh.select_data('DENS_PRED_RSLT', target_db)
cmb = dbh.select_data('DCMB_PRED_RSLT', target_db) 
pred_old = dbh.select_data('DRIFT_PRED_APPLY',target_db)


# Import Prediction Data
dln['MODEL_NM'] = 'DLN' + ' ' + dln['PRED_TARGET_POINT']
pro['MODEL_NM'] = 'PRO' + ' ' + pro['PRED_TARGET_POINT']
ens['MODEL_NM'] = 'DENS' + ' ' + ens['PRED_TARGET_POINT']
cmb['MODEL_NM'] = 'DCMB' + ' ' + cmb['PRED_TARGET_POINT']

df_dln = dln[(dln.CORRECT_YN==0)].drop_duplicates(['PRED_DATE', 'MODEL_NM', 'PRED_TARGET_POINT', 'PRED_TARGET_DATE'], keep='last')[['MODEL_NM', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL']]
df_pro = pro[(pro.CORRECT_YN==0)].drop_duplicates(['PRED_DATE', 'MODEL_NM', 'PRED_TARGET_POINT', 'PRED_TARGET_DATE'], keep='last')[['MODEL_NM', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL']]
df_ens = ens[(ens.CORRECT_YN==1)].drop_duplicates(['PRED_DATE', 'MODEL_NM', 'PRED_TARGET_POINT', 'PRED_TARGET_DATE'], keep='last')[['MODEL_NM', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL']]
df_cmb = cmb[(cmb.CORRECT_YN==1)].drop_duplicates(['PRED_DATE', 'MODEL_NM', 'PRED_TARGET_POINT', 'PRED_TARGET_DATE'], keep='last')[['MODEL_NM', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL']]

df_cmb_M1=df_cmb[df_cmb.MODEL_NM=="DCMB M+1"]
df_cmb_M4=df_cmb.copy()
df_cmb_M4.MODEL_NM="DCMB M+4"

pred_df = pd.concat([df_dln, df_pro,df_ens, df_cmb_M1,df_cmb_M4]).sort_values(['MODEL_NM', 'PRED_DATE', 'PRED_TARGET_DATE']).reset_index(drop=True)
pred_df.rename(columns = {'PRED_DATE' : 'DATE'}, inplace = True)
pred_df=pred_df[['DATE','MODEL_NM','PRED_TARGET_DATE','PRED_VAL']]


#예측값 저장
if len(pred_old)==0:
    addition_pred=pred_df[pred_df.DATE>="2020-07-01"]
else:
    addition_pred=pred_df[pred_df.DATE>pred_old.DATE.max()]

if len(addition_pred)!=0:
    dbh.save_data(addition_pred,'DRIFT_PRED_APPLY' , 1)

print('PRED DB updated!')