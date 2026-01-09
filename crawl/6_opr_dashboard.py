# -*- coding: utf-8 -*-

import subprocess
def install(name):
    subprocess.call(['pip', 'install', name])
install('openpyxl')

from pandas.tseries.offsets import BDay
from crack_packages import DBOpenCrack
from crack_packages.dashboard_function import *
from datetime import datetime
from functools import reduce
from dateutil.relativedelta import relativedelta
from glob import glob
import dlp
import pandas as pd
dbo = DBOpenCrack.DBOpenCrack(True, 'RECENT')

today = datetime.today().strftime('%F')
today_ = datetime.today().strftime('%Y-%m-%d %H:%M:%S')

print(today_)

mopj = df_target_mopj()
crack = dbo.select_from_target_crack()
brent = dbo.select_from_target_brent()

print(crack.shape, brent.shape)


######################################################################################################################
# DASHBOARD - 1,2번 데이터 - 적재
print('######################################DASHBOARD - 1,2 UPDATE')
past_crack = table_crack_daily(df_target=crack, start_date=(pd.to_datetime(today) - BDay(21)).strftime('%F'), end_date=today)
past_crack.drop('CRACK_VAL', axis=1, inplace=True, errors='ignore')
past_crack = past_crack.iloc[1:,:]
if len(past_crack) != 0:
    dbo.update_crack_real_val(past_crack, DATE_START=past_crack.DATE.min(), DATE_END=past_crack.DATE.max())

######################################################################################################################
# DASHBOARD - 3,4,5,6번 데이터 - 적재
print('######################################DASHBOARD - 3,4,5,6 UPDATE')
df_merge = pd.DataFrame()
df_model_accr = pd.DataFrame()
df_crack_trend_detail = pd.DataFrame()
df_model_brent_accr = pd.DataFrame()

for date in pd.date_range(start=(pd.to_datetime(today) - BDay(20)).strftime('%F'), end=today,freq='b').strftime('%F'):

    # BRENT 모델 정확도 산출
    model_brent_accr = brent_accr(pred_date=date)
    df_model_brent_accr = pd.concat([df_model_brent_accr, model_brent_accr], axis=0, ignore_index=True)

    # INF, DAR, ENS 모델 정확도 산출
    model_table = ensemble_table(pred_date=date)
    model_accr = cal_accr(pred_date=date, df=model_table, mdl_type='ADJ')

    crack_trend = Crack_Trend(pred_date=date).reset_index()
    crack_trend['MDL_NM'] = 'ENS'
    crack_trend.rename(columns={'bottom': 'MDL_ADJ_VAL_BOT', 'top': 'MDL_ADJ_VAL_TOP'}, inplace=True)

    merge = pd.merge(model_table, crack_trend.drop('ENS_ADJ_VAL', axis=1), on=['PRED_DATE' ,'MDL_NM', 'TARGET_HALF_M'], how='left')
    merge = merge[['PRED_DATE', 'MDL_NM', 'TARGET_HALF_M', 'MDL_ADJ_VAL', 'MDL_ADJ_CHGVAL', 'MDL_ADJ_CHGRAT', 'MDL_ADJ_VAL_BOT', 'MDL_ADJ_VAL_TOP', 'UPDATE_DATE']]
    
    df_merge = pd.concat([df_merge, merge], axis=0, ignore_index=True)
    df_model_accr = pd.concat([df_model_accr, model_accr], axis=0, ignore_index=True)
    
    crack_trend_detail = Crack_Trend_Detail(pred_date=date).reset_index()
    crack_trend_detail['DATE'] = date
    crack_trend_detail = crack_trend_detail[['DATE', 'PRED_DATE', 'TARGET_HALF_M', 'ENS_ADJ_VAL', 'RANGE', 'UPDATE_DATE']]
    df_crack_trend_detail = pd.concat([df_crack_trend_detail, crack_trend_detail], axis=0, ignore_index=True)

    del date, model_table, model_accr, crack_trend, merge

# 3,4번 데이터 적재
if len(df_merge) != 0:
    df_merge.drop('MDL_ADJ_VAL', axis=1, inplace=True, errors='ignore')
    dbo.update_crack_pred_val(df_merge, DATE_START=df_merge.PRED_DATE.min(), DATE_END=df_merge.PRED_DATE.max())

# 5번 데이터 적재
if len(df_crack_trend_detail) != 0:
    dbo.update_crack_trend_ens_detail(df_crack_trend_detail, DATE_START=df_crack_trend_detail.DATE.min(), DATE_END=df_crack_trend_detail.DATE.max())


# 6번 데이터 적재
# stacking 하기 위해 groupby 실행
# > mean 값으로 변경 안 됨
try:
    df_model_accr_g = df_model_accr.groupby(['DATE', 'MDL_NM', 'TARGET_HALF_M_FROM', 'TARGET_HALF_M_TO', 'UPDATE_DATE']).agg(
        {'ACCR': 'mean', 'BOUND': 'mean', 'DIREC': 'mean', 'TREND': 'mean'}).stack().reset_index(name='VALUE')
    df_model_accr_g = df_model_accr_g[['DATE', 'MDL_NM', 'level_5', 'TARGET_HALF_M_FROM', 'TARGET_HALF_M_TO', 'VALUE', 'UPDATE_DATE']].rename(columns={'level_5': 'ACCR_TYPE'})
    df_model_accr_g = pd.concat([df_model_accr_g, df_model_brent_accr], axis=0, ignore_index=True)
    
    if len(df_model_accr_g) != 0:
        # df_model_accr_g#.to_csv('TB_CRACK_PRED_ACCR.csv', index=False, encoding='utf-8-sig')
        dbo.update_crack_pred_accr(df_model_accr_g, DATE_START=df_model_accr_g.DATE.min(), DATE_END=df_model_accr_g.DATE.max())
except:
    pass
######################################################################################################################
# DASHBOARD - 7,8번 데이터 - 적재 (2번 - crack 과거 실제값 포함)
print('######################################DASHBOARD - 7 UPDATE')
'''
 shift_len = 과거 n 반월물 대비 변화율 
'''
shift_len = 1

# RAW DATA 불러오기
# mopj = df_target_mopj()
# crack = dbo.select_from_target_crack()
# brent = dbo.select_from_target_brent()

# > BRENT / MOPJ / CRACK 과거 반월 실제값
real_brent = brent.copy()
# real_brent = real_brent[['DATE', 'BRENT_VAL']].copy()

real_mopj = mopj[['DATE', 'MOPJ']].copy()

real_crack = crack[['DATE', 'CRACK_VAL']].copy()

# > DATE 전일까지의 반월물 평균값 산출 후
# > 전 20개 반월물 실제값 산출
result_crack = pd.DataFrame(columns=['DATE', 'HALF_M', 'CRACK_VAL'])
result_brent = pd.DataFrame(columns=['DATE', 'HALF_M', 'BRENT_VAL'])
result_mopj = pd.DataFrame(columns=['DATE', 'HALF_M', 'MOPJ_VAL'])

for date in pd.date_range(start=today, end=today, freq='b').strftime('%F'):
    # BRENT 과거 실제값 산출
    temp_brent = real_brent[real_brent.DATE <= date].copy()
    temp_brent['HALF_M'] = [i[:-3]+'_1H' if int(i[-2:]) <= 15 else i[:-3]+'_2H' for i in temp_brent.DATE]
    temp_brent.DATE = date
    temp_brent = temp_brent.groupby(['DATE', 'HALF_M'], as_index=False).BRENT_VAL.mean()
    temp_brent['BRENT_CHGRAT'] = (temp_brent['BRENT_VAL'] - temp_brent['BRENT_VAL'].shift(shift_len)) / abs(temp_brent['BRENT_VAL'].shift(shift_len))
    
    result_brent = pd.concat([result_brent, temp_brent], axis=0, ignore_index=True)
    
    # MOPJ 과거 실제값 산출
    temp_mopj = real_mopj[real_mopj.DATE <= date].copy()
    temp_mopj['HALF_M'] = [i[:-3]+'_1H' if int(i[-2:]) <= 15 else i[:-3]+'_2H' for i in temp_mopj.DATE]
    temp_mopj.DATE = date
    temp_mopj = temp_mopj.groupby(['DATE', 'HALF_M'], as_index=False).MOPJ.mean().rename(columns={'MOPJ': 'MOPJ_VAL'})
    temp_mopj['MOPJ_CHGRAT'] = (temp_mopj['MOPJ_VAL'] - temp_mopj['MOPJ_VAL'].shift(shift_len)) / abs(temp_mopj['MOPJ_VAL'].shift(shift_len))
    
    result_mopj = pd.concat([result_mopj, temp_mopj], axis=0, ignore_index=True)
    
    # CRACK 과거 실제값 산출
    temp_crack = real_crack[real_crack.DATE <= date].copy()
    temp_crack['HALF_M'] = [i[:-3]+'_1H' if int(i[-2:]) <= 15 else i[:-3]+'_2H' for i in temp_crack.DATE]
    temp_crack.DATE = date
    temp_crack = temp_crack.groupby(['DATE', 'HALF_M'], as_index=False).CRACK_VAL.mean()
    
    result_crack = pd.concat([result_crack, temp_crack], axis=0, ignore_index=True)
    
    del date, temp_brent, temp_mopj, temp_crack

real_merge = reduce(lambda left, right: pd.merge(left, right, on=['DATE', 'HALF_M'], how='outer'), [result_brent, result_mopj, result_crack])
real_merge['UPDATE_DATE'] = today_
real_merge.drop('DATE', axis=1, inplace=True, errors='ignore')
real_merge.drop_duplicates('HALF_M', keep='last', inplace=True, ignore_index=True)

# 7번 데이터 적재
if len(real_merge) != 0:
    data_insert = real_merge.iloc[[-1], :].copy()
    dbo.update_past_trend(data_insert, HALF_M_START=data_insert.HALF_M.unique()[0], HALF_M_END=data_insert.HALF_M.unique()[0])

# 8번 데이터 적재 (MOPJ)
mopj_pred_dir = calc_mopj_pred_half_m(start_date=today, end_date=today) # start_date='2022-11-08', end_date='2022-11-08'
if len(mopj_pred_dir) != 0:
    dbo.insert_into_mopj_pred_half_m(mopj_pred_dir)
######################################################################################################################
# DASHBOARD - 8번 데이터 - 적재(BRENT)


######################################################################################################################
# DASHBOARD - 9번 데이터 - 적재 (파이차트 - 1, 순위테이블 - 2)

# 전처리 모듈에서 직접 적재

######################################################################################################################
# DASHBOARD - 10번 데이터 - 적재
print('######################################DASHBOARD - 10 UPDATE')


# CRACK EUROPE 테이블에서 업로드 된 날짜 가져오기
crack_eu_dates = dbo.select_from_real_crack_europe().DATE.unique().tolist()

# CRACK_OB 폴더에서 파일 날짜 가져오기

path_ob_data = dlp.dataset_paths['BULKDATA'] + '/data/CRACK_OB/'
lst_ob_dt = sorted(glob(f'{path_ob_data}*'))
lst_ob_dt = [f.split('/v')[-1] for f in lst_ob_dt]

# >>> 비어있는 날짜 가져오기 <<<
# CRACK_OB 폴더에 있는 파일이 CRACK EUROPE/ASIA 테이블에 업로드가 안되었을 경우, Business Day 만 업로드 실행
lst_missing_dates = list(set(lst_ob_dt).difference(set(crack_eu_dates)))
lst_missing_dates = [d for d in lst_missing_dates if pd.to_datetime(d).strftime('%w') in [str(r) for r in range(1, 7)]]

for _ in lst_missing_dates:

    file_name = f'{path_ob_data}v{_}/UPDATE/UPDATE_Oil_Brokerage_COB_v{_}.csv'
    try:
        ob_euro, ob_asia = read_ob_data(_, file_name)

        print(f'\nShape of EUROPE CRACK: {len(ob_euro)}, ASIA CRACK: {len(ob_asia)}')
        if len(ob_euro) != 0:
            ob_euro.sort_values(by=['DATE', 'TARGET_M'], ignore_index=True, inplace=True)
            dbo.insert_into_real_crack_europe(ob_euro)
        if len(ob_asia) != 0:
            ob_asia.sort_values(by=['DATE', 'TARGET_M'], ignore_index=True, inplace=True)
            dbo.insert_into_real_crack_asia(ob_asia)
    except Exception as err:
        print(err)

######################################################################################################################
# 운영용 - 1번

# 1_crawler script 에서 적재

######################################################################################################################
# 운영용 - 2번

# INF, DAR 모델 진행 후 중간 OUTPUT 적재
######################################################################################################################
# 운영용 - 3번, (6번 -1)

# ENS 모델 진행 후 OUTPUT 적재
######################################################################################################################
# 운영용 - 4번

# BRENT 모델 진행 후 OUTPUT 적재

######################################################################################################################
# 운영용 데이터 - 4번

# ※ 변화율 기준점 정해지면 다시 적재

######################################################################################################################
# TB_REAL_CRACK_SIGNAL 테이블 업데이트

# ENS 모듈에서 직접 적재

######################################################################################################################
# # TB_REAL_CRACK_SIGNAL_W_DIREC 테이블 업데이트

# ENS 모듈에서 직접 적재
