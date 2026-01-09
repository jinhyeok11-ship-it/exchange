# -*- coding: utf-8 -*-

# !pip install pymssql
import subprocess
def install(name):
    subprocess.call(['pip', 'install', name])
install('pymssql')

import numpy as np
import pandas as pd
import dlp
import sys
from glob import glob
from datetime import datetime
from functools import reduce
from pandas.tseries.offsets import BDay

from crack_packages import DBOpenCrack, DBHelper
dbo = DBOpenCrack.DBOpenCrack(True,'RECENT')
dbh = DBHelper.DBHelper()

# from crack_packages import mssqlDML as ms # 2024-0902 : mssql 불필요 사항 주석
from crack_packages import snowflakeDML as sf # 2023-08-28 : SnowFlake 관련 코드 추가 by 이상민

target_db = 1

def real_value_converter(df, target_type, pred_date, shift_len):
    temp = df[df.DATE <= pred_date].copy()
    temp['HALF_M'] = [i[:-3]+'_1H' if int(i[-2:]) <= 15 else i[:-3]+'_2H' for i in temp.DATE]
    temp.DATE = pred_date
    temp = temp.groupby(['DATE', 'HALF_M'], as_index=False)[f'{target_type}_VAL'].mean()
    temp[f'{target_type}_CHGRAT'] = (temp[f'{target_type}_VAL'] - temp[f'{target_type}_VAL'].shift(shift_len)) / abs(temp[f'{target_type}_VAL'].shift(shift_len))
    return temp

today = datetime.today().strftime("%Y-%m-%d")
# today = '2023-09-00'
today_ = datetime.today().strftime('%Y-%m-%d %H:%M:%S')

if not bool(len(pd.bdate_range(today, today))):
    print('Today is not a Bussiness day')
    sys.exit(0)

'''AI LinkOn 운영계 DB 적재'''


'''실행일에 crack_db에 업데이트 된 (과거 포함) 개별인자영향도, 반월 앙상블 예측값 운영계 DB로 적재'''

rank = dbo.select_from_crack_index_influence_rank()
pie = dbo.select_from_crack_index_influence_pie()
pred_ens_half_m = dbo.select_from_crack_pred_ens_half_m()

rank_update = rank[rank.UPDATE_DATE >= today]
pie_update = pie[pie.UPDATE_DATE >= today]
pred_ens_half_m_update = pred_ens_half_m[pred_ens_half_m.UPDATE_DATE >= today]

# ms.save_data(rank_update,'tb_crack_index_influence_rank', target_db, 20)
# ms.save_data(pie_update,'tb_crack_index_influence_pie', target_db, 20)
# ms.save_data(pred_ens_half_m_update,'tb_crack_pred_ens_half_m', target_db, 20)

# 2023-08-28 : SnowFlake 관련 코드 추가 by 이상민
sf.save_data(rank_update,'tb_crack_index_influence_rank', target_db, 50)
sf.save_data(pie_update,'tb_crack_index_influence_pie', target_db, 50)
sf.save_data(pred_ens_half_m_update,'tb_crack_pred_ens_half_m', target_db, 50)

'''실행일에 crack_db에 업데이트 된 (과거 포함) 과거 반월 실제값 운영계 DB로 적재'''
mopj = dbh.select_from_target()
crack = dbo.select_from_target_crack()
brent = dbo.select_from_target_brent()

real_brent = brent[['DATE', 'BRENT_VAL']].copy()
real_mopj = mopj[['DATE', 'MOPJ']].rename(columns={'MOPJ':'MOPJ_VAL'}).copy()
real_crack = crack[['DATE', 'CRACK_VAL']].copy()

shift_len = 1

result_brent = real_value_converter(real_brent,'BRENT',today,1)
result_mopj = real_value_converter(real_mopj,'MOPJ',today,1)
result_crack = real_value_converter(real_crack,'CRACK',today,1)

past_trend = reduce(lambda left, right: pd.merge(left, right, on=['DATE', 'HALF_M'], how='outer'), [result_brent, result_mopj, result_crack])
past_trend['UPDATE_DATE'] = today_
past_trend.drop_duplicates('HALF_M', keep='last', inplace=True, ignore_index=True)
past_trend_update = past_trend[-13:].drop(['CRACK_CHGRAT'],axis=1)

# 2023-08-28 : SnowFlake 관련 코드 추가 by 이상민
# ms.save_data(past_trend_update, 'tb_past_trend', target_db, 20)
sf.save_data(past_trend_update, 'tb_past_trend', target_db, 50) 

'''실행일에 crack_db에 업데이트 된 (과거 포함) 크랙 실적값 운영계 DB로 적재'''
'''실행일에 crack_db에 업데이트 된 크랙 예측값 (상/하한 신뢰구간 포함) 운영계 DB로 적재'''
'''실행일에 crack_db에 업데이트 된 크랙 반월 예측값 (20,40,60일 포함) 운영계 DB로 적재'''
crack_real_val = dbo.select_from_crack_real_val()
crack_pred_val = dbo.select_from_crack_pred_val()
crack_trend_ens_detail = dbo.select_from_crack_trend_ens_detail()

crack_real_val_update = crack_real_val[crack_real_val.UPDATE_DATE >= today]
crack_pred_val_update = crack_pred_val[crack_pred_val.UPDATE_DATE >= today]
crack_trend_ens_detail_update = crack_trend_ens_detail[crack_trend_ens_detail.UPDATE_DATE >= today]

# ms.save_data(crack_real_val_update, 'tb_crack_real_val', target_db, 20)
# ms.save_data(crack_pred_val_update, 'tb_crack_pred_val', target_db, 20)
# ms.save_data(crack_trend_ens_detail_update, 'tb_crack_trend_ens_detail', target_db, 20)

# 2023-08-28 : SnowFlake 관련 코드 추가 by 이상민
sf.save_data(crack_real_val_update, 'tb_crack_real_val', target_db, 50)
sf.save_data(crack_pred_val_update, 'tb_crack_pred_val', target_db, 50)
sf.save_data(crack_trend_ens_detail_update, 'tb_crack_trend_ens_detail', target_db, 50)

crack_pred_accr = dbo.select_from_crack_pred_accr()
brent_pred_half_m = dbo.select_from_brent_pred_half_m()
mopj_pred_half_m = dbo.select_from_mopj_pred_half_m()

crack_pred_accr_update = crack_pred_accr[crack_pred_accr.UPDATE_DATE >= today]
brent_pred_half_m_update = brent_pred_half_m[brent_pred_half_m.UPDATE_DATE >= today]
mopj_pred_half_m_update = mopj_pred_half_m[mopj_pred_half_m.UPDATE_DATE >= today]

# ms.save_data(crack_pred_accr_update, 'tb_crack_pred_accr', target_db, 20)
# ms.save_data(brent_pred_half_m_update, 'tb_brent_pred_half_m', target_db, 20)
# ms.save_data(mopj_pred_half_m_update, 'tb_mopj_pred_half_m', target_db, 20)

# 2023-08-28 : SnowFlake 관련 코드 추가 by 이상민
sf.save_data(crack_pred_accr_update, 'tb_crack_pred_accr', target_db, 50)
sf.save_data(brent_pred_half_m_update, 'tb_brent_pred_half_m', target_db, 50)
sf.save_data(mopj_pred_half_m_update, 'tb_mopj_pred_half_m', target_db, 50)

'''실행일에 crack_db에 업데이트 된 크랙 실제 signal값 운영계 DB로 적재'''

real_crack_signal = dbo.select_from_real_crack_signal()
real_crack_signal_update = real_crack_signal[real_crack_signal.UPDATE_DATE >= today]

# 2023-08-28 : SnowFlake 관련 코드 추가 by 이상민
# ms.save_data(real_crack_signal_update, 'tb_real_crack_signal', target_db, 20)
sf.save_data(real_crack_signal_update, 'tb_real_crack_signal', target_db, 50)

'''실행일에 crack_db에 업데이트 된 크랙 OB 데이터 운영계 DB로 적재'''

real_crack_europe = dbo.select_from_real_crack_europe()
real_crack_asia = dbo.select_from_real_crack_asia()

real_crack_europe_update = real_crack_europe[real_crack_europe.UPDATE_DATE >= today]
real_crack_asia_update = real_crack_asia[real_crack_asia.UPDATE_DATE >= today]

# ms.save_data(real_crack_europe_update, 'tb_real_crack_europe', target_db, 20)
# ms.save_data(real_crack_asia_update, 'tb_real_crack_asia', target_db, 20)

# 2023-08-28 : SnowFlake 관련 코드 추가 by 이상민
sf.save_data(real_crack_europe_update, 'tb_real_crack_europe', target_db, 50)
sf.save_data(real_crack_asia_update, 'tb_real_crack_asia', target_db, 50)