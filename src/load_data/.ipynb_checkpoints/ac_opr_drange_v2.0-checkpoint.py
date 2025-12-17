import dlp
import pandas as pd
import numpy as np
from pandas.tseries.offsets import BDay
from datetime import datetime
from tqdm import tqdm

## 환경변수 추가
import sys
sys.path.append('./src/common')

import DBHelper_AC as dbh
import ac_preprocess_util as prep


today = datetime.now().strftime("%Y-%m-%d")
today = sys.argv[1]

target_db = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)

# target_db = 1
DCMB_PRED_RSLT = dbh.select_data('DCMB_PRED_RSLT', dest=target_db)
PERFORMANCE_TABLE = dbh.select_data('PERFORMANCE_TABLE', dest=target_db)
RANGE_PRED_RSLT = dbh.select_data('RANGE_PRED_RSLT', dest=target_db)


PERFORMANCE_TABLE_CMB = PERFORMANCE_TABLE[(PERFORMANCE_TABLE.MODEL_NAME=='DCMB')&(PERFORMANCE_TABLE.PRED_TARGET_POINT=='M+1')]

PERFORMANCE_TABLE_CMB = PERFORMANCE_TABLE_CMB.sort_values(['UPDATE_DATE', 'PRED_TARGET_POINT', 'PRED_DATE', 'TARGET_DATE_FROM']).drop_duplicates(['PRED_TARGET_POINT', 'PRED_DATE', 'TARGET_DATE_FROM'], keep='last')

empty_dates = list(map(lambda x: str(x)[:10], pd.date_range(start=sorted(PERFORMANCE_TABLE_CMB.TARGET_DATE_TO.unique())[0],
                                  end=sorted(PERFORMANCE_TABLE_CMB.TARGET_DATE_TO.unique())[-1],
                                  freq='b')))+[today]

target = dbh.select_data('TARGET', dest=1).set_index('DATE').USDKRW

if len(RANGE_PRED_RSLT) != 0:
    empty_dates = sorted(set(empty_dates).difference(RANGE_PRED_RSLT.PRED_DATE.unique()))

df_tmp_tmp = pd.DataFrame()

if len(empty_dates) != 0:
    for date in tqdm(empty_dates):
        date_20_before = str(pd.date_range(end=date, periods=21, freq='b')[0])[:10]
        target_ = target.loc[date]
        
        mape = PERFORMANCE_TABLE_CMB[PERFORMANCE_TABLE_CMB.TARGET_DATE_FROM==date_20_before].MAPE.values[0]
        gap = target_ * mape / 100
        df_tmp = DCMB_PRED_RSLT[(DCMB_PRED_RSLT.PRED_DATE==date)&((DCMB_PRED_RSLT.CORRECT_YN==1))]

        df_tmp['MODEL_ID'] = 'RANGE{}'.format(datetime.now().strftime("%Y-%m-%d"))
        df_tmp['PRED_RANGE_UPPER'] = df_tmp.PRED_VAL + gap
        df_tmp['PRED_RANGE_LOWER'] = df_tmp.PRED_VAL - gap
        df_tmp["CORRECT_YN"] = 0

        df_tmp.drop(columns=['PRED_RSLT_ID', 'UPDATE_DATE', 'PRED_VAL'], inplace=True)

        df_tmp_tmp = df_tmp_tmp.append(df_tmp)

    if len(df_tmp_tmp) != 0:
        df_tmp_tmp = df_tmp_tmp[['MODEL_ID', 'PRED_TARGET_POINT', 'PRED_DATE', 'PRED_TARGET_DATE',
                                 'PRED_RANGE_UPPER', 'PRED_RANGE_LOWER', 'CORRECT_YN']]

        dbh.save_data(df_tmp_tmp, "RANGE_PRED_RSLT", dest=target_db)
else:
    dlp.logger.info('RANGE is already fully')
