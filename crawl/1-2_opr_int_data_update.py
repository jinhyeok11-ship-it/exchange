#!/usr/bin/env python
# coding: utf-8

'''
    해당 파일은 Crack 가격 예측을 목적으로 일별 수집 데이터를 반영하기 위한 코드
    수집 & 저장 및 원장 업데이트를 위해 작성된 CrackFunction.py 파일을 활용
    1. N-pop에서 RPA로 전송된 DMPT 파일 변환 및 가격예측_원장에 저장
    2. 현업 원장(DAILY, DMPT)의 당일 BULK 생성 (전일 BULK --> 금일 BULK 복사)
    3. 각 원장의 UPDATE 파일 존재 시, BULK와 merge 후 BULK 파일 업데이트
    4. target (crack, brent) 데이터 취합 후 DB insert (값 미존재 시 보간하여 저장, 추후 신규값 업로드 시 갱신)
    5. 원장 및 중요변수 별 수집현황 확인 및 저장 (CHECK 폴더)
'''

# #### 00. package 호출

from datetime import datetime
from glob import glob
import pandas as pd
import dlp
from crack_packages.CrackFunction import *
import os

lastest = sorted(glob(dlp.dataset_paths['BULKDATA']+'/data/COMMON/v*'))[-1]
today = lastest.split('/')[-1].replace('v','')
start = datetime.today()


def rpa_send_S3(
    file_prefix = "UPDATE_INV_", 
    s3_prefix = "design/dataiku/EXCHANGERATE_1ST_PREPROCESS_V30/RPA_DATA", #dataiku/{dataiku프로젝트Key}/RPA_DATA
    params = {
                'region': 'ap-northeast-2',                      #region     : AWS Resion 명 - 고정 : 서울 Resion (ap-northeast-2)
                'bucket': 's3-an2-coo-cds-dataiku-dev',  #bucket     : Query result 저장용 Bucket 명칭 - 운영 넘겼을 경우 prd로 변경해야됨.
                'path': 'design',                             #path       : Query result 저장용 폴더 명칭
                'aws_access_key_id' : 'AKIAXXEOM5EI7CTFJYQ5',
                'aws_secret_access_key' : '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'
            },
    search_path_prefix = "/datasets/DTS2022000255/data/COMMON/"
):
    import os
    import datetime
    import boto3
    
    
    # S3 클라이언트 생성
    s3 = boto3.client("s3",region_name=params["region"], aws_access_key_id=params["aws_access_key_id"],
                            aws_secret_access_key=params["aws_secret_access_key"])
    bucket_name = params['bucket']
    today = datetime.date.today()
    folder_name = 'v'+today.strftime("%Y-%m-%d")
    search_path = search_path_prefix + folder_name  # 폴더 탐색 경로 설정
    # 폴더 내 파일 검색
    print(f"Start RPA DATA SEND S3 : {file_prefix}*")
    for root, dirs, files in os.walk(search_path):
        for file in files:
            if file.startswith(file_prefix) and file.endswith(".csv"):
                file_path = os.path.join(root, file)
                #print(file_path)
                #print(file)
                #s3_key = os.path.join(s3_prefix, folder_name, file)
                s3_key = os.path.join(s3_prefix, file.replace(f"_{folder_name}",""))
                # S3에 파일 업로드
                s3.upload_file(file_path, bucket_name, s3_key)
                print(f"Uploaded {file_path} to s3://{bucket_name}/{s3_key}")
    pass


def DMPT_RPA_converter(data):
    col_list = ['Date', 'Naphtha_CFR JP', 'Naphtha_Domestic ', 'Naphtha_FOB SG',
       'Naphtha_FOB AG (Platts)', 'Naphtha_CIF NWE', 'C3 LPG_FOB Arab',
       'C4 LPG_FOB Arab', 'C3 LPG_CFR JP', 'C4 LPG_CFR JP',
       'Tanker_MR (SG-KR)', 'Tanker_MR (IN-KR)', 'Tanker_LR1 (AG-KR)',
       'Tanker_LR2 (AG-KR)', 'Crude_WTI ($/bbl)', 'Crude_Brent ($/bbl)',
       'Crude_Dubai ($/bbl)', 'Exchange_USD (KRW/USD)',
       'Naphtha_Premium (1.25M Spread)', 'Naphtha_Crack (MOPJ-Brent*7.5)',
       'Tanker_Freight (MOPJ-FOB AG)', 'Tanker_Freight (MOPJ-CIF NWE)',
       'Naphtha_Premium (KR Spot)', 'C3 LPG_FOB MB', 'C4 LPG_FOB MB',
       'Naphtha_FOB USGC', 'Naphtha_Premium (JP Spot)']
    RPA_DMPT = data.copy()
    RPA_DMPT['new_col'] = RPA_DMPT['FERT_NM'] + '_' + RPA_DMPT['UPRC_TP_NM']
    RPA_DMPT = RPA_DMPT.rename(columns={'CRTN_DT':'Date'})
    RPA_DMPT['Date'] = [str(x)[0:4]+'-'+str(x)[4:6]+'-'+str(x)[6:8] for x in RPA_DMPT.Date]
    RPA_DMPT = RPA_DMPT[['Date','new_col','TRST_UPRC']]
    
    converted_DMPT = RPA_DMPT.pivot_table(index='Date',values='TRST_UPRC',columns='new_col').reset_index()
    converted_DMPT.columns.name=None
    converted_DMPT.rename(columns={'Naphtha_Domestic':'Naphtha_Domestic '},inplace=True)
    converted_DMPT = converted_DMPT[col_list]
    return converted_DMPT


today__ = datetime.today().strftime('%F')

file_list = glob(dlp.dataset_paths['RPA']+'/data/*')
today_dmpt = [l for l in file_list if ('DMPT' in l) and (today__ in l)]

path = dlp.dataset_paths['BULKDATA'] + f'/data/CRACK/v{today}/UPDATE/'
file_name = f'UPDATE_RAW_INT_DMPT_v{today}.csv'

# #### 01. N-pop에서 수집된 DMPT 데이터 취합 후, 가격예측_원장으로 이동 & 저장

if len(today_dmpt) != 0:
    rpa_data = pd.read_csv(today_dmpt[0])
    converted_data = DMPT_RPA_converter(rpa_data)
    converted_data.to_csv(f'{path}{file_name}',index=False)
    print(f'가격예측_RPA 폴더 내 INT_RAW_DMPT_{today__} 파일 --> 가격예측_원장 UPDATE 폴더 내 INT_RAW_DMPT_{today__} 파일로 저장 완료')
else:
    print(f'RPA 폴더 내 {today__} 파일 미존재')

# Internal 데이터 원본과 구분하기 위해서 UPDATE_RAW_INT(원본 파일) / UPDATE_INT(크랙 사용 파일)
# #### 02. DMPT 파일 UPDATE 파일 갱선 (RAW-->UPDATE파일 변환, MOPJ 기준 컬럼명 변환 로직 포함)

dmpt_file_name = f'{dlp.dataset_paths["BULKDATA"]}/data/CRACK/v*/UPDATE/UPDATE_RAW_INT_DMPT_v*.csv'
dmpt_file_lst = glob(dmpt_file_name)
dmpt_min_date = (pd.to_datetime(today) - BDay(1)).strftime('%F')

dmpt_file_lst = sorted(list(filter(lambda x: x.split('_')[-1].split('.')[0].replace('v','') >= dmpt_min_date and x.split('_')[-1].split('.')[0].replace('v','') <= today, dmpt_file_lst)))
try:
    if len(dmpt_file_lst) > 0:
        df_int_dmpt_lst = []
        for dmpt_file in dmpt_file_lst:
            raw_dmpt, df_int_dmpt = convert_crack_to_mopj(file_name=dmpt_file, source='DMPT') # CRACK & MOPJ 간 변수명 변경
            df_int_dmpt_lst.append(df_int_dmpt)

        if len(df_int_dmpt_lst) > 1:
            BULK_UPDATE = pd.concat([df_int_dmpt_lst[0],df_int_dmpt_lst[1]],axis=0).drop_duplicates(subset=['Date'],keep='last')
            BULK_UPDATE.sort_values('Date', inplace=True)
        else:
            BULK_UPDATE = df_int_dmpt_lst[0]    

        BULK_UPDATE.to_csv(f'{dlp.dataset_paths["BULKDATA"]}/data/CRACK/v{today}/UPDATE/UPDATE_INT_DMPT_v{today}.csv', index=False, encoding='utf-8-sig')
        update_date = ', '.join(list(map(lambda x: x.split('_')[-1].replace('.csv',''), dmpt_file_lst)))
        print(f">> UPDATE_RAW_INT_DMPT {update_date} 업데이트 완료")
    else:
        print(">> UPDATE_RAW_INT_DMPT 업데이트 파일 없음")

except Exception as e:
    print(e) 
##### 03. DAILY 파일 UPDATE 파일 갱선 (RAW-->UPDATE파일 변환, MOPJ 기준 컬럼명 변환 로직 포함)

# CRACK_OB 대시보드용 파일 경로 변경으로 인해 기존 경로에 새롭게 저장
if os.path.exists(f'{dlp.dataset_paths["RPA"]}/data/UPDATE_Oil_Brokerage_COB_v{today}.csv'):
    crack_ob_name = f'{dlp.dataset_paths["RPA"]}/data/UPDATE_Oil_Brokerage_COB_v{today}.csv'
    crack_ob_file = pd.read_csv(crack_ob_name)
    crack_ob_dir = f'{dlp.dataset_paths["BULKDATA"]}/data/CRACK_OB/v{today}'
    if not os.path.exists(crack_ob_dir): # hardcoded path
        os.mkdir(crack_ob_dir)
        os.mkdir(f'{crack_ob_dir}/UPDATE')
    crack_ob_file.to_csv(f'{dlp.dataset_paths["BULKDATA"]}/data/CRACK_OB/v{today}/UPDATE/UPDATE_Oil_Brokerage_COB_v{today}.csv', index=False, encoding='utf-8-sig')

if os.path.exists(f'{dlp.dataset_paths["RPA"]}/data/UPDATE_RAW_INT_DAILY_v{today}.csv'):
    daily_rpa_name = f'{dlp.dataset_paths["RPA"]}/data/UPDATE_RAW_INT_DAILY_v{today}.csv'
    daily_rpa_file = pd.read_csv(daily_rpa_name)
    daily_rpa_file.to_csv(f'{dlp.dataset_paths["BULKDATA"]}/data/CRACK/v{today}/UPDATE/UPDATE_RAW_INT_DAILY_v{today}.csv', index=False, encoding='utf-8-sig')

daily_file_name = f'{dlp.dataset_paths["BULKDATA"]}/data/CRACK/v*/UPDATE/UPDATE_RAW_INT_DAILY_v*.csv'
daily_file_lst = glob(daily_file_name)
daily_min_date = (pd.to_datetime(today) - BDay(1)).strftime('%F')

daily_file_lst = sorted(list(filter(lambda x: x.split('_')[-1].split('.')[0].replace('v','') >= daily_min_date and x.split('_')[-1].split('.')[0].replace('v','') <= today, daily_file_lst)))

try:
    if len(daily_file_lst) > 0:
        df_int_daily_lst = []
        for daily_file in daily_file_lst:
            df_int_daily = pd.read_csv(daily_file)
            df_int_daily_lst.append(df_int_daily)

        if len(df_int_daily_lst) > 1:
            BULK_UPDATE = pd.concat([df_int_daily_lst[0],df_int_daily_lst[1]],axis=0).drop_duplicates(subset=['Date'],keep='last')
            BULK_UPDATE.sort_values('Date', inplace=True)

        else:
            BULK_UPDATE = df_int_daily_lst[0]    

        BULK_UPDATE.to_csv(f'{dlp.dataset_paths["BULKDATA"]}/data/CRACK/v{today}/UPDATE/UPDATE_INT_DAILY_v{today}.csv', index=False, encoding='utf-8-sig')
        update_date = ', '.join(list(map(lambda x: x.split('_')[-1].replace('.csv',''), daily_file_lst)))
        print(f">> UPDATE_RAW_INT_DAILY {update_date} 업데이트 완료")
    else:
        print(">> UPDATE_RAW_INT_DAILY 업데이트 파일 없음")

except Exception as e:
    print(e)
##### 04. BULK + UPDATE 수행 (PIRA, SHIP, DAILY)
raw_list = ['PIRA_M', 'SHIP_D'] 

for src in raw_list:
    if src.split('_')[0] in ['EIA','FRED','GDELT','INV','MV']:
        FOLDER = 'COMMON'
    else:
        FOLDER = 'CRACK'
    BULK = pd.read_csv(dlp.dataset_paths['BULKDATA']+f"/data/{FOLDER}/v{today}/BULK/BULK_{src}_v{today}.csv")
    BULK.drop([c for c in BULK.columns if 'Unnamed' in c], axis=1, inplace=True, errors='ignore')
    BULK.rename(columns={'DATE': 'Date'}, inplace=True)
    BULK = filter_meta(src1=src.split('_')[0], src2=src.split('_')[1], df=BULK)
    
    UPDATE_FILE_LST = glob(dlp.dataset_paths['BULKDATA']+f'/data/{FOLDER}/v{today}/UPDATE/UPDATE_{src}_v{today}.csv')
    
    if len(UPDATE_FILE_LST) != 0:
        UPDATE = pd.read_csv(UPDATE_FILE_LST[0])
        
        UPDATE.drop([c for c in UPDATE.columns if 'Unnamed' in c], axis=1, inplace=True, errors='ignore')
        UPDATE.rename(columns={'DATE': 'Date'}, inplace=True)
        
        UPDATE = UPDATE[['Date']+list(filter(lambda x: x in BULK.columns.to_list()[1:], UPDATE.columns.to_list()[1:]))]        
        
         # UPDATE 데이터 크롤링 정상 실행 여부 확인
        check_crawling_src(UPDATE,FOLDER,today,src,update=True)       
        
        UPDATE = filter_meta(src1=src.split('_')[0], src2=src.split('_')[1], df=UPDATE)

        BULK_UPDATE = bulk_update_merge(BULK, UPDATE, today)
        
        BULK_UPDATE.sort_values('Date', inplace=True)
        BULK_UPDATE.drop_duplicates('Date', keep = 'last')
        BULK_UPDATE.to_csv(dlp.dataset_paths['BULKDATA']+f'/data/{FOLDER}/v{today}/BULK/BULK_{src}_v{today}.csv', encoding='utf-8-sig', index=False)

        print(f'> BULK_{src} Data 업데이트 완료 ---------- {datetime.today().strftime("%Y-%m-%d %H:%M:%S")}')
    else:
        print(f'> BULK_{src} Data 업데이트 내역 없음 ----- {datetime.today().strftime("%Y-%m-%d %H:%M:%S")}')
        pass

'''
    수집 방식 변경 (RPA --> N-pop)에 따른 업데이트 로직 수정
    DMPT 파일은 M-2월의 1일부터 today까지 데이터를 수집
    이 때, 먼 과거의 값이 업데이트 되는 경우를 모두 원장에 반영해달라는 요청이 있었음.
    기존의 BULK_UPDATE_MERGE 함수는 업데이트 과정에 직전일 BULK의 valid_index가 반영되어 먼 과거의 업데이트 내역 반영이 불가능
    따라서, 아래와 같은 방식으로 신규 BULK 생성
    1. 컬럼 별로 BULK + UPDATE concat
    2. 빈값(NaN) 제외
    3. Date 기준 중복 제거 keep = last
    4. 결과 취합 (df)
'''


src = 'INT_DMPT'
FOLDER = 'CRACK'
BULK = pd.read_csv(dlp.dataset_paths['BULKDATA']+f"/data/{FOLDER}/v{today}/BULK/BULK_{src}_v{today}.csv")
BULK.drop([c for c in BULK.columns if 'Unnamed' in c], axis=1, inplace=True, errors='ignore')
BULK.rename(columns={'DATE': 'Date'}, inplace=True)
BULK = filter_meta(src1=src.split('_')[0], src2=src.split('_')[1], df=BULK)

UPDATE_FILE_LST = glob(dlp.dataset_paths['BULKDATA']+f'/data/{FOLDER}/v{today}/UPDATE/UPDATE_{src}_v{today}.csv')

if len(UPDATE_FILE_LST) != 0:
    UPDATE = pd.read_csv(UPDATE_FILE_LST[0])

    UPDATE.drop([c for c in UPDATE.columns if 'Unnamed' in c], axis=1, inplace=True, errors='ignore')
    UPDATE.rename(columns={'DATE': 'Date'}, inplace=True)

    UPDATE = UPDATE[['Date']+list(filter(lambda x: x in BULK.columns.to_list()[1:], UPDATE.columns.to_list()[1:]))]        

     # UPDATE 데이터 크롤링 정상 실행 여부 확인
    check_crawling_src(UPDATE,FOLDER,today,src,update=True)       

    UPDATE = filter_meta(src1=src.split('_')[0], src2=src.split('_')[1], df=UPDATE)

    result = []
    for col in [l for l in BULK.columns if ('Date' not in l)]:
    # col = 'DMPT$NAPH$DOMESTIC'
        basket1 = BULK.set_index('Date')[col]
        basket2 = UPDATE.set_index('Date')[col]

        tmp = pd.concat([basket1,basket2],axis=0)
        tmp = tmp[tmp.notnull()].reset_index()
        tmp = tmp.drop_duplicates(subset='Date',keep='last').set_index('Date').sort_index()
        result.append(tmp)

    BULK_UPDATE = pd.DataFrame(index = pd.date_range(start=BULK.Date.min(), end=datetime.today().strftime('%F')).astype(str))
    for i in range(len(result)):
        BULK_UPDATE = pd.merge(BULK_UPDATE, result[i], left_index = True, right_index = True, how='left')

    BULK_UPDATE.reset_index(inplace=True)
    BULK_UPDATE.rename(columns={'index':'Date'},inplace=True)

    BULK_UPDATE.sort_values('Date', inplace=True)
    BULK_UPDATE.drop_duplicates('Date', keep = 'last')
    BULK_UPDATE.to_csv(dlp.dataset_paths['BULKDATA']+f'/data/{FOLDER}/v{today}/BULK/BULK_{src}_v{today}.csv', encoding='utf-8-sig', index=False)

    print(f'> BULK_{src} Data 업데이트 완료 ---------- {datetime.today().strftime("%Y-%m-%d %H:%M:%S")}')
else:
    print(f'> BULK_{src} Data 업데이트 내역 없음 ----- {datetime.today().strftime("%Y-%m-%d %H:%M:%S")}')
    pass

src = 'INT_DAILY'
FOLDER = 'CRACK'
BULK = pd.read_csv(dlp.dataset_paths['BULKDATA']+f"/data/{FOLDER}/v{today}/BULK/BULK_{src}_v{today}.csv")
BULK.drop([c for c in BULK.columns if 'Unnamed' in c], axis=1, inplace=True, errors='ignore')
BULK.rename(columns={'DATE': 'Date'}, inplace=True)
BULK = filter_meta(src1=src.split('_')[0], src2=src.split('_')[1], df=BULK)

UPDATE_FILE_LST = glob(dlp.dataset_paths['BULKDATA']+f'/data/{FOLDER}/v{today}/UPDATE/UPDATE_{src}_v{today}.csv')

if len(UPDATE_FILE_LST) != 0:
    UPDATE = pd.read_csv(UPDATE_FILE_LST[0])

    UPDATE.drop([c for c in UPDATE.columns if 'Unnamed' in c], axis=1, inplace=True, errors='ignore')
    UPDATE.rename(columns={'DATE': 'Date'}, inplace=True)

    UPDATE = UPDATE[['Date']+list(filter(lambda x: x in BULK.columns.to_list()[1:], UPDATE.columns.to_list()[1:]))]        

     # UPDATE 데이터 크롤링 정상 실행 여부 확인
    check_crawling_src(UPDATE,FOLDER,today,src,update=True)       

    UPDATE = filter_meta(src1=src.split('_')[0], src2=src.split('_')[1], df=UPDATE)

    result = []
    for col in [l for l in BULK.columns if ('Date' not in l)]:
    # col = 'DMPT$NAPH$DOMESTIC'
        basket1 = BULK.set_index('Date')[col]
        basket2 = UPDATE.set_index('Date')[col]

        tmp = pd.concat([basket1,basket2],axis=0)
        tmp = tmp[tmp.notnull()].reset_index()
        tmp = tmp.drop_duplicates(subset='Date',keep='last').set_index('Date').sort_index()
        result.append(tmp)

    BULK_UPDATE = pd.DataFrame(index = pd.date_range(start=BULK.Date.min(), end=datetime.today().strftime('%F')).astype(str))
    for i in range(len(result)):
        BULK_UPDATE = pd.merge(BULK_UPDATE, result[i], left_index = True, right_index = True, how='left')

    BULK_UPDATE.reset_index(inplace=True)
    BULK_UPDATE.rename(columns={'index':'Date'},inplace=True)

    BULK_UPDATE.sort_values('Date', inplace=True)
    BULK_UPDATE.drop_duplicates('Date', keep = 'last')
    BULK_UPDATE.to_csv(dlp.dataset_paths['BULKDATA']+f'/data/{FOLDER}/v{today}/BULK/BULK_{src}_v{today}.csv', encoding='utf-8-sig', index=False)

    print(f'> BULK_{src} Data 업데이트 완료 ---------- {datetime.today().strftime("%Y-%m-%d %H:%M:%S")}')
else:
    print(f'> BULK_{src} Data 업데이트 내역 없음 ----- {datetime.today().strftime("%Y-%m-%d %H:%M:%S")}')
    pass

##### 04. Target Data 업데이트
update_target_to_DB(target_type='CRACK',update=True,today__=today__)
update_target_to_DB(target_type='BRENT',update=True,today__=today__) # DAILY 파일 내 TARGET (CRACK & BRENT) 값 조회 (값 미존재 시, 최신값 forward filling) 및 DB 적재

##### 05. 중요 변수 수집 결과 확인
df_imp = check_imp_var(today) # 가격예측_원장 > data > * > UPDATE > CHECK 폴더 내 변수 목록 검증 파일 생성

end = datetime.today()
print(">>>>>>>>>>> 1-2. 데이터 UPDATE 완료")
print(end - start)


s3_prefix = "prd/dataiku/EXTERNAL_DATA_IN_MLDL/kAERRqqi" #dataiku/{dataiku프로젝트Key}/RPA_DATA
params = {
            'region': 'ap-northeast-2',                      #region     : AWS Resion 명 - 고정 : 서울 Resion (ap-northeast-2)
            'bucket': 's3-an2-coo-cds-dataiku-prd',  #bucket     : Query result 저장용 Bucket 명칭 - 운영 넘겼을 경우 prd로 변경해야됨.
            'path': 'prd',                             #path       : Query result 저장용 폴더 명칭
            'aws_access_key_id' : 'AKIAXXEOM5EI7CTFJYQ5',
            'aws_secret_access_key' : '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'
        }

print("---------------------가격예측(COMMON) 데이터 이동 -----------------------")
rpa_send_S3(s3_prefix = s3_prefix,params = params, file_prefix = "BULK",search_path_prefix = "/datasets/DTS2022000255/data/COMMON/")
print("---------------------가격예측(CRACK) 데이터 이동 -----------------------")
rpa_send_S3(s3_prefix = s3_prefix,params = params, file_prefix = "BULK", search_path_prefix = "/datasets/DTS2022000255/data/CRACK/")
print("---------------------가격예측(KOREX) 데이터 이동 -----------------------")
rpa_send_S3(s3_prefix = s3_prefix,params = params,file_prefix = "BULK", search_path_prefix = "/datasets/DTS2022000255/data/KOREX/")

 
