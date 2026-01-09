#!/usr/bin/env python
# coding: utf-8

'''
    해당 파일은 Crack 가격 예측을 목적으로 활용되는 데이터들을 수집하기 위한 코드
    수집 & 저장 및 원장 업데이트를 위해 작성된 CrackFunction.py 파일을 활용
    1. RPA로 수집되는 Investing --> 취합 후 가격예측_원장으로 이동 & 저장
    2. 외부 원장(e.g., EIA, FRED, INV 등)의 당일 BULK 생성 (전일 BULK --> 금일 BULK 복사)
    3. 각 원장의 UPDATE 파일 존재 시, BULK와 merge 후 BULK 파일 업데이트
'''


# #### 00. package 호출


from datetime import datetime
import pandas as pd
import dlp
from crack_packages.CrackFunction import *
from glob import glob


today = datetime.today().strftime("%Y-%m-%d") ## 필요시 지정
create_daily_dir(TODAY = today)


#### 01. RPA 수집 Investing 업데이트 --> UPDATE 폴더로 저장
'''
    1. MLDL > 데이터셋 > 가격예측_RPA 폴더에 저장되는 INVESTING 일별 수집 데이터를 원장 별로 concat 한 뒤,
    2. MLDL > 데이터셋 > 가격예측_원장의 해당 일자 UPDATE 폴더로 저장
'''

# 오늘 수집된 AI가격예측용 INVESTING 파일 목록 생성
today_INV_RPA_whole = [l for l in sorted(glob(dlp.dataset_paths['RPA'] + '/data/*')) if ('AIPF_INV' in l) and (f'v{today}' in l)]
raw_list = ['INV_BONDS', 'INV_CERTIFICATES', 'INV_COMMODITIES', 'INV_CURRENCIES', 'INV_ETFS', 'INV_FUNDS', 'INV_FXFUTURES', 'INV_INDICES', 'INV_STOCKS']
# 원장 별로 호출 (하나의 원장이 여러개의 파일로 생성될 수 있음)
for raw_name in raw_list:
    # 원장명을 가진 DataFrame 선언 후 여러개의 파일을 모두 concat
    globals()[f'{raw_name}'] = pd.DataFrame()
    files_ = [l for l in today_INV_RPA_whole if (raw_name in l)]
    # 만약 RPA 폴더에 해당일자의 원장 파일이 생성되지 않았다면 아래의 문구 출력
    if len(files_) == 0:
        print(f'{raw_name} RPA 폴더 내 UPDATE 파일 없음')
    else:
        for file in files_:
            data = pd.read_csv(file)
            globals()[f'{raw_name}'] = pd.concat([globals()[f'{raw_name}'], data], axis=1)
        # 중복되는 컬럼이 있다면 제외
        globals()[f'{raw_name}'] = globals()[f'{raw_name}'].loc[:,~globals()[f'{raw_name}'].columns.duplicated()].copy()
        # 각 원장을 지정된 파일명 형식에 맞춰 v일자/UPDATE 폴더에 저장
        globals()[f'{raw_name}'].to_csv(f'/datasets/DTS2022000255/data/COMMON/v{today}/UPDATE/UPDATE_{raw_name}_v{today}.csv')
        print(f'{raw_name}_v{today} UPDATE 파일 저장 완료')

##### 02. BULK 저장 (RPA의 경우, RAW파일을 UPDATE폴더로 이동 후 저장하는 로직까지 포함)
start = datetime.today()

##### 02-1. load_crawler : 코드 수행일 전날 BULK Data copy (CrackFunction 확인)
load_crawler(TODAY = today) # crawling 대상 원장들 BULK 복제 (전일 --> 당일)

##### 02-2. load_rpa : RPA Data 코드 수행일 Update 폴더에 저장 (CrackFunction 확인
load_rpa(TODAY = today) # RPA 대상 원장들 BULK 복제, 가격예측_RPA 데이터셋 내 신규수집된 UPDATE 파일 > 가격예측_원장 내 UPDATE 폴더로 수정 및 복제

##### 03. UPDATE파일 존재 시, BULK+UPDATE 수행 및 저장
raw_list = ['MV_M', 'MV_D',
            'GDELT_GKG_D', 'GDELT_TV_D',
            'EIA_D', 'EIA_W', 'EIA_Q', 'EIA_M',
            'FRED_D', 'FRED_W', 'FRED_M', 'FRED_Q',
            'INV_BONDS', 'INV_CERTIFICATES', 'INV_COMMODITIES', 'INV_CURRENCIES', 'INV_ETFS', 'INV_FUNDS', 'INV_FXFUTURES', 'INV_INDICES', 'INV_STOCKS',
            'PIRA_M', 'SHIP_D']

for src in raw_list:
    if src.split('_')[0] in ['EIA','FRED','GDELT','INV','MV']:
        FOLDER = 'COMMON'
    else:
        FOLDER = 'CRACK'
    BULK = pd.read_csv(dlp.dataset_paths['BULKDATA']+f"/data/{FOLDER}/v{today}/BULK/BULK_{src}_v{today}.csv") # 신규 BULK 호출
    BULK.drop([c for c in BULK.columns if 'Unnamed' in c], axis=1, inplace=True, errors='ignore')
    BULK.rename(columns={'DATE': 'Date'}, inplace=True)
    BULK = filter_meta(src1=src.split('_')[0], src2=src.split('_')[1], df=BULK) # 필요에 따라 원장명 변경, 컬럼명 변경 등 수행 (CrackFunction 확인)
    
    UPDATE_FILE_LST = glob(dlp.dataset_paths['BULKDATA']+f'/data/{FOLDER}/v{today}/UPDATE/UPDATE_{src}_v{today}.csv')
    
    if len(UPDATE_FILE_LST) != 0:
        UPDATE = pd.read_csv(UPDATE_FILE_LST[0])
        
        UPDATE.drop([c for c in UPDATE.columns if 'Unnamed' in c], axis=1, inplace=True, errors='ignore')
        UPDATE.rename(columns={'DATE': 'Date'}, inplace=True)
        
        UPDATE = UPDATE[['Date']+list(filter(lambda x: x in BULK.columns.to_list()[1:], UPDATE.columns.to_list()[1:]))]        
        
         # UPDATE 데이터 크롤링 정상 실행 여부 확인
        check_crawling_src(UPDATE,FOLDER,today,src,update=True)       
        
        UPDATE = filter_meta(src1=src.split('_')[0], src2=src.split('_')[1], df=UPDATE)
        
        if src != 'MV_M':
            BULK_UPDATE = bulk_update_merge(BULK, UPDATE, today)
        else:
            BULK_UPDATE = pd.concat([BULK, UPDATE], axis=0) # BULK, UPDATE merge 수행
            BULK_UPDATE.sort_values('Date', inplace=True)
            BULK_UPDATE.reset_index(drop = True, inplace=True)

            date_index = pd.DataFrame({'Date': pd.date_range(BULK_UPDATE['Date'].min(), today, freq='D')})
            date_index['Date'] = date_index['Date'].apply(lambda x: x.strftime("%Y-%m-%d"))            
            
            BULK_UPDATE['Date'] = BULK_UPDATE['Date'].apply(lambda x: x[0:7]+'-01')
            
            bulk_update_lst = []
            bulk_update_lst.append(date_index)
            
            bulk_update_lst_col = list(map(lambda x : BULK_UPDATE[['Date', x]].dropna().drop_duplicates('Date', keep = 'last'), BULK_UPDATE.columns.to_list()[1:]))
            bulk_update_lst = bulk_update_lst + bulk_update_lst_col
            
            BULK_UPDATE = reduce(lambda left,right: pd.merge(left,right, how = 'left',left_on = 'Date', right_on = 'Date'), bulk_update_lst)
                    
        BULK_UPDATE.sort_values('Date', inplace=True)
        BULK_UPDATE.drop_duplicates('Date', keep = 'last', inplace=True)
        BULK_UPDATE.to_csv(dlp.dataset_paths['BULKDATA']+f'/data/{FOLDER}/v{today}/BULK/BULK_{src}_v{today}.csv', encoding='utf-8-sig', index=False)

        print(f'> BULK_{src} Data 업데이트 완료 ---------- {datetime.today().strftime("%Y-%m-%d %H:%M:%S")}')
    else:
        print(f'> BULK_{src} Data 업데이트 내역 없음 ----- {datetime.today().strftime("%Y-%m-%d %H:%M:%S")}')
        pass

end = datetime.today()

print(">>>>>>>>>>> 1-2. BULK + UPDATE 완료")
print(end - start)

    
