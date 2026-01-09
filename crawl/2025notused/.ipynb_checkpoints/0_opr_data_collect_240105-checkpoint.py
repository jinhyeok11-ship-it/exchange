#!/usr/bin/env python
# coding: utf-8

'''
    해당 파일은 Crack 가격 예측을 목적으로 활용되는 데이터들을 수집하기 위한 코드
    수집 & 저장 및 원장 업데이트를 위해 작성된 CrackFunction.py 파일을 활용
    1. 디렉토리 구조 생성
    2. FRED, EIA 수집 (multiprocessing)
    3. GDELT 수집
'''

# #### 01. package 호출 및 할당 IP 확인 > 2023-01 기준 간헐적으로 발생하던 Connection Error 확인 목적 > 방화벽 해제 후 오류 해결

import socket
print("IP Address(Internal) : ",socket.gethostbyname(socket.gethostname()))

from datetime import datetime
from crack_packages import DBOpenCrack
from crack_packages import crawling_function_gdelt
from crack_packages.CrackFunction import *
import multiprocessing

##### 01. 디렉토리 구조 생성
today = datetime.today().strftime("%Y-%m-%d") # 운영 파이프라인 상에서는 실행 당일의 날짜를 받기 위함 > 수동 실행 시, 필요에 따라 특정일 지정
today = "2025-03-17"
create_daily_dir(TODAY = today) # MLDL > 데이터셋 > 가격예측_원장에 일별 폴더 구조를 생성 (CrackFunction 확인)

start = datetime.today() # MLDL 로그 상 출력할 timestamp (start)

# 수집 원장 및 작동 crawler 별 arguments
args_input_FRED = {'src1' : 'FRED', 'TODAY' : today}
args_input_EIA = {'src1' : 'EIA', 'TODAY' : today}
args_input_GDELT = {'src1' : 'GDELT', 'TODAY' : today}

pool = multiprocessing.Pool()

#### 02. FRED, EIA 수집
ret1 = pool.map(multiprocessing_crawler, [args_input_FRED, args_input_EIA])
pool.close() 
pool.join()

#### 03. GDELT 수집
multiprocessing_crawler(args_input_GDELT)

end = datetime.today() # MLDL 로그 상 출력할 timestamp (end)

print(">>>>>>>>>>> 1-1. 데이터 수집 완료")
print(end - start)
